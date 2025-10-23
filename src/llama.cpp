#include "llama-impl.h"

#include "llama-chat.h"
#include "llama-mmap.h"
#include "llama-vocab.h"
#include "llama-model-loader.h"
#include "llama-model-saver.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data // MSVC 下忽略窄化转换相关告警, 方便兼容现有实现
#endif

//
// interface implementation
//

const char * llama_flash_attn_type_name(enum llama_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:
            return "auto";
        case LLAMA_FLASH_ATTN_TYPE_DISABLED:
            return "disabled";
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:
            return "enabled";
    }
    GGML_ABORT("fatal error"); // 理论上 switch 已覆盖全部枚举, 落到这里说明调用方传入非法值
}

struct llama_sampler_chain_params llama_sampler_chain_default_params() {
    struct llama_sampler_chain_params result = {
        /*.no_perf                     =*/ true, // 默认不开启性能统计, 避免影响采样速度
    };

    return result; // 默认关闭采样器性能统计, 减少额外开销
}

size_t llama_max_devices(void) {
    return 16; // 硬编码的上限, 与 device bitmap 等结构同步
}

bool llama_supports_mmap(void) {
    return llama_mmap::SUPPORTED; // 编译期检测 mmap 能力, 控制加载时是否可直接映射文件
}

bool llama_supports_mlock(void) {
    return llama_mlock::SUPPORTED; // 同理判定是否能对权重加 mlock, 避免被换出
}

bool llama_supports_gpu_offload(void) {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr ||
           ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU) != nullptr ||
           llama_supports_rpc(); // 只要有离线 GPU、集显或 RPC 后端, 就认为支持推理卸载
}

bool llama_supports_rpc(void) {
    return ggml_backend_reg_by_name("RPC") != nullptr; // 查询是否注册了远程后端, 供分布式推理使用
}

void llama_backend_init(void) {
    ggml_time_init(); // 初始化 GGML 的时间基准, 确保后续计时采样有效

    // needed to initialize f16 tables // 临时上下文仅为初始化 fp16 等查表数据
    {
        struct ggml_init_params params = { 0, NULL, false }; // 构造零内存上下文参数, 仅用于触发内部表初始化
        struct ggml_context * ctx = ggml_init(params); // 创建一次临时上下文, 触发 ggml 的全局查表初始化 (如 fp16)
        ggml_free(ctx);
    }
}

void llama_numa_init(enum ggml_numa_strategy numa) {
    if (numa != GGML_NUMA_STRATEGY_DISABLED) {
        auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        GGML_ASSERT(dev && "CPU backend is not loaded"); // 若连 CPU 后端都未初始化, NUMA 配置无从谈起
        auto * reg = ggml_backend_dev_backend_reg(dev); // 查到该设备的注册描述, 以便定位后端特定入口函数
        auto * numa_init_fn = (decltype(ggml_numa_init) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_numa_init");
        if (numa_init_fn) {
            numa_init_fn(numa); // 如果 CPU 后端实现了 NUMA 初始化, 在这里转调以绑定内存策略
        }
    }
}

void llama_backend_free(void) {
    ggml_quantize_free(); // 释放量化缓存和临时缓冲区
}

int64_t llama_time_us(void) {
    return ggml_time_us(); // 统一使用 ggml 提供的高精度计时接口
}

// Returns 0 on success, -1 on error, and -2 on cancellation via llama_progress_callback
static int llama_model_load(const std::string & fname, std::vector<std::string> & splits, llama_model & model, llama_model_params & params) {
    // loading time will be recalculated after the first eval, so
    // we take page faults deferred by mmap() into consideration
    // 首次推理会重新评估耗时, 这里预先归零并考虑 mmap 惰性缺页成本
    model.t_load_us = 0; // 每次加载前重置计时指标, 避免与历史数据相叠加
    time_meas tm(model.t_load_us); // time_meas 构造时记录起点, 析构时把耗时累加到 t_load_us

    model.t_start_us = tm.t_start_us; // 记录加载开始时间, 后续用于统计总耗时

    try {
        llama_model_loader ml(fname, splits, params.use_mmap, params.check_tensors, params.kv_overrides, params.tensor_buft_overrides); // llama_model_loader 负责解析 GGUF/GGML 文件头和张量元数据

        ml.print_info(); // 打印文件头信息, 包括格式版本、张量数量等

        model.hparams.vocab_only = params.vocab_only; // 将配置项写入模型, 控制后续加载策略 (只加载词表或完整权重)

        try {
            model.load_arch(ml); // 首先加载架构信息, 用来确定模型的算子排列
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model architecture: " + std::string(e.what()));
        }
        try {
            model.load_hparams(ml); // 然后加载超参数 (维度/层数等), 决定上下文大小
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model hyperparameters: " + std::string(e.what()));
        }
        try {
            model.load_vocab(ml); // 最后加载词表, 后面推理需要做 token ↔ 文本映射
        } catch(const std::exception & e) {
            throw std::runtime_error("error loading model vocabulary: " + std::string(e.what()));
        }

        model.load_stats(ml); // 读取存档中记录的统计数据, 如训练参数快照
        model.print_info();   // 打印模型元信息, 便于确认加载到的版本和规格

        if (params.vocab_only) { // 词表模式仅需 vocab, 后续张量加载流程直接跳过
            LLAMA_LOG_INFO("%s: vocab only - skipping tensors\n", __func__); // 仅加载词表时提示用户无需继续读权重
            return 0;
        }

        if (!model.load_tensors(ml)) { // 真正的权重数据在 load_tensors 中按进度回调逐块加载
            return -2; // 回调要求中止加载时返回 -2, 由调用方区分与错误码 -1
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        return -1; // 任意异常都映射为错误码 -1, 由调用方处理
    }

    return 0;
}

static struct llama_model * llama_model_load_from_file_impl(
        const std::string & path_model,
        std::vector<std::string> & splits,
        struct llama_model_params params) {
    ggml_time_init(); // 确保时间戳设施就绪, 方便后续统计加载/推理耗时

    if (!params.vocab_only && ggml_backend_reg_count() == 0) { // 非纯词表模式下若尚未加载任何后端, 推理计算无法进行
        LLAMA_LOG_ERROR("%s: no backends are loaded. hint: use ggml_backend_load() or ggml_backend_load_all() to load a backend before calling this function\n", __func__);
        return nullptr;
    }

    unsigned cur_percentage = 0; // 进度条状态由默认回调闭包捕获并更新
    if (params.progress_callback == NULL) {
        params.progress_callback_user_data = &cur_percentage; // 将进度状态传入默认回调, 以便比较增量
        params.progress_callback = [](float progress, void * ctx) {
            unsigned * cur_percentage_p = (unsigned *) ctx;
            unsigned percentage = (unsigned) (100 * progress); // 统一以百分比整数追踪加载进度
            while (percentage > *cur_percentage_p) { // 每提升 1% 就补一个点, 模拟简单的进度条
                *cur_percentage_p = percentage;
                LLAMA_LOG_CONT("."); // 即时打印进度点, 不换行
                if (percentage >= 100) {
                    LLAMA_LOG_CONT("\n"); // 完成后补一个换行收尾
                }
            }
            return true; // 返回 true 允许加载流程继续
        }; // 默认进度回调: 每完成 1% 打印一个点, 方便观察加载进度
    }

    llama_model * model = new llama_model(params); // 根据参数创建模型实例, 包含设备选择和缓存配置

    // create list of devices to use with this model
    if (params.devices) { // 用户提前传入设备列表时优先使用, 跳过自动探测逻辑
        for (ggml_backend_dev_t * dev = params.devices; *dev; ++dev) { // 传入的是以空指针终止的设备数组
            model->devices.push_back(*dev); // 调用方显式指定设备列表时直接使用, 保持顺序
        }
    } else {
        // default device selection // 自动设备选择逻辑

        // build list of available devices // 按类型分桶可用设备
        std::vector<ggml_backend_dev_t> gpus;        // 独立 GPU 列表, 优先承载算力
        std::vector<ggml_backend_dev_t> igpus;       // 集成 GPU 列表, 作为兜底选项
        std::vector<ggml_backend_dev_t> rpc_servers; // 远端 GPU (RPC) 列表, 需提前排布

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) { // 扫描注册的后端设备, 按类型分组
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            switch (ggml_backend_dev_type(dev)) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:
                case GGML_BACKEND_DEVICE_TYPE_ACCEL:
                    // skip CPU backends since they are handled separately // CPU/ACCEL 后端单独处理, 此处跳过
                    break;

                case GGML_BACKEND_DEVICE_TYPE_GPU: {
                    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                    if (ggml_backend_reg_name(reg) == std::string("RPC")) { // 某些 GPU 由 RPC 后端托管, 归类到远程服务器
                        rpc_servers.push_back(dev);
                    } else {
                        // check if there is already a GPU with the same device id
                        ggml_backend_dev_props props;
                        ggml_backend_dev_get_props(dev, &props);
                        auto it = std::find_if(gpus.begin(), gpus.end(), [&props](ggml_backend_dev_t d) {
                            ggml_backend_dev_props d_props;
                            ggml_backend_dev_get_props(d, &d_props);
                            if (props.device_id && d_props.device_id) {
                                return strcmp(props.device_id, d_props.device_id) == 0; // 通过 device_id 去重, 避免重复枚举同一块卡
                            }
                            return false;
                        });

                        if (it != gpus.end()) { // 已经记录过该 device_id, 跳过避免重复使用
                            LLAMA_LOG_INFO("%s: skipping device %s (%s) with id %s - already using device %s (%s) with the same id\n",
                                    __func__,
                                    ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                                    props.device_id ? props.device_id : "unknown id",
                                    ggml_backend_dev_name(*it), ggml_backend_dev_description(*it));
                        } else {
                            gpus.push_back(dev); // 新 GPU 接入候选列表
                        }
                    }
                    break;
                }

                case GGML_BACKEND_DEVICE_TYPE_IGPU:
                    igpus.push_back(dev); // 集成显卡单独记录, 优先级较低
                    break;
            }
        }

        // add RPC servers at the front of the list to minimize network transfers // 优先安排 RPC 设备以减轻网络传输
        model->devices.insert(model->devices.begin(), rpc_servers.begin(), rpc_servers.end()); // RPC 设备优先放前面减少网络往返

        // add GPUs // 紧接着把本地独显挂入列表
        model->devices.insert(model->devices.end(), gpus.begin(), gpus.end()); // 常规 GPU 按发现顺序加入

        // add integrated GPUs only if no other devices were found // 仅在缺少其它 GPU 时启用集显兜底
        if (model->devices.empty()) { // 如果前面未选出任何 GPU, 集显顶上以确保模型仍能运行
            model->devices.insert(model->devices.end(), igpus.begin(), igpus.end());
        }
    }

    // if using single GPU mode, remove all except the main GPU
    if (params.split_mode == LLAMA_SPLIT_MODE_NONE) { // 禁用分片时必须保证所有权重驻留在单一设备
        if (params.main_gpu < 0) {
            model->devices.clear(); // main_gpu < 0 表示完全在 CPU 上执行
        } else {
            if (params.main_gpu >= (int)model->devices.size()) {
                LLAMA_LOG_ERROR("%s: invalid value for main_gpu: %d (available devices: %zu)\n", __func__, params.main_gpu, model->devices.size());
                llama_model_free(model);
                return nullptr;
            }
            ggml_backend_dev_t main_gpu = model->devices[params.main_gpu];
            model->devices.clear();
            model->devices.push_back(main_gpu); // 单卡模式时只保留主 GPU, 避免跨设备切分张量
        }
    }

    for (auto * dev : model->devices) { // 逐个打印设备信息, 便于诊断设备选择
        ggml_backend_dev_props props; // 查询设备属性以便后续打印内存等信息
        ggml_backend_dev_get_props(dev, &props);
        LLAMA_LOG_INFO("%s: using device %s (%s) (%s) - %zu MiB free\n", __func__,
                ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                props.device_id ? props.device_id : "unknown id",
                props.memory_free/1024/1024); // 记录剩余显存, 便于评估是否足够加载权重
    }

    const int status = llama_model_load(path_model, splits, *model, params); // 实际加载权重和元数据, 包含 mmap、页锁等操作
    GGML_ASSERT(status <= 0); // load 成功返回 0, 负值代表出错或被回调取消
    if (status < 0) {
        if (status == -1) {
            LLAMA_LOG_ERROR("%s: failed to load model\n", __func__); // -1 通常代表 I/O 或格式错误, 需要检查输入文件
        } else if (status == -2) {
            LLAMA_LOG_INFO("%s: cancelled model load\n", __func__); // -2 表示用户或回调主动取消
        }

        llama_model_free(model); // 加载失败需释放刚构造的模型对象, 防止泄漏
        return nullptr;
    }

    return model; // 到此模型权重已就绪, 可用于推理或导出
}

// deprecated
struct llama_model * llama_load_model_from_file(
        const char * path_model,
        struct llama_model_params params) {
    return llama_model_load_from_file(path_model, params); // 旧接口保留, 实际委托给新版加载函数
}

struct llama_model * llama_model_load_from_file(
        const char * path_model,
        struct llama_model_params params) {
    std::vector<std::string> splits = {}; // 单文件场景仍沿用 split 接口, 方便重用实现
    return llama_model_load_from_file_impl(path_model, splits, params);
}

struct llama_model * llama_model_load_from_splits(
        const char ** paths,
        size_t n_paths,
        struct llama_model_params params) {
    std::vector<std::string> splits; // 使用 std::vector 保持分片顺序, 方便后续迭代
    if (n_paths == 0) { // 空列表说明参数错误, 无法定位模型文件
        LLAMA_LOG_ERROR("%s: list of splits is empty\n", __func__);
        return nullptr;
    }
    for (size_t i = 0; i < n_paths; ++i) {
        splits.push_back(paths[i]); // 收集分片路径, 保持原始顺序以便 loader 串流读取
    }
    return llama_model_load_from_file_impl(splits.front(), splits, params); // 第一个分片当作主文件, 其余通过 splits 传给加载器
}

void llama_model_save_to_file(const struct llama_model * model, const char * path_model) {
    llama_model_saver ms(*model); // 复用通用保存器, 负责组织 GGUF 输出结构
    ms.add_kv_from_model(); // 将模型里的 KV 元信息写入存档 (超参、对齐信息等)
    ms.add_tensors_from_model(); // 依次扫描所有张量并注册到 GGUF 输出
    ms.save(path_model); // 真正落盘为 GGUF 文件
}

//
// chat templates
//

int32_t llama_chat_apply_template(
                              const char * tmpl,
         const struct llama_chat_message * chat,
                                  size_t   n_msg,
                                    bool   add_ass, // 是否自动补充 assistant 起始消息
                                    char * buf,
                                 int32_t   length) {
    const std::string curr_tmpl(tmpl == nullptr ? "chatml" : tmpl); // 默认使用 chatml, 也支持外部传入模板名

    // format the chat to string
    std::vector<const llama_chat_message *> chat_vec; // 转成指针数组以兼容模板实现的接口签名
    chat_vec.resize(n_msg); // 预分配输出空间, 避免 push_back 触发多次扩容
    for (size_t i = 0; i < n_msg; i++) {
        chat_vec[i] = &chat[i]; // 保留原始顺序, 便于模板逻辑识别角色轮次
    }

    std::string formatted_chat; // 输出缓冲, 接收模板展开的完整对话
    llm_chat_template detected_tmpl = llm_chat_detect_template(curr_tmpl); // 根据名称找到预注册的 prompt 模板
    if (detected_tmpl == LLM_CHAT_TEMPLATE_UNKNOWN) { // 未找到模板直接失败, 交由调用方处理
        return -1;
    }
    int32_t res = llm_chat_apply_template(detected_tmpl, chat_vec, formatted_chat, add_ass); // 用模板拼接对话, 支持自动补助手角色
    if (res < 0) { // 模板函数允许返回负值表示内部错误或缓冲不足
        return res;
    }
    if (buf && length > 0) {
        strncpy(buf, formatted_chat.c_str(), length); // 仅在调用者提供缓冲区时复制结果
    }
    return res; // 返回展开后字符串长度 (或负值错误码)
}

//
// model split
//

int llama_split_path(char * split_path, size_t maxlen, const char * path_prefix, int split_no, int split_count) {
    static const char * const SPLIT_PATH_FORMAT = "%s-%05d-of-%05d.gguf"; // 与 GGUF 多分片命名保持一致
    if (snprintf(split_path, maxlen, SPLIT_PATH_FORMAT, path_prefix, split_no + 1, split_count)) {
        return strlen(split_path); // 返回生成路径的长度, 方便调用侧检查缓冲区是否足够
    }
    return 0;
}

int llama_split_prefix(char * split_prefix, size_t maxlen, const char * split_path, int split_no, int split_count) {
    std::string str_split_path(split_path); // 复制一份便于执行字符串截取
    char postfix[32];
    snprintf(postfix, 32, "-%05d-of-%05d.gguf", split_no + 1, split_count);
    std::string str_postfix(postfix);

    // check if split_prefix ends with postfix
    int size_prefix = str_split_path.size() - str_postfix.size();
    if (size_prefix > 0 && str_split_path.find(str_postfix, size_prefix) != std::string::npos) { // 校验路径后缀是否符合 -00001-of-00010 形式
        snprintf(split_prefix, std::min((size_t) size_prefix + 1, maxlen), "%s", split_path);
        return size_prefix; // 返回前缀长度, 方便调用方二次处理或校验
    }

    return 0;
}

const char * llama_print_system_info(void) {
    static std::string s; // 静态缓存字符串, 避免重复分配
    s.clear(); // Clear the string, since it's static, otherwise it will accumulate data from previous calls.

    for (size_t i = 0; i < ggml_backend_reg_count(); i++) { // 遍历已注册后端, 收集 feature 字段用于调试打印
        auto * reg = ggml_backend_reg_get(i);
        auto * get_features_fn = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
        if (get_features_fn) { // 有的后端可能不暴露 feature 查询, 此处需判空
            ggml_backend_feature * features = get_features_fn(reg); // 以 name=null 作为哨兵结尾的特性数组
            s += ggml_backend_reg_name(reg);
            s += " : ";
            for (; features->name; features++) {
                s += features->name;
                s += " = ";
                s += features->value;
                s += " | "; // 使用管道符拼接, 便于一次性打印多项能力
            }
        }
    }

    return s.c_str(); // 返回指向静态缓存的指针, 调用方无需释放
}
