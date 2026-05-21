#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bounded_queue.h"
#include "frame.h"

// ---------------------------------------------------------------------------
// 业务逻辑接口 —— 不同业务流程通过实现此接口来复用管线
// ---------------------------------------------------------------------------
class IBusinessLogic {
public:
    virtual ~IBusinessLogic() = default;

    // 在推理结果上执行业务逻辑，结果写入 frame->business_result
    // 返回 false 表示处理失败
    virtual bool process(Frame& frame) = 0;

    // 业务名称（日志用）
    virtual const char* name() const = 0;
};

// ---------------------------------------------------------------------------
// 管线阶段基类
// ---------------------------------------------------------------------------
class PipelineStage {
public:
    virtual ~PipelineStage() { stop(); }

    virtual void start() { running_ = true; }
    virtual void stop()  { running_ = false; }
    bool is_running() const { return running_; }

protected:
    std::atomic<bool> running_{false};
};

// ---------------------------------------------------------------------------
// Source: 视频源 (Camera / RTSP / 文件)
//   输出 → preprocess_queue
// ---------------------------------------------------------------------------
class SourceStage : public PipelineStage {
public:
    using OutputQueue = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;

    SourceStage(OutputQueue out_q, int camera_idx, int width, int height,
                double fps = 30.0);
    SourceStage(OutputQueue out_q, const std::string& video_path);

    void start() override;
    void stop()  override;

private:
    void loop_camera();
    void loop_file();

    OutputQueue out_q_;
    cv::VideoCapture cap_;
    std::thread worker_;
    std::atomic<uint64_t> seq_counter_{0};
};

// ---------------------------------------------------------------------------
// Preprocess: 预处理 (letterbox + 颜色转换)
//   输入 ← source_queue, 输出 → infer_queue
// ---------------------------------------------------------------------------
class PreprocessStage : public PipelineStage {
public:
    using InputQueue  = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;
    using OutputQueue = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;

    PreprocessStage(InputQueue in_q, OutputQueue out_q,
                    int model_w, int model_h);
    void start() override;
    void stop()  override;

private:
    void loop();
    InputQueue  in_q_;
    OutputQueue out_q_;
    int model_w_, model_h_;
    std::thread worker_;
};

// ---------------------------------------------------------------------------
// InferPool: 推理池 (多模型上下文 + 线程池 + 保序输出)
//   输入 ← infer_input, 输出 → business_queue
//
//   核心设计:
//   - N 个 ModelContext (通过 rknn_dup_context 共享权重)
//   - Round-robin 分配 NPU 核心
//   - 结果按 seq_num 排序输出（保序）
// ---------------------------------------------------------------------------
class InferStage : public PipelineStage {
public:
    using InputQueue  = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;
    using OutputQueue = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;

    // model_path: 检测模型, thread_num: 推理线程数 (≤3 对应 NPU 核心数)
    InferStage(InputQueue in_q, OutputQueue out_q,
               const std::string& model_path,
               int thread_num = 2,
               float conf_thres = 0.25f, float nms_thres = 0.45f);
    void start() override;
    void stop()  override;

    // 运行时调参
    void set_thresholds(float conf, float nms);

private:
    void loop();
    int  get_model_id();  // round-robin

    InputQueue  in_q_;
    OutputQueue out_q_;
    std::string model_path_;
    int thread_num_;
    float conf_thres_, nms_thres_;

    // 保序: 已完成推理的帧暂存于此，按 seq 顺序输出
    struct FrameCompare {
        bool operator()(const std::shared_ptr<Frame>& a,
                        const std::shared_ptr<Frame>& b) const {
            return a->seq_num > b->seq_num;  // min-heap
        }
    };
    std::priority_queue<std::shared_ptr<Frame>,
                        std::vector<std::shared_ptr<Frame>>,
                        FrameCompare> ready_queue_;
    std::mutex ready_mtx_;
    uint64_t next_seq_to_output_ = 0;

    // 线程池
    std::vector<std::thread> workers_;
    std::atomic<int> round_robin_{0};
};

// ---------------------------------------------------------------------------
// Business: 业务逻辑阶段
//   输入 ← business_input, 输出 → output_queue
//   可注入不同的 IBusinessLogic 实现来适配不同业务
// ---------------------------------------------------------------------------
class BusinessStage : public PipelineStage {
public:
    using InputQueue  = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;
    using OutputQueue = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;

    BusinessStage(InputQueue in_q, OutputQueue out_q,
                  std::shared_ptr<IBusinessLogic> logic);
    void start() override;
    void stop()  override;

    // 运行时替换业务逻辑（热切换）
    void set_logic(std::shared_ptr<IBusinessLogic> logic);

private:
    void loop();
    InputQueue  in_q_;
    OutputQueue out_q_;
    std::shared_ptr<IBusinessLogic> logic_;
    std::thread worker_;
};

// ---------------------------------------------------------------------------
// Pipeline: 管线编排器
//   负责创建各阶段、连接队列、启动/停止
//
//   用法:
//     Pipeline pipeline;
//     pipeline.set_source(camera_idx, 640, 480)
//             .set_preprocess(640, 640)
//             .set_infer("det.rknn", 2)
//             .set_business(my_face_logic)
//             .build();
//     pipeline.run();    // 启动所有阶段
//     pipeline.wait();   // 等待停止信号
// ---------------------------------------------------------------------------
class Pipeline {
public:
    Pipeline();
    ~Pipeline();

    // 链式配置
    Pipeline& set_source(int camera_idx, int w, int h, double fps = 30.0);
    Pipeline& set_source(const std::string& video_path);
    Pipeline& set_preprocess(int model_w, int model_h);
    Pipeline& set_infer(const std::string& model_path, int threads = 2,
                        float conf = 0.25f, float nms = 0.45f);
    Pipeline& set_business(std::shared_ptr<IBusinessLogic> logic);
    Pipeline& set_output_queue(size_t cap = 8);

    // 构建管线（创建阶段 + 连接队列）
    bool build();

    // 启动 / 停止
    void run();
    void stop();

    // 拉取最终结果（主线程轮询用）
    std::shared_ptr<Frame> get_result(int timeout_ms = 100);

    // 获取各阶段队列深度（监控用）
    void dump_stats();

private:
    // 队列（阶段之间的连接点）
    using FrameQueue = std::shared_ptr<BoundedQueue<std::shared_ptr<Frame>>>;
    FrameQueue src_to_pre_;
    FrameQueue pre_to_infer_;
    FrameQueue infer_to_biz_;
    FrameQueue biz_to_out_;

    // 阶段
    std::unique_ptr<SourceStage>      src_;
    std::unique_ptr<PreprocessStage>  pre_;
    std::unique_ptr<InferStage>       infer_;
    std::unique_ptr<BusinessStage>    biz_;

    // 配置参数
    enum SourceType { NONE, CAMERA, FILE };
    SourceType src_type_ = NONE;
    int  cam_idx_ = 0, cam_w_ = 640, cam_h_ = 480;
    double cam_fps_ = 30.0;
    std::string video_path_;
    int  model_w_ = 640, model_h_ = 640;
    std::string model_path_;
    int  infer_threads_ = 2;
    float infer_conf_ = 0.25f, infer_nms_ = 0.45f;
    std::shared_ptr<IBusinessLogic> biz_logic_;
    size_t output_cap_ = 8;
    bool built_ = false;
};
