#include "pipeline.h"
#include <chrono>
#include <cstdio>
#include <algorithm>

#include "../model_ctx.h"

// ============================================================================
// SourceStage
// ============================================================================
SourceStage::SourceStage(OutputQueue out_q, int camera_idx,
                         int width, int height, double fps)
    : out_q_(std::move(out_q)) {
    cap_.open(camera_idx, cv::CAP_V4L2);
    if (!cap_.isOpened()) {
        fprintf(stderr, "[Source] open camera %d fail\n", camera_idx);
        return;
    }
    cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
    cap_.set(cv::CAP_PROP_FRAME_WIDTH,  width);
    cap_.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    cap_.set(cv::CAP_PROP_FPS, fps);
}

SourceStage::SourceStage(OutputQueue out_q, const std::string& video_path)
    : out_q_(std::move(out_q)) {
    cap_.open(video_path);
    if (!cap_.isOpened()) {
        fprintf(stderr, "[Source] open %s fail\n", video_path.c_str());
    }
}

void SourceStage::start() {
    running_ = true;
    worker_  = std::thread(&SourceStage::loop_camera, this);
}

void SourceStage::stop() {
    running_ = false;
    out_q_->stop();
    if (worker_.joinable()) worker_.join();
    if (cap_.isOpened()) cap_.release();
}

void SourceStage::loop_camera() {
    while (running_) {
        auto frame = Frame::create();
        frame->seq_num = seq_counter_++;

        cv::Mat img;
        cap_ >> img;
        if (img.empty()) {
            if (cap_.get(cv::CAP_PROP_POS_FRAMES) > 0) {
                fprintf(stderr, "[Source] video end\n");
                break;
            }
            continue;
        }
        frame->image = std::make_shared<cv::Mat>(img.clone());
        frame->timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        out_q_->push(std::move(frame));
    }
    running_ = false;
}

void SourceStage::loop_file() { loop_camera(); }

// ============================================================================
// PreprocessStage
// ============================================================================
PreprocessStage::PreprocessStage(InputQueue in_q, OutputQueue out_q,
                                 int model_w, int model_h)
    : in_q_(std::move(in_q)), out_q_(std::move(out_q)),
      model_w_(model_w), model_h_(model_h) {}

void PreprocessStage::start() {
    running_ = true;
    worker_  = std::thread(&PreprocessStage::loop, this);
}

void PreprocessStage::stop() {
    running_ = false;
    in_q_->stop();
    if (worker_.joinable()) worker_.join();
}

void PreprocessStage::loop() {
    while (running_) {
        std::shared_ptr<Frame> frame;
        if (!in_q_->pop_timeout(frame, 200)) continue;
        if (!frame || !frame->image) continue;

        int iw = frame->image->cols, ih = frame->image->rows;
        float scale = std::min(
            static_cast<float>(model_w_) / iw,
            static_cast<float>(model_h_) / ih);
        int nw = static_cast<int>(iw * scale);
        int nh = static_cast<int>(ih * scale);
        int xp = (model_w_ - nw) / 2;
        int yp = (model_h_ - nh) / 2;

        frame->scale = scale;
        frame->x_pad = xp;
        frame->y_pad = yp;

        cv::Mat resized, padded, rgb;
        cv::resize(*frame->image, resized, cv::Size(nw, nh));
        cv::copyMakeBorder(resized, padded, yp, model_h_ - nh - yp,
                           xp, model_w_ - nw - xp,
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
        frame->preprocessed = std::make_shared<cv::Mat>(rgb.clone());

        out_q_->push(std::move(frame));
    }
}

// ============================================================================
// InferStage
// ============================================================================
InferStage::InferStage(InputQueue in_q, OutputQueue out_q,
                       const std::string& model_path,
                       int thread_num, float conf_thres, float nms_thres)
    : in_q_(std::move(in_q)), out_q_(std::move(out_q)),
      model_path_(model_path), thread_num_(thread_num),
      conf_thres_(conf_thres), nms_thres_(nms_thres) {}

void InferStage::start() {
    running_ = true;
    for (int i = 0; i < thread_num_; i++) {
        workers_.emplace_back(&InferStage::loop, this);
    }
}

void InferStage::stop() {
    running_ = false;
    in_q_->stop();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
}

void InferStage::set_thresholds(float conf, float nms) {
    conf_thres_ = conf;
    nms_thres_  = nms;
}

int InferStage::get_model_id() {
    int id = round_robin_.fetch_add(1);
    return id % thread_num_;
}

void InferStage::loop() {
    ModelContext model;
    if (!model.init(model_path_.c_str())) {
        fprintf(stderr, "[Infer] model init fail: %s\n", model_path_.c_str());
        return;
    }
    get_model_id();

    while (running_) {
        std::shared_ptr<Frame> frame;
        if (!in_q_->pop_timeout(frame, 200)) continue;
        if (!frame || !frame->preprocessed) continue;

        LetterBox lb{frame->x_pad, frame->y_pad, frame->scale};
        DetectResult det;

        // 使用 infer_raw: 跳过重复 letterbox，直接推理解码
        bool ok = model.infer_raw(
            frame->preprocessed->data,
            frame->preprocessed->cols,
            frame->preprocessed->rows,
            frame->preprocessed->channels(),
            lb, det, conf_thres_, nms_thres_);

        if (ok) {
            frame->detections = std::move(det.boxes);
        } else {
            frame->error = true;
            frame->error_msg = "inference failed";
        }

        // 保序输出
        {
            std::lock_guard<std::mutex> lock(ready_mtx_);
            ready_queue_.push(frame);
            while (!ready_queue_.empty() &&
                   ready_queue_.top()->seq_num == next_seq_to_output_) {
                out_q_->push(ready_queue_.top());
                ready_queue_.pop();
                next_seq_to_output_++;
            }
        }
    }
}

// ============================================================================
// BusinessStage
// ============================================================================
BusinessStage::BusinessStage(InputQueue in_q, OutputQueue out_q,
                             std::shared_ptr<IBusinessLogic> logic)
    : in_q_(std::move(in_q)), out_q_(std::move(out_q)), logic_(std::move(logic)) {}

void BusinessStage::start() {
    running_ = true;
    worker_  = std::thread(&BusinessStage::loop, this);
}

void BusinessStage::stop() {
    running_ = false;
    in_q_->stop();
    if (worker_.joinable()) worker_.join();
}

void BusinessStage::set_logic(std::shared_ptr<IBusinessLogic> logic) {
    logic_ = std::move(logic);
}

void BusinessStage::loop() {
    while (running_) {
        std::shared_ptr<Frame> frame;
        if (!in_q_->pop_timeout(frame, 200)) continue;
        if (!frame) continue;

        if (frame->error) {
            out_q_->push(std::move(frame));
            continue;
        }

        if (logic_) {
            logic_->process(*frame);
        }
        out_q_->push(std::move(frame));
    }
}

// ============================================================================
// Pipeline 编排器
// ============================================================================
Pipeline::Pipeline()  = default;
Pipeline::~Pipeline() { stop(); }

Pipeline& Pipeline::set_source(int cam_idx, int w, int h, double fps) {
    src_type_ = CAMERA;
    cam_idx_ = cam_idx; cam_w_ = w; cam_h_ = h; cam_fps_ = fps;
    return *this;
}

Pipeline& Pipeline::set_source(const std::string& video_path) {
    src_type_ = FILE;
    video_path_ = video_path;
    return *this;
}

Pipeline& Pipeline::set_preprocess(int mw, int mh) {
    model_w_ = mw; model_h_ = mh;
    return *this;
}

Pipeline& Pipeline::set_infer(const std::string& model_path, int threads,
                              float conf, float nms) {
    model_path_    = model_path;
    infer_threads_ = threads;
    infer_conf_    = conf;
    infer_nms_     = nms;
    return *this;
}

Pipeline& Pipeline::set_business(std::shared_ptr<IBusinessLogic> logic) {
    biz_logic_ = std::move(logic);
    return *this;
}

Pipeline& Pipeline::set_output_queue(size_t cap) {
    output_cap_ = cap;
    return *this;
}

bool Pipeline::build() {
    if (src_type_ == NONE || model_path_.empty()) {
        fprintf(stderr, "[Pipeline] source and model_path required\n");
        return false;
    }

    src_to_pre_   = std::make_shared<BoundedQueue<std::shared_ptr<Frame>>>(4);
    pre_to_infer_ = std::make_shared<BoundedQueue<std::shared_ptr<Frame>>>(4);
    infer_to_biz_ = std::make_shared<BoundedQueue<std::shared_ptr<Frame>>>(8);
    biz_to_out_   = std::make_shared<BoundedQueue<std::shared_ptr<Frame>>>(output_cap_);

    if (src_type_ == CAMERA) {
        src_ = std::make_unique<SourceStage>(src_to_pre_, cam_idx_,
                                             cam_w_, cam_h_, cam_fps_);
    } else {
        src_ = std::make_unique<SourceStage>(src_to_pre_, video_path_);
    }

    pre_   = std::make_unique<PreprocessStage>(src_to_pre_, pre_to_infer_,
                                               model_w_, model_h_);
    infer_ = std::make_unique<InferStage>(pre_to_infer_, infer_to_biz_,
                                          model_path_, infer_threads_,
                                          infer_conf_, infer_nms_);
    biz_   = std::make_unique<BusinessStage>(infer_to_biz_, biz_to_out_,
                                             biz_logic_);
    built_ = true;
    return true;
}

void Pipeline::run() {
    if (!built_) return;
    infer_->start();
    biz_->start();
    pre_->start();
    src_->start();
}

void Pipeline::stop() {
    if (src_)   src_->stop();
    if (pre_)   pre_->stop();
    if (infer_) infer_->stop();
    if (biz_)   biz_->stop();

    if (src_to_pre_)   src_to_pre_->stop();
    if (pre_to_infer_) pre_to_infer_->stop();
    if (infer_to_biz_) infer_to_biz_->stop();
    if (biz_to_out_)   biz_to_out_->stop();
}

std::shared_ptr<Frame> Pipeline::get_result(int timeout_ms) {
    if (!biz_to_out_) return nullptr;
    std::shared_ptr<Frame> frame;
    biz_to_out_->pop_timeout(frame, timeout_ms);
    return frame;
}

void Pipeline::dump_stats() {
    fprintf(stderr,
            "[Pipeline] q: src2pre=%zu pre2inf=%zu inf2biz=%zu biz2out=%zu\n",
            src_to_pre_   ? src_to_pre_->size()   : 0,
            pre_to_infer_ ? pre_to_infer_->size() : 0,
            infer_to_biz_ ? infer_to_biz_->size() : 0,
            biz_to_out_   ? biz_to_out_->size()   : 0);
}
