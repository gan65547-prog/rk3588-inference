#include "model_ctx.h"

#include <fstream>
#include <chrono>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

// ============================================================================
// Impl: ONNX Runtime session + 解码逻辑
// ============================================================================
struct ModelContext::Impl {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "yolo"};
    Ort::SessionOptions opts_;
    std::unique_ptr<Ort::Session> session_;
    std::vector<const char*> in_names_;
    std::vector<const char*> out_names_;
    std::vector<int64_t> in_shape_;

    // YOLOv5 anchors (COCO)
    static constexpr int kAnchor[3][6] = {
        {10,13, 16,30, 33,23},
        {30,61, 62,45, 59,119},
        {116,90, 156,198, 373,326}
    };

    // ---- 网格解码 (FP32) ----
    static int decode_grid(const float* feat, int grid_h, int grid_w, int stride,
                           const int* anchors, int class_num, float thres,
                           std::vector<float>& boxes, std::vector<float>& scores,
                           std::vector<int>& cls_ids) {
        int valid = 0, grid_len = grid_h * grid_w, prop = 5 + class_num;
        for (int a = 0; a < 3; a++) {
            for (int gy = 0; gy < grid_h; gy++) {
                for (int gx = 0; gx < grid_w; gx++) {
                    const float* row = feat + (a * prop) * grid_len + gy * grid_w + gx;
                    float obj = row[4 * grid_len];
                    if (obj < thres) continue;

                    float bx = (row[0] * 2.f - 0.5f + gx) * stride;
                    float by = (row[1] * 2.f - 0.5f + gy) * stride;
                    float bw = std::pow(row[2] * 2.f, 2) * anchors[a*2];
                    float bh = std::pow(row[3] * 2.f, 2) * anchors[a*2+1];

                    int max_k = 0;
                    float max_v = row[5 * grid_len];
                    for (int k = 1; k < class_num; k++) {
                        float v = row[(5+k) * grid_len];
                        if (v > max_v) { max_v = v; max_k = k; }
                    }
                    float score = obj * max_v;
                    if (score < thres) continue;

                    boxes.push_back(bx - bw*0.5f);
                    boxes.push_back(by - bh*0.5f);
                    boxes.push_back(bw);
                    boxes.push_back(bh);
                    scores.push_back(score);
                    cls_ids.push_back(max_k);
                    valid++;
                }
            }
        }
        return valid;
    }

    // ---- NMS ----
    static void nms(std::vector<float>& boxes, std::vector<float>& scores,
                    std::vector<int>& cls_ids, float thres, std::vector<int>& keep) {
        int n = static_cast<int>(scores.size());
        std::vector<int> idx(n);
        for (int i = 0; i < n; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            return scores[a] > scores[b];
        });

        std::vector<bool> sup(n, false);
        for (int i = 0; i < n; i++) {
            int ii = idx[i];
            if (sup[ii]) continue;
            keep.push_back(ii);

            float ax1 = boxes[ii*4], ay1 = boxes[ii*4+1];
            float ax2 = ax1 + boxes[ii*4+2], ay2 = ay1 + boxes[ii*4+3];
            float aa = boxes[ii*4+2] * boxes[ii*4+3];

            for (int j = i+1; j < n; j++) {
                int jj = idx[j];
                if (sup[jj] || cls_ids[ii] != cls_ids[jj]) continue;
                float bx1 = boxes[jj*4], by1 = boxes[jj*4+1];
                float bx2 = bx1 + boxes[jj*4+2], by2 = by1 + boxes[jj*4+3];
                float ba = boxes[jj*4+2] * boxes[jj*4+3];

                float iw = std::max(0.f, std::min(ax2,bx2) - std::max(ax1,bx1));
                float ih = std::max(0.f, std::min(ay2,by2) - std::max(ay1,by1));
                if ((iw*ih) / (aa + ba - iw*ih) > thres) sup[jj] = true;
            }
        }
    }
};

// ============================================================================
// ModelContext 实现
// ============================================================================
ModelContext::ModelContext() = default;
ModelContext::~ModelContext() = default;

ModelContext::ModelContext(ModelContext&&) noexcept = default;
ModelContext& ModelContext::operator=(ModelContext&&) noexcept = default;

bool ModelContext::init(const char* model_path) {
    try {
        impl_ = std::make_unique<Impl>();
        impl_->session_ = std::make_unique<Ort::Session>(
            impl_->env_, model_path, impl_->opts_);

        Ort::AllocatorWithDefaultOptions alloc;
        size_t n_in = impl_->session_->GetInputCount();
        for (size_t i = 0; i < n_in; i++) {
            auto name = impl_->session_->GetInputNameAllocated(i, alloc);
            impl_->in_names_.push_back(name.release());
        }
        auto in_info = impl_->session_->GetInputTypeInfo(0);
        auto in_tensor = in_info.GetTensorTypeAndShapeInfo();
        impl_->in_shape_ = in_tensor.GetShape();  // [1, 3, 640, 640]

        int in_c = static_cast<int>(impl_->in_shape_[1]);
        in_h_ = static_cast<int>(impl_->in_shape_[2]);
        in_w_ = static_cast<int>(impl_->in_shape_[3]);

        size_t n_out = impl_->session_->GetOutputCount();
        for (size_t i = 0; i < n_out; i++) {
            auto name = impl_->session_->GetOutputNameAllocated(i, alloc);
            impl_->out_names_.push_back(name.release());
        }

        printf("[Model] %s loaded, input=%dx%dx%d, output count=%zu\n",
               model_path, in_c, in_h_, in_w_, n_out);
        return true;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Model] init failed: %s\n", e.what());
        return false;
    }
}

// ---------------------------------------------------------------------------
// 完整推理: letterbox → run → decode → NMS → remap
// ---------------------------------------------------------------------------
bool ModelContext::infer(const ImageBuffer& image, DetectResult& result,
                         float conf_thres, float nms_thres) {
    if (!impl_ || !image.valid()) return false;

    // letterbox
    float scale = std::min(
        static_cast<float>(in_w_) / image.width,
        static_cast<float>(in_h_) / image.height);
    int nw = static_cast<int>(image.width  * scale);
    int nh = static_cast<int>(image.height * scale);
    int xp = (in_w_ - nw) / 2;
    int yp = (in_h_ - nh) / 2;

    LetterBox lb{xp, yp, scale};

    // OpenCV: resize + pad (image is already RGB888)
    cv::Mat src(image.height, image.width, CV_8UC3,
                const_cast<uint8_t*>(image.data.data()));
    cv::Mat resized, padded;
    cv::resize(src, resized, cv::Size(nw, nh));
    cv::copyMakeBorder(resized, padded, yp, in_h_ - nh - yp,
                       xp, in_w_ - nw - xp, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

    // 调用 raw 推理 + 后处理
    return infer_raw(padded.data, in_w_, in_h_, 3, lb, result, conf_thres, nms_thres);
}

// ---------------------------------------------------------------------------
// 管线用: 输入已预处理的数据 (RGB, 连续内存)
// ---------------------------------------------------------------------------
bool ModelContext::infer_raw(const uint8_t* pre_data, int w, int h, int c,
                             const LetterBox& lb, DetectResult& result,
                             float conf_thres, float nms_thres) {
    if (!impl_ || !pre_data) return false;

    try {
        // NCHW float32 blob: [1, 3, H, W]
        std::vector<float> blob(1 * 3 * h * w);
        int plane = h * w;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int src_idx = (y * w + x) * 3;
                int dst_idx = y * w + x;
                blob[0*plane + dst_idx] = pre_data[src_idx + 0] / 255.0f;  // R
                blob[1*plane + dst_idx] = pre_data[src_idx + 1] / 255.0f;  // G
                blob[2*plane + dst_idx] = pre_data[src_idx + 2] / 255.0f;  // B
            }
        }

        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::array<int64_t, 4> shape{1, c, h, w};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            mem, blob.data(), blob.size(), shape.data(), shape.size());

        auto outputs = impl_->session_->Run(Ort::RunOptions{nullptr},
            impl_->in_names_.data(), &in_tensor, 1,
            impl_->out_names_.data(), impl_->out_names_.size());

        // ONNX YOLOv5 输出: [1, 84, 8400] — 坐标已解码到 640x640 空间
        // 84 通道: cx, cy, w, h + 80 类分数 (无独立 objectness)
        float* out_data = outputs[0].GetTensorMutableData<float>();
        auto out_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        int grid_len = static_cast<int>(out_shape[2]);  // 8400
        int ch = static_cast<int>(out_shape[1]);        // 84
        int nc = ch - 4;                                // 80 类

        std::vector<float> boxes, scores;
        std::vector<int> cls_ids;
        boxes.reserve(grid_len * 4);
        scores.reserve(grid_len);
        cls_ids.reserve(grid_len);

        for (int i = 0; i < grid_len; i++) {
            // 找 max class score
            float max_score = 0.0f;
            int max_cls = 0;
            for (int k = 0; k < nc; k++) {
                float s = out_data[(4 + k) * grid_len + i];
                if (s > max_score) { max_score = s; max_cls = k; }
            }
            if (max_score <= conf_thres) continue;

            float cx = out_data[0 * grid_len + i];
            float cy = out_data[1 * grid_len + i];
            float bw = out_data[2 * grid_len + i];
            float bh = out_data[3 * grid_len + i];

            // cx,cy,w,h 是 640x640 像素坐标
            boxes.push_back(cx - bw * 0.5f);
            boxes.push_back(cy - bh * 0.5f);
            boxes.push_back(bw);
            boxes.push_back(bh);
            scores.push_back(max_score);
            cls_ids.push_back(max_cls);
        }

        if (scores.empty()) {
            result.boxes.clear();
            return true;
        }

        // NMS
        std::vector<int> keep;
        Impl::nms(boxes, scores, cls_ids, nms_thres, keep);

        // 坐标映射回原图 + 裁剪
        result.boxes.clear();
        result.boxes.reserve(keep.size());
        for (int idx : keep) {
            float x1 = (boxes[idx*4]     - lb.x_pad) / lb.scale;
            float y1 = (boxes[idx*4 + 1] - lb.y_pad) / lb.scale;
            float x2 = (boxes[idx*4] + boxes[idx*4+2] - lb.x_pad) / lb.scale;
            float y2 = (boxes[idx*4+1] + boxes[idx*4+3] - lb.y_pad) / lb.scale;

            result.boxes.push_back({
                std::max(0, static_cast<int>(x1)),
                std::max(0, static_cast<int>(y1)),
                std::max(0, static_cast<int>(x2)),
                std::max(0, static_cast<int>(y2)),
                scores[idx],
                cls_ids[idx]
            });
        }
        return true;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Infer] error: %s\n", e.what());
        return false;
    }
}

// ---------------------------------------------------------------------------
// 图片加载
// ---------------------------------------------------------------------------
ImageBuffer load_image(const char* path) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) return {};
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    ImageBuffer img;
    img.width    = rgb.cols;
    img.height   = rgb.rows;
    img.channels = 3;
    img.data.assign(rgb.data, rgb.data + rgb.total() * 3);
    return img;
}
