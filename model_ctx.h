#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>

// ---------------------------------------------------------------------------
// 公共类型 —— frame.h 和 pipeline 共用，只定义一次
// ---------------------------------------------------------------------------
struct DetectBox {
    int   x1, y1, x2, y2;
    float confidence;
    int   class_id;
};

struct DetectResult {
    std::vector<DetectBox> boxes;
};

struct LetterBox {
    int   x_pad  = 0;
    int   y_pad  = 0;
    float scale  = 1.0f;
};

// RGB888 图像，HWC layout
struct ImageBuffer {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    bool valid() const { return !data.empty(); }
};

// ---------------------------------------------------------------------------
// 模型上下文 (ONNX Runtime 后端)
//
// 两个推理入口:
//   infer()           — 完整流程: letterbox → run → decode → NMS → 坐标还原
//                       (单帧 CLI 用)
//   infer_raw()       — 只做:        run → decode → NMS → 坐标还原
//                       (管线用，预处理由 PreprocessStage 完成)
// ---------------------------------------------------------------------------
class ModelContext {
public:
    ModelContext();
    ~ModelContext();

    ModelContext(const ModelContext&) = delete;
    ModelContext& operator=(const ModelContext&) = delete;
    ModelContext(ModelContext&&) noexcept;
    ModelContext& operator=(ModelContext&&) noexcept;

    bool init(const char* model_path);

    // 完整推理 (包含 letterbox 预处理)
    bool infer(const ImageBuffer& image, DetectResult& result,
               float conf_thres = 0.25f, float nms_thres = 0.45f);

    // 管线用：输入已经过 letterbox 预处理的数据
    // pre_data: RGB888 连续内存, w/h/c: 预处理后的尺寸
    bool infer_raw(const uint8_t* pre_data, int w, int h, int c,
                   const LetterBox& lb, DetectResult& result,
                   float conf_thres = 0.25f, float nms_thres = 0.45f);

    int  input_width()  const { return in_w_; }
    int  input_height() const { return in_h_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    int  in_w_ = 640, in_h_ = 640;

    static constexpr int kClassNum   = 80;
    static constexpr int kPropBoxLen = 5 + kClassNum;
};

// 图片加载 (OpenCV)
ImageBuffer load_image(const char* path);
