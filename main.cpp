#include "model_ctx.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <opencv2/opencv.hpp>

static const char* kCocoNames[] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
};

void print_usage(const char* prog) {
    printf("Usage: %s <model.onnx> <image.jpg> [options]\n", prog);
    printf("Options:\n");
    printf("  -c <float>  Conf threshold (default: 0.25)\n");
    printf("  -n <float>  NMS IoU threshold (default: 0.45)\n");
    printf("  -o <path>   Output image path (default: out.jpg)\n");
    printf("  --no-save   Don't save output\n");
}

int main(int argc, char** argv) {
    if (argc < 3) { print_usage(argv[0]); return 1; }

    const char* model_path = argv[1];
    const char* image_path = argv[2];
    float conf_thres = 0.25f, nms_thres = 0.45f;
    std::string out_path = "out.jpg";
    bool save_output = true;

    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "-c") == 0 && i+1 < argc) conf_thres = std::atof(argv[++i]);
        else if (strcmp(argv[i], "-n") == 0 && i+1 < argc) nms_thres = std::atof(argv[++i]);
        else if (strcmp(argv[i], "-o") == 0 && i+1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--no-save") == 0) save_output = false;
    }

    printf("=== YOLOv5 ONNX Inference ===\n");
    printf("model: %s\nimage: %s\nconf=%.2f nms=%.2f\n\n", model_path, image_path, conf_thres, nms_thres);

    // ---- 读图 (BGR) + 转 RGB 给模型 ----
    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) { fprintf(stderr, "load image fail: %s\n", image_path); return 1; }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    ImageBuffer img;
    img.width = rgb.cols; img.height = rgb.rows; img.channels = 3;
    img.data.assign(rgb.data, rgb.data + rgb.total() * 3);
    printf("image: %dx%d\n", img.width, img.height);

    // ---- 加载模型 ----
    ModelContext model;
    if (!model.init(model_path)) { fprintf(stderr, "model init fail\n"); return 1; }

    // ---- 推理 ----
    auto t0 = std::chrono::steady_clock::now();
    DetectResult result;
    if (!model.infer(img, result, conf_thres, nms_thres)) {
        fprintf(stderr, "inference fail\n"); return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    printf("\n=== %zu detections in %.1fms ===\n", result.boxes.size(), ms);
    for (const auto& b : result.boxes) {
        const char* name = (b.class_id >= 0 && b.class_id < 80) ? kCocoNames[b.class_id] : "?";
        printf("  [%-15s] conf=%.3f  (%d,%d,%d,%d)\n", name, b.confidence, b.x1, b.y1, b.x2, b.y2);
    }

    // ---- 直接在内存中的 BGR 图上画框 ----
    if (save_output) {
        for (const auto& b : result.boxes) {
            const char* name = (b.class_id >= 0 && b.class_id < 80) ? kCocoNames[b.class_id] : "?";
            cv::rectangle(bgr, cv::Point(b.x1, b.y1), cv::Point(b.x2, b.y2),
                          cv::Scalar(255, 0, 0), 2);
            char label[256];
            snprintf(label, sizeof(label), "%s %.1f%%", name, b.confidence * 100);
            cv::putText(bgr, label, cv::Point(b.x1, b.y1 - 8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 255), 1);
        }
        cv::imwrite(out_path.c_str(), bgr);
        printf("\nsaved: %s\n", out_path.c_str());
    }
    return 0;
}
