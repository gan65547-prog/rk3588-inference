#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

#include "../model_ctx.h"  // DetectBox, DetectResult

// 人脸特征向量
using FeatureVec = std::vector<float>;

// 单个人脸识别结果
struct FaceInfo {
    DetectBox   box;
    FeatureVec  embedding;
    std::string match_id;
    float       match_score = 0.0f;
};

// 管线中流转的帧 —— 各阶段追加数据
struct Frame {
    // --- Source ---
    uint64_t                 seq_num = 0;
    std::shared_ptr<cv::Mat> image;
    int64_t                  timestamp_ms = 0;

    // --- Preprocess ---
    std::shared_ptr<cv::Mat> preprocessed;
    float scale  = 1.0f;
    int   x_pad  = 0;
    int   y_pad  = 0;

    // --- Infer ---
    std::vector<DetectBox> detections;

    // --- FaceRecognition ---
    std::vector<FaceInfo> faces;

    // --- Business ---
    std::string business_result;

    // --- Error ---
    bool        error = false;
    std::string error_msg;

    static std::shared_ptr<Frame> create() {
        return std::make_shared<Frame>();
    }
};
