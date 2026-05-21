#include "business_face.h"

#include <algorithm>
#include <cstdio>
#include <numeric>

// ============================================================================
// FaceRecognitionLogic
// ============================================================================
FaceRecognitionLogic::FaceRecognitionLogic(float match_threshold)
    : match_threshold_(match_threshold) {}

void FaceRecognitionLogic::add_face(const std::string& person_id,
                                    const std::string& name,
                                    const FeatureVec& embedding) {
    db_.push_back({person_id, name, embedding});
}

void FaceRecognitionLogic::remove_face(const std::string& person_id) {
    db_.erase(std::remove_if(db_.begin(), db_.end(),
        [&](const FaceRecord& r) { return r.person_id == person_id; }),
        db_.end());
}

FeatureVec FaceRecognitionLogic::extract_feature(const cv::Mat& image,
                                                  const DetectBox& face_box) {
    // ================================================================
    // TODO: 实际部署时替换为 ArcFace RKNN 模型推理
    //
    //   ModelContext arcface_ctx;
    //   arcface_ctx.init("arcface.rknn");
    //   ImageBuffer face_crop = crop_face(image, face_box);
    //   FeatureVec embedding = arcface_ctx.extract(face_crop);
    //   return embedding;
    //
    // 当前用简单的降采样+归一化模拟（保证管线能跑通）
    // ================================================================
    int x1 = std::max(0, face_box.x1);
    int y1 = std::max(0, face_box.y1);
    int x2 = std::min(image.cols, face_box.x2);
    int y2 = std::min(image.rows, face_box.y2);
    if (x2 <= x1 || y2 <= y1) return {};

    cv::Rect roi(x1, y1, x2 - x1, y2 - y1);
    cv::Mat face = image(roi).clone();

    // 缩放到 112x112 (ArcFace 标准输入)
    cv::Mat resized;
    cv::resize(face, resized, cv::Size(112, 112));

    // 简化的特征提取：平均池化 → 256 维
    FeatureVec feature(256);
    cv::Mat gray;
    cv::cvtColor(resized, gray, cv::COLOR_BGR2GRAY);

    // 分 16 个区域，每区域统计均值
    for (int i = 0; i < 256; i++) {
        int bx = (i % 16) * (112 / 16);
        int by = (i / 16) * (112 / 16);
        cv::Mat block_mat = gray(cv::Rect(bx, by, 112/16, 112/16));
        feature[i] = cv::mean(block_mat)[0] / 255.0f;
    }

    // L2 归一化
    float norm = std::sqrt(std::inner_product(
        feature.begin(), feature.end(), feature.begin(), 0.0f));
    if (norm > 1e-6f) {
        for (auto& v : feature) v /= norm;
    }
    return feature;
}

float FaceRecognitionLogic::cosine_similarity(const FeatureVec& a,
                                               const FeatureVec& b) {
    if (a.empty() || b.empty() || a.size() != b.size()) return 0.0f;
    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        dot   += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a < 1e-6f || norm_b < 1e-6f) return 0.0f;
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

std::pair<std::string, float> FaceRecognitionLogic::find_best_match(
    const FeatureVec& embedding) {
    std::string best_id;
    float best_score = 0.0f;

    for (const auto& record : db_) {
        float sim = cosine_similarity(embedding, record.embedding);
        if (sim > best_score) {
            best_score = sim;
            best_id    = record.person_id + ":" + record.name;
        }
    }

    if (best_score >= match_threshold_) {
        return {best_id, best_score};
    }
    return {"unknown", best_score};
}

bool FaceRecognitionLogic::process(Frame& frame) {
    if (frame.detections.empty()) {
        frame.business_result = "no faces detected";
        return true;
    }

    // 对每个检测框做人脸识别
    std::string result_json = "{\"faces\":[";
    for (size_t i = 0; i < frame.detections.size(); i++) {
        const auto& det = frame.detections[i];

        // 提取特征
        FeatureVec emb = extract_feature(*frame.image, det);

        // 比对数据库
        auto [match_id, score] = find_best_match(emb);

        // 记录结果
        FaceInfo face;
        face.box         = det;
        face.embedding   = emb;
        face.match_id    = match_id;
        face.match_score = score;
        frame.faces.push_back(face);

        if (i > 0) result_json += ",";
        result_json += "{\"id\":\"" + match_id + "\",\"score\":" +
                       std::to_string(score) + "}";

    }
    result_json += "]}";

    frame.business_result = result_json;
    return true;
}

// ============================================================================
// DetectionCountLogic
// ============================================================================
bool DetectionCountLogic::process(Frame& frame) {
    int person_count = 0;
    for (const auto& d : frame.detections) {
        if (d.class_id == target_class_) person_count++;
    }
    count_ += person_count;  // 累计（每帧叠加）

    char buf[128];
    snprintf(buf, sizeof(buf),
             "detected %d persons (total: %d)", person_count, count_);
    frame.business_result = buf;
    return true;
}

// ============================================================================
// RopeJumpLogic (框架——接入你旧代码的 SequenceRacCounter 逻辑)
// ============================================================================
bool RopeJumpLogic::process(Frame& frame) {
    // ================================================================
    // 这里接入你旧代码里的跳绳计数逻辑:
    //
    //   SequenceRacCounter counter;
    //   counter.feed(frame.detections, frame.timestamp_ms);
    //   jump_count_ = counter.get_count();
    //   frame.business_result = "jumps: " + std::to_string(jump_count_);
    //
    // 当前为框架占位
    // ================================================================
    for (const auto& d : frame.detections) {
        if (d.class_id == cfg_.rope_class_id) {
            jump_count_++;
            fprintf(stderr, "[RopeJump] rope detected, count=%d\n", jump_count_);
        }
    }
    frame.business_result = "jumps: " + std::to_string(jump_count_);
    return true;
}
