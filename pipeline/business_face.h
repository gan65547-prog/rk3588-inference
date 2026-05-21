#pragma once

#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "pipeline.h"

// ---------------------------------------------------------------------------
// 人脸数据库条目
// ---------------------------------------------------------------------------
struct FaceRecord {
    std::string   person_id;   // 人员ID (工号/学号/手机号)
    std::string   name;        // 姓名
    FeatureVec    embedding;   // 512 维特征向量
};

// ---------------------------------------------------------------------------
// 人脸识别业务逻辑
//
// 流程: 检测结果 → 提取特征 → 比对数据库 → 写入匹配结果
//
// 这是 IBusinessLogic 的一个具体实现。不同业务只需要实现自己的
// IBusinessLogic::process() 即可插入管线，例如:
//   - 跳绳计数:     detect → count → score
//   - 安防告警:     detect → match_blacklist → alert
//   - 考勤打卡:     detect → match_employee → punch_time
//   - 行为分析:     detect → track → analyze_behavior
// ---------------------------------------------------------------------------
class FaceRecognitionLogic : public IBusinessLogic {
public:
    FaceRecognitionLogic(float match_threshold = 0.6f);

    // IBusinessLogic 接口
    bool process(Frame& frame) override;
    const char* name() const override { return "FaceRecognition"; }

    // 人脸库管理
    void add_face(const std::string& person_id, const std::string& name,
                  const FeatureVec& embedding);
    void remove_face(const std::string& person_id);
    size_t db_size() const { return db_.size(); }

private:
    // 从检测框裁剪人脸区域，提取特征向量
    // 实际部署时此处调用 ArcFace RKNN 模型
    FeatureVec extract_feature(const cv::Mat& image, const DetectBox& face_box);

    // 在数据库中查找最匹配的人脸
    std::pair<std::string, float> find_best_match(const FeatureVec& embedding);

    // 余弦相似度
    static float cosine_similarity(const FeatureVec& a, const FeatureVec& b);

    float match_threshold_;
    std::vector<FaceRecord> db_;
};

// ---------------------------------------------------------------------------
// 通用检测业务逻辑 (示例：人员检测 + 计数)
// ---------------------------------------------------------------------------
class DetectionCountLogic : public IBusinessLogic {
public:
    DetectionCountLogic(int target_class = 0)  // 0 = person
        : target_class_(target_class) {}

    bool process(Frame& frame) override;
    const char* name() const override { return "DetectionCount"; }

    int get_count() const { return count_; }
    void reset() { count_ = 0; }

private:
    int target_class_;
    int count_ = 0;
};

// ---------------------------------------------------------------------------
// 跳绳计数业务逻辑 (示例框架——你已有的业务)
// ---------------------------------------------------------------------------
class RopeJumpLogic : public IBusinessLogic {
public:
    struct Config {
        float jump_threshold = 0.3f;   // 判定为跳跃的阈值
        int   rope_class_id  = 0;      // 绳子的类别ID
        int   person_class_id = 0;     // 人的类别ID
    };

    RopeJumpLogic() : cfg_() {}
    explicit RopeJumpLogic(const Config& cfg) : cfg_(cfg) {}

    bool process(Frame& frame) override;
    const char* name() const override { return "RopeJump"; }

    int  get_jump_count() const { return jump_count_; }
    void reset() { jump_count_ = 0; }

private:
    Config cfg_;
    int jump_count_ = 0;
    // 这里复用你旧代码里的 SequenceRacCounter 逻辑
};
