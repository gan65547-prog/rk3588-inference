#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>

#include "business_face.h"
#include "pipeline.h"

void print_usage(const char* prog) {
    printf("Usage: %s [options]\n", prog);
    printf("\nOptions:\n");
    printf("  -m <path>    Model path (required)\n");
    printf("  -v <path>    Video file path\n");
    printf("  -c <int>     Camera index  (default: 0)\n");
    printf("  -W <int>     Camera width  (default: 640)\n");
    printf("  -H <int>     Camera height (default: 480)\n");
    printf("  -t <int>     Inference threads (default: 2)\n");
    printf("  --conf <f>   Confidence threshold (default: 0.25)\n");
    printf("  --nms <f>    NMS threshold (default: 0.45)\n");
    printf("  --mode <s>   Business mode: face/detect/jump (default: detect)\n");
    printf("  --headless   No GUI display (for server/VM)\n");
}

int main(int argc, char** argv) {
    std::string model_path, video_path, mode = "detect";
    int cam_idx = 0, cam_w = 640, cam_h = 480, threads = 2;
    float conf_thr = 0.25f, nms_thr = 0.45f;
    bool use_camera = true;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-m" && i+1 < argc) model_path = argv[++i];
        else if (arg == "-v" && i+1 < argc) { video_path = argv[++i]; use_camera = false; }
        else if (arg == "-c" && i+1 < argc) cam_idx = std::atoi(argv[++i]);
        else if (arg == "-W" && i+1 < argc) cam_w = std::atoi(argv[++i]);
        else if (arg == "-H" && i+1 < argc) cam_h = std::atoi(argv[++i]);
        else if (arg == "-t" && i+1 < argc) threads = std::atoi(argv[++i]);
        else if (arg == "--conf" && i+1 < argc) conf_thr = std::atof(argv[++i]);
        else if (arg == "--nms"  && i+1 < argc) nms_thr  = std::atof(argv[++i]);
        else if (arg == "--mode" && i+1 < argc) mode = argv[++i];
    }

    if (model_path.empty()) { print_usage(argv[0]); return 1; }

    printf("=== Edge AI Pipeline (headless) ===\n");
    printf("model:  %s\n", model_path.c_str());
    printf("source: %s\n", use_camera ? "camera" : video_path.c_str());
    printf("threads: %d  conf=%.2f nms=%.2f  mode=%s\n\n", threads, conf_thr, nms_thr, mode.c_str());

    // ---- Business logic ----
    std::shared_ptr<IBusinessLogic> biz_logic;
    if (mode == "face") {
        biz_logic = std::make_shared<FaceRecognitionLogic>(0.6f);
    } else if (mode == "jump") {
        biz_logic = std::make_shared<RopeJumpLogic>();
    } else {
        biz_logic = std::make_shared<DetectionCountLogic>(0);
    }

    // ---- Build pipeline ----
    Pipeline pipeline;
    if (use_camera) pipeline.set_source(cam_idx, cam_w, cam_h, 30.0);
    else            pipeline.set_source(video_path);
    pipeline.set_preprocess(640, 640)
            .set_infer(model_path, threads, conf_thr, nms_thr)
            .set_business(biz_logic)
            .set_output_queue(8);

    if (!pipeline.build()) { fprintf(stderr, "build fail\n"); return 1; }

    // ---- Run ----
    auto t_start = std::chrono::steady_clock::now();
    pipeline.run();

    int frame_count = 0, total_dets = 0, empty_count = 0;
    while (empty_count < 30) {
        auto frame = pipeline.get_result(100);
        if (!frame) { empty_count++; continue; }
        empty_count = 0;
        frame_count++;
        total_dets += frame->detections.size();

        if (frame_count <= 5 || frame_count % 10 == 0) {
            printf("frame#%zu: %zu dets, biz=%s\n",
                   frame->seq_num, frame->detections.size(),
                   frame->business_result.c_str());
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();

    pipeline.stop();

    // ---- Stats ----
    printf("\n=== Results ===\n");
    printf("Frames:     %d\n", frame_count);
    printf("Detections: %d total (%.1f/frame)\n", total_dets, (double)total_dets/frame_count);
    printf("Time:       %.1fs (%.1f FPS)\n", elapsed, frame_count/elapsed);
    pipeline.dump_stats();

    if (mode == "detect") {
        auto* l = dynamic_cast<DetectionCountLogic*>(biz_logic.get());
        if (l) printf("Person count: %d\n", l->get_count());
    } else if (mode == "jump") {
        auto* l = dynamic_cast<RopeJumpLogic*>(biz_logic.get());
        if (l) printf("Jump count: %d\n", l->get_jump_count());
    }

    printf("Done.\n");
    return 0;
}
