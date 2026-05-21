# Edge AI Pipeline

C++ inference pipeline for RK3588 edge devices. Four-stage流水线架构：采集 → 预处理 → 推理 → 业务逻辑。

当前使用 **ONNX Runtime** 作为推理后端（VM 开发/测试），板上部署时切换为 **RKNN API**。

## 架构

```
Source ──→ Preprocess ──→ Infer (N threads) ──→ Business ──→ Output
 BGR         letterbox       ONNX/RKNN            strategy      stats
              BGR→RGB         NMS+remap           pattern
```

### 目录

```
.
├── model_ctx.h / .cpp    # 模型上下文 (ONNX Runtime, PIMPL)
├── main.cpp              # 单帧推理 CLI demo
├── pipeline/
│   ├── frame.h           # Frame 数据结构 (贯穿全管线)
│   ├── bounded_queue.h   # 有界阻塞队列 (backpressure)
│   ├── pipeline.h / .cpp # 四阶段流水线 + Builder 编排
│   ├── business_face.h   # IBusinessLogic 接口 + 实现
│   ├── business_face.cpp # 人脸识别 / 检测计数 / 跳绳逻辑
│   └── main_face.cpp     # 管线入口 (headless)
├── CMakeLists.txt
└── DESIGN.md             # 设计决策记录
```

### 数据类型 (定义于 model_ctx.h)

| 类型 | 说明 |
|------|------|
| `DetectBox` | 单检测框: x1,y1,x2,y2, confidence, class_id |
| `DetectResult` | 检测结果列表 |
| `LetterBox` | letterbox 几何参数: x_pad, y_pad, scale |
| `ImageBuffer` | RGB888 图像, HWC layout |

### 推理入口

```cpp
// 完整推理（含 letterbox 预处理）— 单帧 CLI 用
bool infer(const ImageBuffer& image, DetectResult& result,
           float conf_thres = 0.25f, float nms_thres = 0.45f);

// 管线用 — 预处理由 PreprocessStage 完成
bool infer_raw(const uint8_t* pre_data, int w, int h, int c,
               const LetterBox& lb, DetectResult& result,
               float conf_thres = 0.25f, float nms_thres = 0.45f);
```

## 构建

### 依赖

- CMake >= 3.14, C++17
- OpenCV 4.x
- ONNX Runtime (或 RKNN API)

### 编译

```bash
# 指定 ONNX Runtime 路径
cmake -B build -DONNXRUNTIME_DIR=/path/to/onnxruntime
cmake --build build -j$(nproc)

# 板上部署时指定 RKNN 路径
cmake -B build -DONNXRUNTIME_DIR=/path/to/rknn_sdk
```

生成两个可执行文件：
- `yolo_infer` — 单帧图片推理
- `edge_ai_pipeline` — 视频/摄像头管线

## 使用

### 单帧推理

```bash
./yolo_infer model.onnx image.jpg -c 0.25 -n 0.45 -o output.jpg
```

### 视频管线

```bash
# 检测模式
./edge_ai_pipeline -m model.onnx -v video.mp4 -t 4 --mode detect

# 人脸识别模式
./edge_ai_pipeline -m model.onnx -v video.mp4 -t 2 --mode face

# 摄像头
./edge_ai_pipeline -m model.onnx -c 0 -t 3 --mode detect

# 动态调整阈值 (SIGUSR1/SIGUSR2)
kill -USR1 $(pidof edge_ai_pipeline)  # conf +0.05
kill -USR2 $(pidof edge_ai_pipeline)  # conf -0.05
```

### Pipeline 代码示例

```cpp
Pipeline pipe;
pipe.set_source("video.mp4")
    .set_preprocess(640, 640)
    .set_infer("model.onnx", 4, 0.25f, 0.45f)
    .set_business(std::make_shared<DetectionCountLogic>())
    .set_output_queue(16);

pipe.build();
pipe.run();

while (running) {
    auto frame = pipe.get_result(500);
    if (frame && !frame->error) {
        printf("frame %d: %zu detections\n",
               frame->seq_num, frame->detections.size());
    }
}
pipe.stop();
```

## Python 验证

`../python/test_pipeline.py` — 管线逻辑的 Python 复现，用于：
- 快速验证 BoundedQueue / 保序输出 / 策略模式
- C++ 实现前的逻辑 cross-check
- CI 可运行的纯算法测试（无 ONNX/RKNN 依赖）

## 设计原则

- **PIMPL**: ModelContext 隐藏 ONNX Runtime 头文件，编译隔离
- **保序输出**: 推理线程池无序执行，priority_queue 按 seq_num 保序
- **Backpressure**: BoundedQueue 满时 push 阻塞，防止内存爆炸
- **策略模式**: IBusinessLogic 接口，业务逻辑热替换
- **Builder**: Pipeline 链式配置，build() 后 run()
- **头文件轻量**: frame.h 只定义数据结构，不引入重依赖

详见 [DESIGN.md](DESIGN.md)

## License

MIT
