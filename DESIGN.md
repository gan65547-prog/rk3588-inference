# RK3588 推理管线设计笔记

不是文档，是设计决策记录。每条写清楚：为什么这样做、反面案例、适用边界。

---

## 一、单帧推理：三段式

### 1.1 数据流

```
load_image → letterbox → rknn_run → decode → NMS → remap → draw
    ↑            ↑           ↑         ↑        ↑       ↑
  入图      统一到模型      NPU推理   网格解码  去重   坐标还原
           输入尺寸                         到原图
```

### 1.2 为什么三段而不是两段

预处理和后处理对偶存在：letterbox 产生的 pad/scale 参数，后处理坐标还原时原样消耗。如果把预处理塞进推理函数内部不返回几何参数，后处理就拿不到映射关系。

反面案例：旧代码 `TInferDet::pre_process` 返回 void，把 letterbox 参数存成成员变量 `m_padding` / `m_scale4lb`，多次推理时如果输入图片尺寸不同会互相覆盖。

这里的做法：`LetterBox` 是栈上临时变量，在 `infer()` 内部生成并传给 `postprocess()`，线程安全。

### 1.3 RAII 管理 rknn_context

```cpp
class ModelContext {
    rknn_context ctx_ = 0;
    ~ModelContext() { if (ctx_) rknn_destroy(ctx_); }
    // 禁止拷贝，允许移动
};
```

反面案例：rknn_model_zoo 官方代码，`init_yolov5_model` 和 `release_yolov5_model` 分离，中间隔着 main 函数几百行，如果中间 return 忘了调 release 就泄漏 NPU 资源。

### 1.4 量化感知后处理：双路径而非模板

```cpp
if (is_quant_)
    decode_grid_i8(input, zp, scale, ...);
else
    decode_grid_fp32(input, ...);
```

为什么不用模板？FP32 和 INT8 的解码公式完全一样，区别只在阈值比较前要不要做 dequant。模板会导致代码膨胀。每个模型加载后量化状态固定，运行时判断一次足够了。

反面案例：官方代码 `process_u8` / `process_i8` / `process_fp32` 三个函数 90% 重复。解码公式变更要改三个地方。

### 1.5 CLI 参数化阈值

```bash
./yolo_infer model.rknn bus.jpg -c 0.4 -n 0.5
```

反面案例：官方代码 `#define BOX_THRESH 0.25`，改阈值 = 重新编译 = 慢。

### 1.6 模型上下文 = 纯数据，不包含业务逻辑

ModelContext 只持有 RKNN 资源和元信息。不塞业务逻辑（画框、计数、报警），不塞预处理（ImageProcess 独立），不塞后处理细节。这是单一职责在嵌入式 C++ 里的应用。

反面案例：旧代码 `TInferDet` 同时管模型加载、前处理、后处理、异步推理、anchor 配置、置信度表，一个类 600 行。

---

## 二、视频管线：四阶段流水线

### 2.1 整体架构

```
  Source              Preprocess           Infer (N workers)      Business         Output
  (采集线程)           (预处理线程)          (推理线程池)            (业务线程)        (主线程)
      │                    │                    │                    │                │
      ├─ Frame(seq=N) ──→  │                    │                    │                │
      │                    ├─ letterbox ────→    │                    │                │
      │                    ├─ BGR→RGB           ├─ rknn_run()        │                │
      │                    │                    ├─ decode + NMS      │                │
      │                    │                    ├─ 保序输出 ─────→    │                │
      │                    │                    │                    ├─ process()     │
      │                    │                    │                    ├─ 写结果 ───→   │
      │                    │                    │                    │                ├─ display
```

四个阶段解耦，每个阶段有自己的线程和输入/输出队列。阶段之间通过 `BoundedQueue<shared_ptr<Frame>>` 连接。

### 2.2 为什么四段而不是全部塞进一个 lambda

kaylorchen 的做法是预处理→推理→后处理全在 `pool_->enqueue(lambda)` 里完成。这在小规模场景（单相机、单业务）是对的，但当业务逻辑变复杂（人脸识别需要额外特征提取、数据库比对）时，lambda 膨胀，且业务逻辑和推理逻辑耦合。

四个独立阶段的好处：
- **Source** 可以对接不同输入源（Camera V4L2 / RTSP / 视频文件），只改这一处
- **Preprocess** 只做几何变换，不感知 NPU
- **Infer** 只做 NPU 推理 + 解码，不感知业务
- **Business** 通过 IBusinessLogic 接口注入，运行时可替换

反面案例：旧代码一个 `TInferManager` 同时管采集、推理、tracking、跳绳计数、HTTP 上报，2000+ 行。

### 2.3 队列容量控制背压

每个队列有固定容量（src→pre: 4, pre→inf: 4, inf→biz: 8），生产者满则阻塞。这比无界队列的好处：

- 内存有上限（不会因为推理慢于采集而 OOM）
- 天然背压：下游慢则上游自动减速
- 队列深度即监控指标

```cpp
// 跳帧策略的替代：有界队列满时阻塞采集，保持实时性
BoundedQueue<shared_ptr<Frame>> pre_to_infer_(4);  // 最多缓存 4 帧
```

反面案例：kaylorchen 的 `result_queue_` 是无界 `std::queue`，推理波动时内存增长。

### 2.4 保序输出：priority_queue + next_seq

多核并发推理时，帧 3 可能比帧 2 先完成。对有状态业务（跟踪、计数），乱序会导致逻辑错误。

```cpp
// InferStage: 每个 worker 推理完后放入 ready_queue_
// 单独一个 drain 逻辑按 seq 顺序输出
std::priority_queue<Frame, vector<Frame>, FrameCompare> ready_queue_;  // min-heap
uint64_t next_seq_to_output_ = 0;

// 只有 seq == next_seq 的帧才会被推入下游
while (!ready_queue_.empty() && ready_queue_.top()->seq_num == next_seq_to_output_) {
    out_q_->push(ready_queue_.top());
    ready_queue_.pop();
    next_seq_to_output_++;
}
```

反面案例：kaylorchen 不做保序，旧代码用 `TAsyncInOutDataList` 做了环形 buffer 保序但逻辑分散。

### 2.5 策略模式抽象业务流程

```cpp
class IBusinessLogic {
public:
    virtual bool process(Frame& frame) = 0;
    virtual const char* name() const = 0;
};

// 三种具体实现：
FaceRecognitionLogic   // 人脸识别
DetectionCountLogic    // 检测计数
RopeJumpLogic          // 跳绳计数
```

不同业务只需要实现 `process()` 即可插入管线，其余阶段（采集、预处理、推理）完全复用。

为什么不用模板？业务类数量少、不频繁变动，虚函数开销在整个推理链路中可忽略（NPU 推理占 90%+ 时间）。如果是性能热点才考虑 CRTP。

反面案例：旧代码每个项目（E003~E998）各自 copy 一套采集+推理+业务代码，修改底层逻辑需要改 9 个地方。

### 2.6 Builder 模式组装管线

```cpp
Pipeline pipeline;
pipeline.set_source(0, 640, 480, 30.0)       // 摄像头
        .set_preprocess(640, 640)             // 模型输入尺寸
        .set_infer("yolov5.rknn", 2)          // 模型+推理线程数
        .set_business(my_face_logic)          // 注入业务逻辑
        .build();
pipeline.run();
```

为什么用 Builder？管线组件多（4 个阶段 × 各自的配置参数），构造函数参数列表会爆炸。Builder 让每个配置项有名字，链式调用可读。

为什么不用配置文件（JSON/YAML）？嵌入式场景配置项少，硬编码够用。如果配置项超过 20 个再引入配置文件，避免过度设计。

---

## 三、关键风险与对策

### 3.1 结果乱序 → 保序输出

多核并发推理时，帧 1（核心 0）可能比帧 0（核心 1）先完成。对画面显示没问题，对跳绳计数、行为分析等有时序依赖的场景会错位。

**对策**：每帧分配递增序列号，InferStage 用 priority_queue 按 seq 排序输出。

### 3.2 无界队列 → 有界队列

如果推理慢于采集（比如复杂场景 NPU 耗时波动），无界队列无限增长，内存炸。

**对策**：BoundedQueue 设最大容量。满了就阻塞采集（背压），保证内存有上限。

### 3.3 推理超时

NPU 推理偶尔会卡住（硬件异常、驱动 bug），工作线程永久阻塞。

**对策**：推理超时监控 + 看门狗重置 rknn_context。生产环境必备，社区 demo 没有。（当前实现未加，需补）

### 3.4 错误传播

任何阶段出错（采集失败、推理失败、业务异常），错误信息随 Frame 向下游传递，不抛异常。

```cpp
struct Frame {
    bool   error     = false;
    std::string error_msg;
    // ...
};
```

BusinessStage 看到 `frame->error == true` 直接透传，主线程根据 error 决定丢弃或告警。

---

## 四、rbknn_dup_context：一份权重，多个推理上下文

**这是整个设计里最重要的技术决策。**

RK3588 有 3 个 NPU 核心。如果每个线程独立 `rknn_init`，模型权重复制 3 份（YOLOv5nu 7MB × 3 = 21MB）。

```cpp
// 第一个线程：完整加载（权重驻留内存，~7MB）
rknn_init(&ctx0, model_data, model_len, 0, NULL);

// 其余线程：复制上下文（共享同一份权重，各占独立推理状态）
rknn_dup_context(&ctx0, &ctx1);
rknn_dup_context(&ctx0, &ctx2);
```

每个上下文绑定不同 NPU 核心：

```cpp
rknn_set_core_mask(ctx0, RKNN_NPU_CORE_0);
rknn_set_core_mask(ctx1, RKNN_NPU_CORE_1);
rknn_set_core_mask(ctx2, RKNN_NPU_CORE_2);
```

反面案例：旧代码每个模型实例各自 `rknn_init`，3 核心跑同模型时浪费 2 份权重的内存。

---

## 五、什么没有做

- **异步推理 API**：单帧先做对，多线程+队列是第二步。异步引入的内存生命周期和结果顺序性需要额外的设计验证。当前已通过 InferStage + 保序输出实现。
- **视频编解码**：GStreamer/MPP 硬件编解码是另一个层次的问题，跟推理管线解耦。当前用 OpenCV VideoCapture（V4L2 MJPEG / 文件）做采集，够用。
- **多模型管理**：多个不同类型的模型共享 NPU 需要模型切换调度 + `rknn_set_core_mask` + 权重换入换出策略。当前每个 InferStage 只加载一个模型。多模型场景可以启动多个 InferStage 分配不同 NPU 核心。
- **异常处理**：嵌入式 C++ 不用异常（代码膨胀 + 不可预测），用返回值 + Frame::error 传播。
- **C 语言实现**：部分场景（内核模块、小系统）不能依赖 C++ STL，需要纯 C 版本。核心 API 都是 C 的（rknn_api.h），C 包装是可行的。
- **推理超时看门狗**：当前未实现，生产环境需要。

---

## 六、代码量对比（设计质量 ≠ 代码量）

| | 单帧核心逻辑 | 视频管线 | 后处理 | 业务逻辑 | 总计 |
|---|---|---|---|---|---|
| rknn_model_zoo (官方) | ~250 行 | 无 | ~600 行 × 3 份 | 无 | ~2000 |
| kaylorchen (社区) | ~300 行 | ~200 行 | ~400 行 | 无 | ~3000 |
| 旧代码 MiniRknn | ~600 行/模型 | ~2000 行 | ~800 行 | 耦合在管线里 | ~90000 |
| 本设计 | ~440 行 | ~370 行 | ~250 行 | ~180 行 | ~1300 |

最好的设计不是最少的代码，是改一个地方不需要改另外十个地方。

---

## 七、参考仓库

| 仓库 | 看点 |
|------|------|
| [airockchip/rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) | 官方 C++ 推理示例，26 种模型，单帧 |
| [kaylorchen/rk3588-yolo-demo](https://github.com/kaylorchen/rk3588-yolo-demo) | 社区最佳视频推理管线，多核并发 |
| [FengD/object_detection_tracking_rk3588](https://github.com/FengD/object_detection_tracking_rk3588) | 检测+ByteTrack 跟踪 |
| [Qengineering](https://github.com/Qengineering) 系列 | VLM 大模型在 RK3588 上的 C++ 部署 |
| [rockchip-linux/rknpu2](https://github.com/rockchip-linux/rknpu2) | RK3588 NPU SDK (C API 头文件+库) |
