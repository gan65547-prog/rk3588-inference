cmake_minimum_required(VERSION 3.14)
project(edge_ai_pipeline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)

# ---- ONNX Runtime ----
# Override with: cmake -DONNXRUNTIME_DIR=/path/to/onnxruntime ...
if(NOT DEFINED ONNXRUNTIME_DIR)
    set(ONNXRUNTIME_DIR /home/gan/rktools/onnxruntime-linux-aarch64-1.26.0)
endif()

# ---- OpenCV ----
find_package(OpenCV REQUIRED)

# ---- Single-frame demo ----
add_executable(yolo_infer
    main.cpp
    model_ctx.cpp
)

target_include_directories(yolo_infer PRIVATE
    .
    ${ONNXRUNTIME_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_directories(yolo_infer PRIVATE
    ${ONNXRUNTIME_DIR}/lib
)

target_link_libraries(yolo_infer
    opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_videoio opencv_video
    onnxruntime
    pthread
)

target_compile_options(yolo_infer PRIVATE -Wall -Wextra -O2)

# ---- Pipeline demo ----
add_executable(edge_ai_pipeline
    pipeline/main_face.cpp
    pipeline/pipeline.cpp
    pipeline/business_face.cpp
    model_ctx.cpp
)

target_include_directories(edge_ai_pipeline PRIVATE
    .
    pipeline
    ${ONNXRUNTIME_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_directories(edge_ai_pipeline PRIVATE
    ${ONNXRUNTIME_DIR}/lib
)

target_link_libraries(edge_ai_pipeline
    opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui opencv_videoio opencv_video
    onnxruntime
    pthread
)

target_compile_options(edge_ai_pipeline PRIVATE -Wall -Wextra -O2)
