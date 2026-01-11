#include <NvInfer.h>
#include <cuda_runtime.h>

#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/allocators/gstdmabuf.h>

#include <nvbufsurface.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <chrono>
#include <fstream>
#include <vector>
#include <iostream>

#include <ament_index_cpp/get_package_share_directory.hpp>


using namespace nvinfer1;
using namespace std::chrono;

/* ---------------- CONFIG ---------------- */
#define CAM_W 1280
#define CAM_H 720
#define NET_W 256
#define NET_H 256
/* #define ENGINE_PATH "midas_fp16.engine" */


std::string ENGINE_PATH =
  ament_index_cpp::get_package_share_directory("midas_trt_nvargus") +
  "/models/midas_fp16.engine";


/* -------- CUDA PREPROCESS DECL --------- */
extern "C" void cuda_preprocess_nv12(
    unsigned char* yPlane,
    float* output,
    int width,
    int height,
    cudaStream_t stream);

/* -------------- LOGGER ----------------- */
class Logger : public ILogger {
public:
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} gLogger;

/* -------------------------------------- */
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("midas_nvargus_node");

    auto pub =
        node->create_publisher<sensor_msgs::msg::Image>(
            "/midas/depth", 10);

    gst_init(&argc, &argv);

    std::cout << "NVArgus → NVMM → DMABUF → CUDA → TensorRT (MiDaS)\n";

    /* ---------- Load TensorRT engine ---------- */
    std::ifstream f(ENGINE_PATH, std::ios::binary);
    if (!f) {
        RCLCPP_ERROR(node->get_logger(), "Failed to open engine");
        return -1;
    }

    f.seekg(0, f.end);
    size_t size = f.tellg();
    f.seekg(0, f.beg);

    std::vector<char> engineData(size);
    f.read(engineData.data(), size);
    f.close();

    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine =
        runtime->deserializeCudaEngine(engineData.data(), size);
    IExecutionContext* ctx = engine->createExecutionContext();

    const char* inputName  = engine->getIOTensorName(0);
    const char* outputName = engine->getIOTensorName(1);

    float* dInput;
    float* dOutput;
    float* hDepth;

    cudaMalloc(&dInput, 3 * NET_W * NET_H * sizeof(float));
    cudaMalloc(&dOutput, NET_W * NET_H * sizeof(float));
    hDepth = new float[NET_W * NET_H];

    ctx->setTensorAddress(inputName, dInput);
    ctx->setTensorAddress(outputName, dOutput);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    /* ---------- GStreamer pipeline ---------- */
    std::string pipeline =
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM),width=1280,height=720,format=NV12,framerate=60/1 ! "
        "appsink name=sink emit-signals=false sync=false max-buffers=1 drop=true";

    GstElement* pipe = gst_parse_launch(pipeline.c_str(), nullptr);
    GstElement* sink = gst_bin_get_by_name(GST_BIN(pipe), "sink");
    gst_element_set_state(pipe, GST_STATE_PLAYING);

    /* ---------- FPS ---------- */
    int frames = 0;
    auto t0 = steady_clock::now();

    while (rclcpp::ok()) {

        GstSample* sample =
            gst_app_sink_try_pull_sample(
                GST_APP_SINK(sink), 1000000);

        if (!sample) {
            rclcpp::spin_some(node);
            continue;
        }

        GstBuffer* buffer = gst_sample_get_buffer(sample);
        GstMemory* mem = gst_buffer_peek_memory(buffer, 0);

        if (!gst_is_dmabuf_memory(mem)) {
            gst_sample_unref(sample);
            continue;
        }

        int fd = gst_dmabuf_memory_get_fd(mem);
        NvBufSurface* surf = nullptr;

        if (NvBufSurfaceFromFd(fd, (void**)&surf) != 0 || !surf) {
            gst_sample_unref(sample);
            continue;
        }

        NvBufSurfaceMap(surf, 0, 0, NVBUF_MAP_READ);
        NvBufSurfaceSyncForDevice(surf, 0, 0);

        unsigned char* yPlane =
            (unsigned char*)surf->surfaceList[0].mappedAddr.addr[0];

        cuda_preprocess_nv12(
            yPlane, dInput,
            CAM_W, CAM_H,
            stream);

        ctx->enqueueV3(stream);

        cudaMemcpyAsync(
            hDepth, dOutput,
            NET_W * NET_H * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream);

        cudaStreamSynchronize(stream);

        NvBufSurfaceUnMap(surf, 0, 0);
        gst_sample_unref(sample);

        /* ---------- ROS publish ---------- */
        sensor_msgs::msg::Image msg;
        msg.header.stamp = node->now();
        msg.header.frame_id = "camera";
        msg.height = NET_H;
        msg.width  = NET_W;
        msg.encoding = "32FC1";
        msg.step = NET_W * sizeof(float);

        msg.data.resize(NET_W * NET_H * sizeof(float));
        memcpy(msg.data.data(), hDepth, msg.data.size());

        pub->publish(msg);

        /* ---------- FPS ---------- */
        frames++;
        auto now = steady_clock::now();
        double elapsed = duration<double>(now - t0).count();

        if (elapsed >= 1.0) {
            RCLCPP_INFO(
                node->get_logger(),
                "FPS: %.2f", frames / elapsed);
            frames = 0;
            t0 = now;
        }

        rclcpp::spin_some(node);
    }

    return 0;
}

