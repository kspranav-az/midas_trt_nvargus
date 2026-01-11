#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/camera_info.hpp>

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#include <fstream>
#include <vector>
#include <chrono>
#include <stdexcept>
#include <cstring>

#include <ament_index_cpp/get_package_share_directory.hpp>

using namespace nvinfer1;

/* ================= CONFIG ================= */
#define CAM_W 1280
#define CAM_H 720
#define NET_W 256
#define NET_H 256

/* ================= CUDA PREPROCESS ================= */
extern "C" void cuda_preprocess(
    unsigned char* src,
    float* dst,
    int srcW, int srcH,
    int dstW, int dstH
);

/* ================= ENGINE PATH ================= */
std::string ENGINE_PATH =
  ament_index_cpp::get_package_share_directory("midas_trt_nvargus") +
  "/models/midas_fp16.engine";

/* ================= TRT LOGGER ================= */
class Logger : public ILogger {
public:
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} gLogger;

/* ================= NODE ================= */
class MidasV4L2Node : public rclcpp::Node {
public:
    MidasV4L2Node() : Node("midas_v4l2_node")
    {
        RCLCPP_INFO(get_logger(),
            "V4L2 → CUDA → TensorRT → ROS2 (image_raw + depth_raw + camera_info)");

        init_camera();
        init_trt();
        init_camera_info();

        rgb_pub_ = create_publisher<sensor_msgs::msg::Image>(
            "/camera/left/image_raw",
            rclcpp::SensorDataQoS());

        depth_pub_ = create_publisher<sensor_msgs::msg::Image>(
            "/camera/left/depth_raw",
            rclcpp::SensorDataQoS());

        caminfo_pub_ = create_publisher<sensor_msgs::msg::CameraInfo>(
            "/camera/left/camera_info",
            rclcpp::SensorDataQoS());

        timer_ = create_wall_timer(
            std::chrono::milliseconds(1),
            std::bind(&MidasV4L2Node::loop, this));
    }

    ~MidasV4L2Node()
    {
        cudaStreamDestroy(stream_);
        cudaFree(d_rgb_);
        cudaFree(d_input_);
        cudaFree(d_output_);
        munmap(cam_buf_, cam_buf_len_);
        close(cam_fd_);
    }

private:
    /* ================= CAMERA ================= */
    int cam_fd_{-1};
    void* cam_buf_{nullptr};
    size_t cam_buf_len_{0};

    /* ================= TENSORRT ================= */
    IExecutionContext* ctx_{nullptr};
    float* d_input_{nullptr};
    float* d_output_{nullptr};
    unsigned char* d_rgb_{nullptr};
    cudaStream_t stream_{};

    /* ================= ROS ================= */
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr rgb_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_pub_;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr caminfo_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    sensor_msgs::msg::CameraInfo cam_info_;

    /* ================= FPS ================= */
    int frames_{0};
    std::chrono::steady_clock::time_point t0_ =
        std::chrono::steady_clock::now();

    /* ================= CAMERA INIT ================= */
    void init_camera()
    {
        cam_fd_ = open("/dev/video0", O_RDWR);
        if (cam_fd_ < 0)
            throw std::runtime_error("Failed to open /dev/video0");

        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = CAM_W;
        fmt.fmt.pix.height = CAM_H;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_RGB24;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        ioctl(cam_fd_, VIDIOC_S_FMT, &fmt);

        v4l2_requestbuffers req{};
        req.count = 1;
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        req.memory = V4L2_MEMORY_MMAP;
        ioctl(cam_fd_, VIDIOC_REQBUFS, &req);

        v4l2_buffer buf{};
        buf.type = req.type;
        buf.memory = req.memory;
        buf.index = 0;
        ioctl(cam_fd_, VIDIOC_QUERYBUF, &buf);

        cam_buf_len_ = buf.length;
        cam_buf_ = mmap(nullptr, buf.length,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED, cam_fd_,
                        buf.m.offset);

        ioctl(cam_fd_, VIDIOC_QBUF, &buf);
        int type = req.type;
        ioctl(cam_fd_, VIDIOC_STREAMON, &type);
    }

    /* ================= CAMERA INFO ================= */
    void init_camera_info()
    {
        cam_info_.width  = CAM_W;
        cam_info_.height = CAM_H;
        cam_info_.distortion_model = "plumb_bob";

        // Placeholder intrinsics (replace with calibration!)
        double fx = CAM_W;
        double fy = CAM_W;
        double cx = CAM_W / 2.0;
        double cy = CAM_H / 2.0;

        cam_info_.k = {fx, 0, cx,
                       0, fy, cy,
                       0, 0, 1};

        cam_info_.p = {fx, 0, cx, 0,
                       0, fy, cy, 0,
                       0, 0, 1, 0};

        cam_info_.d = {0, 0, 0, 0, 0};
        cam_info_.r = {1, 0, 0,
                       0, 1, 0,
                       0, 0, 1};
    }

    /* ================= TRT INIT ================= */
    void init_trt()
    {
        std::ifstream f(ENGINE_PATH, std::ios::binary);
        if (!f)
            throw std::runtime_error("Failed to open TensorRT engine");

        f.seekg(0, std::ios::end);
        size_t size = f.tellg();
        f.seekg(0, std::ios::beg);

        std::vector<char> engineData(size);
        f.read(engineData.data(), size);

        IRuntime* runtime = createInferRuntime(gLogger);
        ICudaEngine* engine =
            runtime->deserializeCudaEngine(engineData.data(), size);

        ctx_ = engine->createExecutionContext();

        cudaMalloc(&d_rgb_, CAM_W * CAM_H * 3);
        cudaMalloc(&d_input_, 3 * NET_W * NET_H * sizeof(float));
        cudaMalloc(&d_output_, NET_W * NET_H * sizeof(float));

        ctx_->setInputTensorAddress(
            engine->getIOTensorName(0), d_input_);
        ctx_->setOutputTensorAddress(
            engine->getIOTensorName(1), d_output_);

        cudaStreamCreate(&stream_);
    }

    /* ================= LOOP ================= */
    void loop()
    {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        ioctl(cam_fd_, VIDIOC_DQBUF, &buf);

        rclcpp::Time stamp = now();

        /* ---------- image_raw ---------- */
        sensor_msgs::msg::Image rgb_msg;
        rgb_msg.header.stamp = stamp;
        rgb_msg.header.frame_id = "camera";
        rgb_msg.height = CAM_H;
        rgb_msg.width  = CAM_W;
        rgb_msg.encoding = "rgb8";
        rgb_msg.step = CAM_W * 3;
        rgb_msg.data.resize(CAM_W * CAM_H * 3);
        memcpy(rgb_msg.data.data(), cam_buf_, rgb_msg.data.size());

        rgb_pub_->publish(rgb_msg);

        /* ---------- camera_info ---------- */
        cam_info_.header = rgb_msg.header;
        caminfo_pub_->publish(cam_info_);

        /* ---------- CUDA + TRT ---------- */
        cudaMemcpyAsync(
            d_rgb_, cam_buf_,
            CAM_W * CAM_H * 3,
            cudaMemcpyHostToDevice,
            stream_);

        cuda_preprocess(
            d_rgb_, d_input_,
            CAM_W, CAM_H,
            NET_W, NET_H);

        ctx_->enqueueV3(stream_);
        cudaStreamSynchronize(stream_);

        /* ---------- depth_raw ---------- */
        sensor_msgs::msg::Image depth_msg;
        depth_msg.header = rgb_msg.header;
        depth_msg.height = NET_H;
        depth_msg.width  = NET_W;
        depth_msg.encoding = "32FC1";
        depth_msg.step = NET_W * sizeof(float);
        depth_msg.data.resize(depth_msg.step * depth_msg.height);

        cudaMemcpy(
            depth_msg.data.data(),
            d_output_,
            depth_msg.data.size(),
            cudaMemcpyDeviceToHost);

        depth_pub_->publish(depth_msg);

        ioctl(cam_fd_, VIDIOC_QBUF, &buf);

        /* ---------- FPS ---------- */
        frames_++;
        auto t1 = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(t1 - t0_).count() >= 1.0) {
            RCLCPP_INFO(get_logger(), "FPS: %d", frames_);
            frames_ = 0;
            t0_ = t1;
        }
    }
};

/* ================= MAIN ================= */
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MidasV4L2Node>());
    rclcpp::shutdown();
    return 0;
}

