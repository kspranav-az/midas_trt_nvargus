#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

#include <cuda_runtime.h>

#include <vector>
#include <cmath>
#include <cstring>

/* ================= CONFIG ================= */
#define DEPTH_W 256
#define DEPTH_H 256

#define LIDAR_RAYS   180
#define LIDAR_FOV    (90.0f * M_PI / 180.0f)
#define LIDAR_ROWS   8
#define LIDAR_MIN_R  0.3f
#define LIDAR_MAX_R  6.0f

#define FX 700.0
#define CX (DEPTH_W / 2.0)

/* ================= CUDA KERNEL ================= */
extern "C" void cuda_virtual_lidar(
    const float* depth,
    float* lidar,
    int width,
    int height,
    float fx,
    float cx,
    float fov,
    int rays,
    int rows,
    float min_r,
    float max_r
);

class VirtualLidarTestNode : public rclcpp::Node {
public:
    VirtualLidarTestNode() : Node("virtual_lidar_test_node")
    {
        RCLCPP_INFO(get_logger(),
            "Virtual LiDAR TEST NODE (no camera, no TRT)");

        scan_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(
            "/virtual_scan",
            rclcpp::SensorDataQoS());

        /* Allocate host + device buffers */
        h_depth_.resize(DEPTH_W * DEPTH_H);
        h_lidar_.resize(LIDAR_RAYS);

        cudaMalloc(&d_depth_, h_depth_.size() * sizeof(float));
        cudaMalloc(&d_lidar_, h_lidar_.size() * sizeof(float));

        /* Fill fake depth (simple ramp) */
        for (int y = 0; y < DEPTH_H; y++) {
            for (int x = 0; x < DEPTH_W; x++) {
                h_depth_[y * DEPTH_W + x] =
                    1.0f + 4.0f * float(x) / DEPTH_W;  // 1m → 5m
            }
        }

        cudaMemcpy(d_depth_, h_depth_.data(),
                   h_depth_.size() * sizeof(float),
                   cudaMemcpyHostToDevice);

        timer_ = create_wall_timer(
            std::chrono::milliseconds(100),
            std::bind(&VirtualLidarTestNode::loop, this));
    }

    ~VirtualLidarTestNode()
    {
        cudaFree(d_depth_);
        cudaFree(d_lidar_);
    }

private:
    /* ================= CUDA ================= */
    float* d_depth_{nullptr};
    float* d_lidar_{nullptr};

    /* ================= HOST ================= */
    std::vector<float> h_depth_;
    std::vector<float> h_lidar_;

    /* ================= ROS ================= */
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    void loop()
    {
        /* Run virtual LiDAR */
        cuda_virtual_lidar(
            d_depth_,
            d_lidar_,
            DEPTH_W,
            DEPTH_H,
            FX,
            CX,
            LIDAR_FOV,
            LIDAR_RAYS,
            LIDAR_ROWS,
            LIDAR_MIN_R,
            LIDAR_MAX_R);

        cudaMemcpy(h_lidar_.data(),
                   d_lidar_,
                   h_lidar_.size() * sizeof(float),
                   cudaMemcpyDeviceToHost);

        /* Publish LaserScan */
        sensor_msgs::msg::LaserScan scan;
        scan.header.stamp = now();
        scan.header.frame_id = "virtual_lidar";

        scan.angle_min = -0.5f * LIDAR_FOV;
        scan.angle_max =  0.5f * LIDAR_FOV;
        scan.angle_increment = LIDAR_FOV / LIDAR_RAYS;
        scan.range_min = LIDAR_MIN_R;
        scan.range_max = LIDAR_MAX_R;
        scan.ranges = h_lidar_;

        scan_pub_->publish(scan);

        RCLCPP_INFO_THROTTLE(
            get_logger(),
            *get_clock(),
            2000,
            "Virtual LiDAR running (sample range=%.2f m)",
            h_lidar_[LIDAR_RAYS / 2]);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);

    /* Ensure CUDA context exists */
    cudaSetDevice(0);
    cudaFree(0);

    rclcpp::spin(std::make_shared<VirtualLidarTestNode>());
    rclcpp::shutdown();
    return 0;
}

