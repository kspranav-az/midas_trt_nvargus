#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

#include <cuda_runtime.h>
#include <vector>
#include <cmath>

#include "cuda_virtual_lidar.h"

/* ================= CONFIG ================= */
#define DEPTH_W 256
#define DEPTH_H 256

#define LIDAR_RAYS   180
#define LIDAR_FOV    (90.0f * M_PI / 180.0f)
#define LIDAR_ROWS   8
#define LIDAR_MIN_R  0.3f
#define LIDAR_MAX_R  6.0f

#define FX 96.0f
#define CX (DEPTH_W / 2.0f)

class VirtualLidarFromDepthNode : public rclcpp::Node
{
public:
    VirtualLidarFromDepthNode()
    : Node("virtual_lidar_from_depth_node")
    {
        RCLCPP_INFO(get_logger(),
            "Virtual LiDAR from depth node (CUDA)");

        scan_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(
            "/virtual_scan",
            rclcpp::SensorDataQoS());

        depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/left/depth_raw",
            rclcpp::SensorDataQoS(),
            std::bind(&VirtualLidarFromDepthNode::depth_cb, this, std::placeholders::_1));

        h_lidar_.resize(LIDAR_RAYS);

        cudaMalloc(&d_lidar_, LIDAR_RAYS * sizeof(float));

        cudaSetDevice(0);
        cudaFree(0);
    }

    ~VirtualLidarFromDepthNode()
    {
        cudaFree(d_lidar_);
    }

private:
    /* ================= CUDA ================= */
    float* d_lidar_{nullptr};

    /* ================= HOST ================= */
    std::vector<float> h_lidar_;

    /* ================= ROS ================= */
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;

    void depth_cb(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (msg->encoding != "32FC1") {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 2000,
                "Depth encoding is not 32FC1");
            return;
        }

        const float* depth_ptr =
            reinterpret_cast<const float*>(msg->data.data());

        float* d_depth = nullptr;
        cudaMalloc(&d_depth, msg->data.size());
        cudaMemcpy(d_depth, depth_ptr,
                   msg->data.size(),
                   cudaMemcpyHostToDevice);

        cuda_virtual_lidar(
            d_depth,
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
                   LIDAR_RAYS * sizeof(float),
                   cudaMemcpyDeviceToHost);

        cudaFree(d_depth);

        sensor_msgs::msg::LaserScan scan;
        scan.header = msg->header;
        scan.header.frame_id = "virtual_lidar";

        scan.angle_min = -0.5f * LIDAR_FOV;
        scan.angle_max =  0.5f * LIDAR_FOV;
        scan.angle_increment = LIDAR_FOV / LIDAR_RAYS;
        scan.range_min = LIDAR_MIN_R;
        scan.range_max = LIDAR_MAX_R;
        scan.ranges = h_lidar_;

        scan_pub_->publish(scan);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VirtualLidarFromDepthNode>());
    rclcpp::shutdown();
    return 0;
}

