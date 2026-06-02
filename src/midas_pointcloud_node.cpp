#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

using std::placeholders::_1;

class MidasPointCloudNode : public rclcpp::Node
{
public:
    MidasPointCloudNode()
    : Node("midas_pointcloud_node")
    {
        RCLCPP_INFO(get_logger(), "Depth → PointCloud2 node started");

        // Camera intrinsics (adjust later if needed)
        fx_ = 600.0;
        fy_ = 600.0;
        cx_ = 128.0;
        cy_ = 128.0;
        depth_scale_ = 1.0;  // MiDaS relative depth

        sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/midas/depth",
            rclcpp::SensorDataQoS(),
            std::bind(&MidasPointCloudNode::depth_callback, this, _1)
        );

        pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
            "/midas/points",
            rclcpp::QoS(rclcpp::KeepLast(1))
                .reliable()
                .durability_volatile()
        );
    }

private:
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;

    double fx_, fy_, cx_, cy_;
    double depth_scale_;

    void depth_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (msg->encoding != "32FC1") {
            RCLCPP_WARN(get_logger(), "Depth image not 32FC1");
            return;
        }

        const int width  = msg->width;
        const int height = msg->height;
        const float* depth = reinterpret_cast<const float*>(msg->data.data());

        sensor_msgs::msg::PointCloud2 cloud;
        cloud.header = msg->header;
        cloud.header.frame_id = "camera";
        cloud.width  = width * height;
        cloud.height = 1;
        cloud.is_dense = false;

        sensor_msgs::PointCloud2Modifier modifier(cloud);
        modifier.setPointCloud2FieldsByString(1, "xyz");
        modifier.resize(width * height);

        sensor_msgs::PointCloud2Iterator<float> it_x(cloud, "x");
        sensor_msgs::PointCloud2Iterator<float> it_y(cloud, "y");
        sensor_msgs::PointCloud2Iterator<float> it_z(cloud, "z");

        for (int v = 0; v < height; ++v) {
            for (int u = 0; u < width; ++u, ++it_x, ++it_y, ++it_z) {
                float z = depth[v * width + u] * depth_scale_;

                if (!std::isfinite(z) || z <= 0.0f) {
                    *it_x = *it_y = *it_z = std::numeric_limits<float>::quiet_NaN();
                    continue;
                }

                *it_x = (u - cx_) * z / fx_;
                *it_y = (v - cy_) * z / fy_;
                *it_z = z;
            }
        }

        pub_->publish(cloud);
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MidasPointCloudNode>());
    rclcpp::shutdown();
    return 0;
}

