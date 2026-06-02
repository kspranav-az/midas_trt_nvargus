#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>

using std::placeholders::_1;

class VizBridgeNode : public rclcpp::Node
{
public:
    VizBridgeNode() : Node("viz_bridge_node")
    {
        RCLCPP_INFO(get_logger(), "Viz Bridge started (DDS-safe)");

        /* ---------- Subscribers: Best Effort (matches sensor nodes) ---------- */
        rclcpp::QoS sub_qos =
            rclcpp::QoS(rclcpp::KeepLast(1))
                .best_effort()
                .durability_volatile();

        /* ---------- Publishers: Reliable (matches RViz defaults) ---------- */
        rclcpp::QoS pub_qos =
            rclcpp::QoS(rclcpp::KeepLast(1))
                .reliable()
                .durability_volatile();

        /* ---------- Subscribers ---------- */
        rgb_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/left/image_raw", sub_qos,
            std::bind(&VizBridgeNode::rgb_cb, this, _1));

        depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/left/depth_raw", sub_qos,
            std::bind(&VizBridgeNode::depth_cb, this, _1));

        scan_sub_ = create_subscription<sensor_msgs::msg::LaserScan>(
            "/virtual_scan", sub_qos,
            std::bind(&VizBridgeNode::scan_cb, this, _1));

        /* ---------- Publishers ---------- */
        rgb_pub_ = create_publisher<sensor_msgs::msg::Image>(
            "/viz/image", pub_qos);

        depth_pub_ = create_publisher<sensor_msgs::msg::Image>(
            "/viz/depth", pub_qos);

        scan_pub_ = create_publisher<sensor_msgs::msg::LaserScan>(
            "/viz/scan", pub_qos);

        last_rgb_   = now();
        last_depth_ = now();
        last_scan_  = now();
    }

private:
    /* ---------- ROS ---------- */
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr rgb_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr scan_sub_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr rgb_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr depth_pub_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr scan_pub_;

    rclcpp::Time last_rgb_, last_depth_, last_scan_;

    /* ---------- Throttle Rates ---------- */
    const double RGB_RATE   = 2.0;   // Hz
    const double DEPTH_RATE = 2.0;   // Hz
    const double SCAN_RATE  = 10.0;  // Hz

    void rgb_cb(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if ((now() - last_rgb_).seconds() < (1.0 / RGB_RATE))
            return;

        rgb_pub_->publish(*msg);
        last_rgb_ = now();
    }

    void depth_cb(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if ((now() - last_depth_).seconds() < (1.0 / DEPTH_RATE))
            return;

        depth_pub_->publish(*msg);
        last_depth_ = now();
    }

    void scan_cb(const sensor_msgs::msg::LaserScan::SharedPtr msg)
    {
        if ((now() - last_scan_).seconds() < (1.0 / SCAN_RATE))
            return;

        scan_pub_->publish(*msg);
        last_scan_ = now();
    }
};

/* ================= MAIN ================= */
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<VizBridgeNode>();

    rclcpp::spin(node);

    rclcpp::shutdown();
    return 0;
}

