#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <opencv2/opencv.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <iostream>
#include <fstream>

class DebayerDebugNode : public rclcpp::Node {
public:
    DebayerDebugNode() : Node("debayer_debug")
    {
        open_camera();

        pub_rg_  = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_rg", 10);
        pub_bg_  = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_bg", 10);
        pub_gr_  = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_gr", 10);
        pub_gb_  = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_gb", 10);
        pub_gray_ = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_gray", 10);
        pub_nn_   = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_nn", 10);
        pub_raw_ = create_publisher<sensor_msgs::msg::Image>("/debug/bayer_raw16", 10);

        timer_ = create_wall_timer(
            std::chrono::seconds(2),
            std::bind(&DebayerDebugNode::capture_and_publish, this));

        RCLCPP_INFO(get_logger(),
            "DebayerDebugNode ready. Check /debug/bayer_* in RViz.");
    }

    ~DebayerDebugNode()
    {
        munmap(cam_buf_, cam_buf_len_);
        close(cam_fd_);
    }

private:
    int cam_fd_{-1};
    void* cam_buf_{nullptr};
    size_t cam_buf_len_{0};
    int cam_w_{0}, cam_h_{0};
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_rg_, pub_bg_, pub_gr_, pub_gb_, pub_gray_, pub_nn_, pub_raw_;

    void open_camera()
    {
        cam_fd_ = open("/dev/video0", O_RDWR);
        if (cam_fd_ < 0) throw std::runtime_error("open failed");

        v4l2_format fmt{};
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width  = 1280;
        fmt.fmt.pix.height = 720;
        fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
        fmt.fmt.pix.field = V4L2_FIELD_NONE;
        ioctl(cam_fd_, VIDIOC_S_FMT, &fmt);
        cam_w_ = fmt.fmt.pix.width;
        cam_h_ = fmt.fmt.pix.height;

        RCLCPP_INFO(get_logger(), "Camera: %dx%d  sizeimage=%u",
            cam_w_, cam_h_, fmt.fmt.pix.sizeimage);

        v4l2_requestbuffers req{};
        req.count=1; req.type=V4L2_BUF_TYPE_VIDEO_CAPTURE; req.memory=V4L2_MEMORY_MMAP;
        ioctl(cam_fd_, VIDIOC_REQBUFS, &req);
        v4l2_buffer buf{};
        buf.type=req.type; buf.memory=req.memory; buf.index=0;
        ioctl(cam_fd_, VIDIOC_QUERYBUF, &buf);
        cam_buf_len_ = buf.length;
        cam_buf_ = mmap(nullptr, buf.length, PROT_READ|PROT_WRITE, MAP_SHARED, cam_fd_, buf.m.offset);
        ioctl(cam_fd_, VIDIOC_QBUF, &buf);
        int type = req.type;
        ioctl(cam_fd_, VIDIOC_STREAMON, &type);
    }

    sensor_msgs::msg::Image make_msg(const cv::Mat& img, const std::string& encoding,
                                      const std::string& frame_id)
    {
        sensor_msgs::msg::Image msg;
        msg.header.stamp = now();
        msg.header.frame_id = frame_id;
        msg.height = img.rows;
        msg.width  = img.cols;
        msg.encoding = encoding;
        msg.step = img.cols * img.elemSize();
        msg.data.assign(img.data, img.data + msg.step * msg.height);
        return msg;
    }

    void capture_and_publish()
    {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        ioctl(cam_fd_, VIDIOC_DQBUF, &buf);

        cv::Mat bayer16(cam_h_, cam_w_, CV_16UC1, cam_buf_);
        cv::Mat bayer8;
        bayer16.convertTo(bayer8, CV_8UC1, 1.0 / 64.0);

        // Save a tiny crop to file for CLI inspection
        std::ofstream f("/tmp/bayer_crop.txt");
        f << "Top-left 8x8 raw 16-bit values (hex):\n";
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                f << std::hex << bayer16.at<uint16_t>(y, x) << " ";
            }
            f << "\n";
        }
        f << std::dec;
        f << "\nTop-left 8x8 after /64 (8-bit):\n";
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                f << (int)bayer8.at<uint8_t>(y, x) << " ";
            }
            f << "\n";
        }
        f.close();

        cv::Mat rgb_rg, rgb_bg, rgb_gr, rgb_gb;
        cv::cvtColor(bayer8, rgb_rg, cv::COLOR_BayerRG2RGB);
        cv::cvtColor(bayer8, rgb_bg, cv::COLOR_BayerBG2RGB);
        cv::cvtColor(bayer8, rgb_gr, cv::COLOR_BayerGR2RGB);
        cv::cvtColor(bayer8, rgb_gb, cv::COLOR_BayerGB2RGB);

        pub_rg_->publish(make_msg(rgb_rg,  "rgb8", "camera"));
        pub_bg_->publish(make_msg(rgb_bg,  "rgb8", "camera"));
        pub_gr_->publish(make_msg(rgb_gr,  "rgb8", "camera"));
        pub_gb_->publish(make_msg(rgb_gb,  "rgb8", "camera"));
        pub_gray_->publish(make_msg(bayer8, "mono8", "camera"));

        // Nearest-neighbor demosaic (no interpolation) – shows raw Bayer colors
        cv::Mat nn_rgb(cam_h_, cam_w_, CV_8UC3, cv::Scalar(0,0,0));
        for (int y = 0; y < cam_h_; ++y) {
            for (int x = 0; x < cam_w_; ++x) {
                uint8_t v = bayer8.at<uint8_t>(y, x);
                if ((y & 1) == 0 && (x & 1) == 0) {
                    nn_rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(v, 0, 0); // R
                } else if ((y & 1) == 0 && (x & 1) == 1) {
                    nn_rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(0, v, 0); // G
                } else if ((y & 1) == 1 && (x & 1) == 0) {
                    nn_rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(0, v, 0); // G
                } else {
                    nn_rgb.at<cv::Vec3b>(y, x) = cv::Vec3b(0, 0, v); // B
                }
            }
        }
        pub_nn_->publish(make_msg(nn_rgb, "rgb8", "camera"));

        // Also publish raw 16-bit as mono16 so we can inspect
        cv::Mat raw16;
        bayer16.copyTo(raw16);
        pub_raw_->publish(make_msg(raw16, "mono16", "camera"));

        ioctl(cam_fd_, VIDIOC_QBUF, &buf);

        RCLCPP_INFO(get_logger(),
            "Published 6 debug frames. Raw crop saved to /tmp/bayer_crop.txt");
    }
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DebayerDebugNode>());
    rclcpp::shutdown();
    return 0;
}
