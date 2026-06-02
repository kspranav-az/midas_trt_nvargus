#include <iostream>
#include <opencv2/opencv.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>

static cv::Mat manual_rggb(const cv::Mat& bayer)
{
    int h = bayer.rows, w = bayer.cols;
    cv::Mat rgb(h, w, CV_8UC3, cv::Scalar(0,0,0));
    for (int y = 2; y < h - 2; ++y) {
        for (int x = 2; x < w - 2; ++x) {
            uint8_t v = bayer.at<uint8_t>(y, x);
            cv::Vec3b& out = rgb.at<cv::Vec3b>(y, x);
            if ((y & 1) == 0 && (x & 1) == 0) {            // R
                out[2] = v;
                out[1] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)
                        + bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 4;
                out[0] = (bayer.at<uint8_t>(y-1,x-1) + bayer.at<uint8_t>(y-1,x+1)
                        + bayer.at<uint8_t>(y+1,x-1) + bayer.at<uint8_t>(y+1,x+1)) / 4;
            } else if ((y & 1) == 0 && (x & 1) == 1) {    // G (R row)
                out[2] = (bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 2;
                out[1] = v;
                out[0] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)) / 2;
            } else if ((y & 1) == 1 && (x & 1) == 0) {    // G (B row)
                out[2] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)) / 2;
                out[1] = v;
                out[0] = (bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 2;
            } else {                                        // B
                out[2] = (bayer.at<uint8_t>(y-1,x-1) + bayer.at<uint8_t>(y-1,x+1)
                        + bayer.at<uint8_t>(y+1,x-1) + bayer.at<uint8_t>(y+1,x+1)) / 4;
                out[1] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)
                        + bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 4;
                out[0] = v;
            }
        }
    }
    return rgb;
}

static cv::Mat manual_bggr(const cv::Mat& bayer)
{
    int h = bayer.rows, w = bayer.cols;
    cv::Mat rgb(h, w, CV_8UC3, cv::Scalar(0,0,0));
    for (int y = 2; y < h - 2; ++y) {
        for (int x = 2; x < w - 2; ++x) {
            uint8_t v = bayer.at<uint8_t>(y, x);
            cv::Vec3b& out = rgb.at<cv::Vec3b>(y, x);
            if ((y & 1) == 0 && (x & 1) == 0) {            // B
                out[0] = v;
                out[1] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)
                        + bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 4;
                out[2] = (bayer.at<uint8_t>(y-1,x-1) + bayer.at<uint8_t>(y-1,x+1)
                        + bayer.at<uint8_t>(y+1,x-1) + bayer.at<uint8_t>(y+1,x+1)) / 4;
            } else if ((y & 1) == 0 && (x & 1) == 1) {    // G (B row)
                out[0] = (bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 2;
                out[1] = v;
                out[2] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)) / 2;
            } else if ((y & 1) == 1 && (x & 1) == 0) {    // G (R row)
                out[0] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)) / 2;
                out[1] = v;
                out[2] = (bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 2;
            } else {                                        // R
                out[0] = (bayer.at<uint8_t>(y-1,x-1) + bayer.at<uint8_t>(y-1,x+1)
                        + bayer.at<uint8_t>(y+1,x-1) + bayer.at<uint8_t>(y+1,x+1)) / 4;
                out[1] = (bayer.at<uint8_t>(y-1,x) + bayer.at<uint8_t>(y+1,x)
                        + bayer.at<uint8_t>(y,x-1) + bayer.at<uint8_t>(y,x+1)) / 4;
                out[2] = v;
            }
        }
    }
    return rgb;
}

int main()
{
    int fd = open("/dev/video0", O_RDWR);
    if (fd < 0) { std::cerr << "open failed\n"; return 1; }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width  = 1280;
    fmt.fmt.pix.height = 720;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    ioctl(fd, VIDIOC_S_FMT, &fmt);
    int w = fmt.fmt.pix.width;
    int h = fmt.fmt.pix.height;

    v4l2_requestbuffers req{};
    req.count=1; req.type=V4L2_BUF_TYPE_VIDEO_CAPTURE; req.memory=V4L2_MEMORY_MMAP;
    ioctl(fd, VIDIOC_REQBUFS, &req);
    v4l2_buffer buf{};
    buf.type=req.type; buf.memory=req.memory; buf.index=0;
    ioctl(fd, VIDIOC_QUERYBUF, &buf);
    void* mem = mmap(nullptr, buf.length, PROT_READ|PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
    ioctl(fd, VIDIOC_QBUF, &buf);
    int type = req.type;
    ioctl(fd, VIDIOC_STREAMON, &type);
    ioctl(fd, VIDIOC_DQBUF, &buf);

    cv::Mat bayer16(h, w, CV_16UC1, mem);
    cv::Mat bayer8;
    bayer16.convertTo(bayer8, CV_8UC1, 1.0 / 64.0);

    cv::Mat opencv_rg, opencv_bg;
    cv::cvtColor(bayer8, opencv_rg, cv::COLOR_BayerRG2RGB);
    cv::cvtColor(bayer8, opencv_bg, cv::COLOR_BayerBG2RGB);

    cv::Mat manual_rg = manual_rggb(bayer8);
    cv::Mat manual_bg = manual_bggr(bayer8);

    // Compare center pixel (avoid border effects)
    int cy = h / 2, cx = w / 2;
    auto p = [&](const cv::Mat& img, const char* name) {
        cv::Vec3b v = img.at<cv::Vec3b>(cy, cx);
        std::cout << name << " center(" << cy << "," << cx << "): R=" << (int)v[2]
                  << " G=" << (int)v[1] << " B=" << (int)v[0] << "\n";
    };

    std::cout << "Center pixel comparisons:\n";
    p(opencv_rg, "OpenCV RG2RGB ");
    p(opencv_bg, "OpenCV BG2RGB ");
    p(manual_rg, "Manual RGGB   ");
    p(manual_bg, "Manual BGGR   ");

    cv::imwrite("/tmp/opencv_rg.png", opencv_rg);
    cv::imwrite("/tmp/opencv_bg.png", opencv_bg);
    cv::imwrite("/tmp/manual_rg.png", manual_rg);
    cv::imwrite("/tmp/manual_bg.png", manual_bg);
    std::cout << "\nSaved PNGs to /tmp/opencv_rg.png, /tmp/opencv_bg.png, /tmp/manual_rg.png, /tmp/manual_bg.png\n";

    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(mem, buf.length);
    close(fd);
    return 0;
}
