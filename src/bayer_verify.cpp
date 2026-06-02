#include <iostream>
#include <opencv2/opencv.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>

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

    std::cout << "Image size: " << w << "x" << h << "\n";
    std::cout << "Top-left 4x4 raw 10-bit values (after /64):\n";
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            std::cout << (int)bayer8.at<uint8_t>(y, x) << " ";
        }
        std::cout << "\n";
    }

    // Expected RGGB pattern:
    // (0,0)=R  (0,1)=G
    // (1,0)=G  (1,1)=B
    std::cout << "\nPattern analysis (RGGB assumed):\n";
    std::cout << "  R at (0,0) = " << (int)bayer8.at<uint8_t>(0,0) << "\n";
    std::cout << "  G at (0,1) = " << (int)bayer8.at<uint8_t>(0,1) << "\n";
    std::cout << "  G at (1,0) = " << (int)bayer8.at<uint8_t>(1,0) << "\n";
    std::cout << "  B at (1,1) = " << (int)bayer8.at<uint8_t>(1,1) << "\n";

    cv::Mat rgb;
    cv::cvtColor(bayer8, rgb, cv::COLOR_BayerRG2RGB);

    std::cout << "\nOpenCV cvtColor (BayerRG2RGB) output at key pixels:\n";
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            cv::Vec3b v = rgb.at<cv::Vec3b>(y, x);
            std::cout << "(" << y << "," << x << "): R=" << (int)v[2]
                      << " G=" << (int)v[1] << " B=" << (int)v[0] << "\n";
        }
    }

    // Also try BGR output
    cv::Mat bgr;
    cv::cvtColor(bayer8, bgr, cv::COLOR_BayerRG2BGR);
    std::cout << "\nOpenCV cvtColor (BayerRG2BGR) output at (0,0):\n";
    cv::Vec3b vb = bgr.at<cv::Vec3b>(0, 0);
    std::cout << "  B=" << (int)vb[0] << " G=" << (int)vb[1] << " R=" << (int)vb[2] << "\n";

    // Save images for visual inspection
    cv::imwrite("/tmp/bayer_raw8.png", bayer8);
    cv::imwrite("/tmp/bayer_rg_rgb.png", rgb);
    cv::imwrite("/tmp/bayer_rg_bgr.png", bgr);
    std::cout << "\nSaved PNGs to /tmp/bayer_raw8.png, /tmp/bayer_rg_rgb.png, /tmp/bayer_rg_bgr.png\n";

    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(mem, buf.length);
    close(fd);
    return 0;
}
