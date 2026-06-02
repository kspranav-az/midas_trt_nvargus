#include <iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/xphoto.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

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
    cv::Mat bgr;
    cv::cvtColor(bayer8, bgr, cv::COLOR_BayerRG2BGR);

    cv::imwrite("/tmp/wb_none.png", bgr);
    std::cout << "Saved wb_none.png\n";

    auto wb_simple = cv::xphoto::createSimpleWB();
    cv::Mat bgr_simple;
    wb_simple->balanceWhite(bgr, bgr_simple);
    cv::imwrite("/tmp/wb_simple.png", bgr_simple);
    std::cout << "Saved wb_simple.png\n";

    auto wb_gray = cv::xphoto::createGrayworldWB();
    cv::Mat bgr_gray;
    wb_gray->balanceWhite(bgr, bgr_gray);
    cv::imwrite("/tmp/wb_gray.png", bgr_gray);
    std::cout << "Saved wb_gray.png\n";

    auto wb_learn = cv::xphoto::createLearningBasedWB();
    cv::Mat bgr_learn;
    wb_learn->balanceWhite(bgr, bgr_learn);
    cv::imwrite("/tmp/wb_learn.png", bgr_learn);
    std::cout << "Saved wb_learn.png\n";

    for (const auto& [name, img] : {
            std::make_pair("none", bgr),
            std::make_pair("simple", bgr_simple),
            std::make_pair("gray", bgr_gray),
            std::make_pair("learn", bgr_learn)}) {
        cv::Scalar m = cv::mean(img);
        std::cout << name << ": B=" << m[0] << " G=" << m[1] << " R=" << m[2] << "\n";
    }

    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(mem, buf.length);
    close(fd);
    return 0;
}
