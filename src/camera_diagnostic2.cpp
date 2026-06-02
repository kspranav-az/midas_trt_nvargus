#include <iostream>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>

int main()
{
    int fd = open("/dev/video0", O_RDWR);
    if (fd < 0) {
        std::cerr << "Failed to open /dev/video0\n";
        return 1;
    }

    /* set exposure & gain */
    v4l2_ext_control ctrls[2]{};
    ctrls[0].id    = 0x009a200a;
    ctrls[0].value = 8000;
    ctrls[1].id    = 0x009a2009;
    ctrls[1].value = 50;
    v4l2_ext_controls ec{};
    ec.ctrl_class = V4L2_CTRL_CLASS_CAMERA;
    ec.count      = 2;
    ec.controls   = ctrls;
    if (ioctl(fd, VIDIOC_S_EXT_CTRLS, &ec) < 0)
        std::cerr << "VIDIOC_S_EXT_CTRLS failed\n";
    else
        std::cout << "Set Exposure=" << ctrls[0].value
                  << " Gain=" << ctrls[1].value << "\n";

    /* query back to verify */
    v4l2_ext_control qctrls[2]{};
    qctrls[0].id = 0x009a200a;
    qctrls[1].id = 0x009a2009;
    v4l2_ext_controls qec{};
    qec.ctrl_class = V4L2_CTRL_CLASS_CAMERA;
    qec.count      = 2;
    qec.controls   = qctrls;
    if (ioctl(fd, VIDIOC_G_EXT_CTRLS, &qec) == 0)
        std::cout << "Query: Exposure=" << qctrls[0].value
                  << " Gain=" << qctrls[1].value << "\n";

    /* set format */
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width  = 1280;
    fmt.fmt.pix.height = 720;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    ioctl(fd, VIDIOC_S_FMT, &fmt);
    int w = fmt.fmt.pix.width;
    int h = fmt.fmt.pix.height;

    /* capture one frame */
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

    const uint16_t* data = static_cast<const uint16_t*>(mem);
    int pixels = w * h;
    uint32_t minv=65535, maxv=0;
    uint64_t sum=0;
    for (int i=0; i<pixels; ++i) {
        uint16_t v = data[i];
        if (v<minv) minv=v;
        if (v>maxv) maxv=v;
        sum += v;
    }
    std::cout << "\nFrame stats (" << w << "x" << h << "):\n";
    std::cout << "  min=" << minv << " max=" << maxv
              << " mean=" << (sum/pixels) << "\n";
    std::cout << "  After /256: min=" << (minv/256)
              << " max=" << (maxv/256) << " mean=" << (sum/pixels/256) << "\n";

    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(mem, buf.length);
    close(fd);
    return 0;
}
