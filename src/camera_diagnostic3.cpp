#include <iostream>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>

static bool set_ext_ctrl(int fd, uint32_t id, int64_t val)
{
    v4l2_ext_control c{};
    c.id    = id;
    c.value = val;
    v4l2_ext_controls ec{};
    ec.ctrl_class = V4L2_CTRL_CLASS_CAMERA;
    ec.count      = 1;
    ec.controls   = &c;
    return ioctl(fd, VIDIOC_S_EXT_CTRLS, &ec) == 0;
}

int main()
{
    int fd = open("/dev/video0", O_RDWR);
    if (fd < 0) { std::cerr << "open failed\n"; return 1; }

    std::cout << "Setting override_enable=1 ...\n";
    if (!set_ext_ctrl(fd, 0x009a2065, 1))
        std::cerr << "  override_enable failed\n";

    std::cout << "Setting exposure=8000 gain=50 ...\n";
    if (!set_ext_ctrl(fd, 0x009a200a, 8000))
        std::cerr << "  exposure failed\n";
    if (!set_ext_ctrl(fd, 0x009a2009, 50))
        std::cerr << "  gain failed\n";

    /* query back */
    v4l2_ext_control qc[3]{};
    qc[0].id = 0x009a2065;
    qc[1].id = 0x009a200a;
    qc[2].id = 0x009a2009;
    v4l2_ext_controls qec{};
    qec.ctrl_class = V4L2_CTRL_CLASS_CAMERA;
    qec.count = 3;
    qec.controls = qc;
    if (ioctl(fd, VIDIOC_G_EXT_CTRLS, &qec) == 0)
        std::cout << "Query: override=" << qc[0].value
                  << " exposure=" << qc[1].value
                  << " gain=" << qc[2].value << "\n";

    /* format */
    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width  = 1280;
    fmt.fmt.pix.height = 720;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    ioctl(fd, VIDIOC_S_FMT, &fmt);
    int w = fmt.fmt.pix.width;
    int h = fmt.fmt.pix.height;

    /* capture */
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
