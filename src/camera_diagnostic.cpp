#include <iostream>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cmath>

int main()
{
    int fd = open("/dev/video0", O_RDWR);
    if (fd < 0) {
        std::cerr << "Failed to open /dev/video0\n";
        return 1;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width  = 1280;
    fmt.fmt.pix.height = 720;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;

    if (ioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        std::cerr << "VIDIOC_S_FMT failed\n";
        close(fd);
        return 1;
    }

    int w = fmt.fmt.pix.width;
    int h = fmt.fmt.pix.height;
    std::cout << "Negotiated: " << w << "x" << h
              << " sizeimage=" << fmt.fmt.pix.sizeimage << "\n";

    v4l2_requestbuffers req{};
    req.count  = 1;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    ioctl(fd, VIDIOC_REQBUFS, &req);

    v4l2_buffer buf{};
    buf.type   = req.type;
    buf.memory = req.memory;
    buf.index  = 0;
    ioctl(fd, VIDIOC_QUERYBUF, &buf);

    void* mem = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE,
                     MAP_SHARED, fd, buf.m.offset);

    ioctl(fd, VIDIOC_QBUF, &buf);
    int type = req.type;
    ioctl(fd, VIDIOC_STREAMON, &type);
    ioctl(fd, VIDIOC_DQBUF, &buf);

    const uint16_t* data = static_cast<const uint16_t*>(mem);
    int pixels = w * h;

    uint32_t min_val = 65535, max_val = 0;
    uint64_t sum = 0;
    int upper_bits_clear = 0;  // bits 15:10 == 0
    int lower_bits_clear = 0;  // bits 5:0 == 0

    for (int i = 0; i < pixels; ++i) {
        uint16_t v = data[i];
        if (v < min_val) min_val = v;
        if (v > max_val) max_val = v;
        sum += v;
        if ((v & 0xFC00) == 0) upper_bits_clear++;
        if ((v & 0x003F) == 0) lower_bits_clear++;
    }

    double mean = static_cast<double>(sum) / pixels;

    std::cout << "\n=== Pixel Statistics ===\n";
    std::cout << "min:  " << min_val << "\n";
    std::cout << "max:  " << max_val << "\n";
    std::cout << "mean: " << mean << "\n";
    std::cout << "pixels with upper 6 bits clear (bits 15:10 == 0): "
              << upper_bits_clear << " (" << (100.0 * upper_bits_clear / pixels) << "%)\n";
    std::cout << "pixels with lower 6 bits clear (bits 5:0 == 0): "
              << lower_bits_clear << " (" << (100.0 * lower_bits_clear / pixels) << "%)\n";

    if (max_val <= 1023) {
        std::cout << "\n>>> DATA IS IN LOWER 10 BITS (0-1023)\n";
        std::cout << ">>> Use scale factor: 255.0/1023.0  (or divide by 4)\n";
    } else if (max_val >= 64512) {
        std::cout << "\n>>> DATA IS IN UPPER 10 BITS (<< 6)\n";
        std::cout << ">>> Use scale factor: 1.0/256.0  (keep upper 8 bits)\n";
    } else if (upper_bits_clear > pixels * 0.9) {
        std::cout << "\n>>> DATA IS IN LOWER 10 BITS (upper bits mostly zero)\n";
        std::cout << ">>> Use scale factor: 255.0/1023.0\n";
    } else if (lower_bits_clear > pixels * 0.9) {
        std::cout << "\n>>> DATA IS IN UPPER 10 BITS (lower bits mostly zero)\n";
        std::cout << ">>> Use scale factor: 1.0/256.0\n";
    } else {
        std::cout << "\n>>> AMBIGUOUS PACKING — inspect further\n";
    }

    ioctl(fd, VIDIOC_QBUF, &buf);
    ioctl(fd, VIDIOC_STREAMOFF, &type);
    munmap(mem, buf.length);
    close(fd);
    return 0;
}
