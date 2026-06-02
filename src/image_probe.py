#!/usr/bin/env python3
"""Subscribe to image topic and print average RGB + save a frame to PNG."""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import numpy as np
from cv_bridge import CvBridge
import cv2

class ImageProbe(Node):
    def __init__(self):
        super().__init__('image_probe')
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)
        self.sub = self.create_subscription(
            Image, '/camera/left/image_raw', self.cb, qos)
        self.bridge = CvBridge()
        self.got = False
        self.get_logger().info('Waiting for /camera/left/image_raw ...')

    def cb(self, msg: Image):
        if self.got:
            return
        self.got = True

        enc = msg.encoding
        h, w = msg.height, msg.width
        self.get_logger().info(f'Received: {w}x{h}  encoding={enc}  step={msg.step}')

        # Convert to numpy
        if enc in ('rgb8', 'bgr8'):
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
        elif enc == 'mono8':
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w))
        else:
            self.get_logger().warn(f'Unknown encoding {enc}')
            return

        # Stats
        if arr.ndim == 3:
            if enc == 'bgr8':
                b, g, r = arr[:,:,0], arr[:,:,1], arr[:,:,2]
            else:
                r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
            self.get_logger().info(
                f'Channel averages: R={r.mean():.1f} G={g.mean():.1f} B={b.mean():.1f}')
            self.get_logger().info(
                f'Channel max:      R={r.max()} G={g.max()} B={b.max()}')
            # Save center crop
            cy, cx = h//2, w//2
            crop = arr[cy-100:cy+100, cx-100:cx+100]
            cv2.imwrite('/tmp/probe_center.png', crop)
            self.get_logger().info('Saved /tmp/probe_center.png')
        else:
            self.get_logger().info(
                f'Grayscale avg={arr.mean():.1f} max={arr.max()}')

        rclpy.shutdown()

def main():
    rclpy.init()
    node = ImageProbe()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
