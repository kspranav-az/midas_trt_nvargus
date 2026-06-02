cmake_minimum_required(VERSION 3.8)
project(midas_trt_nvargus)

enable_language(CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 87)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED
  gstreamer-1.0
  gstreamer-app-1.0
  gstreamer-allocators-1.0
)

include_directories(
  include
  ${GST_INCLUDE_DIRS}
  /usr/local/cuda/include
  /usr/src/jetson_multimedia_api/include
)

link_directories(
  /usr/local/cuda/lib64
  /usr/lib/aarch64-linux-gnu/tegra
)

add_executable(midas_nvargus_node
  src/midas_nvargus_node.cpp
  src/cuda_preprocess_nv12.cu
)



set_target_properties(midas_nvargus_node PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(midas_nvargus_node
  ${GST_LIBRARIES}
  nvinfer
  cudart
  nvbufsurface
)

ament_target_dependencies(midas_nvargus_node
  rclcpp
  sensor_msgs
)


add_executable(midas_v4l2_node
  src/midas_v4l2_node.cpp
  src/cuda_preprocess.cu
)

set_target_properties(midas_v4l2_node PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

find_package(OpenCV REQUIRED)

target_link_libraries(midas_v4l2_node
  ${OpenCV_LIBS}
  nvinfer
  cudart
)

ament_target_dependencies(midas_v4l2_node
  rclcpp
  sensor_msgs
)


add_executable(midas_pointcloud_node
  src/midas_pointcloud_node.cpp
)

ament_target_dependencies(midas_pointcloud_node
  rclcpp
  sensor_msgs
)

add_executable(virtual_lidar_test_node
  src/virtual_lidar_test_node.cpp
  src/cuda_virtual_lidar.cu
)

set_target_properties(virtual_lidar_test_node PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(virtual_lidar_test_node PUBLIC
  include
)

target_link_libraries(virtual_lidar_test_node
  cudart
)

ament_target_dependencies(virtual_lidar_test_node
  rclcpp
  sensor_msgs
)

add_executable(virtual_lidar_from_depth_node
  src/virtual_lidar_from_depth_node.cpp
  src/cuda_virtual_lidar.cu
)

set_target_properties(virtual_lidar_from_depth_node PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
)

target_include_directories(virtual_lidar_from_depth_node PUBLIC
  include
)

target_link_libraries(virtual_lidar_from_depth_node
  cudart
)

ament_target_dependencies(virtual_lidar_from_depth_node
  rclcpp
  sensor_msgs
)


add_executable(viz_bridge_node
  src/viz_bridge_node.cpp
)

ament_target_dependencies(viz_bridge_node
  rclcpp
  sensor_msgs
)

add_executable(debayer_debug_node
  src/debayer_debug_node.cpp
)

target_link_libraries(debayer_debug_node
  ${OpenCV_LIBS}
)

ament_target_dependencies(debayer_debug_node
  rclcpp
  sensor_msgs
)

install(TARGETS
  midas_nvargus_node
  midas_v4l2_node
  midas_pointcloud_node
 virtual_lidar_test_node
virtual_lidar_from_depth_node
viz_bridge_node
  debayer_debug_node
DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY models
  DESTINATION share/${PROJECT_NAME}
)


ament_package()

