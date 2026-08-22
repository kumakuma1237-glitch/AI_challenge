cmake_minimum_required(VERSION 3.8)
project(simple_trajectory_generator)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake_auto REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(autoware_auto_mapping_msgs REQUIRED)

find_package(lanelet2_core REQUIRED)
find_package(lanelet2_extension REQUIRED)

find_package(lanelet2_routing REQUIRED)
find_package(lanelet2_traffic_rules REQUIRED)

ament_auto_find_build_dependencies()

ament_auto_add_executable(simple_trajectory_generator_node
  src/simple_trajectory_generator.cpp
)

ament_auto_package(INSTALL_TO_SHARE
  data
)
