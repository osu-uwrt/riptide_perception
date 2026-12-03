cmake_minimum_required(VERSION 3.8)
project(foundationpose_selector)

# Nested namespaces and std::optional need C++17.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)

# Pure C++ state machine, no ROS. Static, but PIC so it can link into the shared node library.
add_library(selector_core STATIC src/selector_core.cpp)
target_include_directories(selector_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(selector_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The node needs Isaac ROS (NITROS), which only the Orin has. Elsewhere (the VM)
# only the core builds, so it can still be developed and unit-tested there.
find_package(isaac_ros_managed_nitros QUIET)
if(isaac_ros_managed_nitros_FOUND)
  set(node_deps
    rclcpp
    rclcpp_components
    sensor_msgs
    std_msgs
    std_srvs
    message_filters
    isaac_ros_managed_nitros
    isaac_ros_nitros
    isaac_ros_nitros_image_type
    isaac_ros_tensor_list_interfaces)
  foreach(dep ${node_deps})
    find_package(${dep} REQUIRED)
  endforeach()

  add_library(selector_node SHARED src/selector_node.cpp)
  ament_target_dependencies(selector_node ${node_deps})
  target_link_libraries(selector_node selector_core)
  rclcpp_components_register_nodes(selector_node "riptide::foundationpose::Selector")
  # Same as NVIDIA's selector: find the NITROS/GXF libraries at runtime.
  set_target_properties(selector_node PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    BUILD_RPATH_USE_ORIGIN TRUE
    INSTALL_RPATH_USE_LINK_PATH TRUE)

  install(TARGETS selector_node
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
else()
  message(WARNING "isaac_ros_managed_nitros not found: building selector_core only, no node")
endif()

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
