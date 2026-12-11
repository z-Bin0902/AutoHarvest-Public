cmake_minimum_required(VERSION 3.8)
project(pkg_can_transceiver_cpp)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/CanFrame.msg"
  DEPENDENCIES std_msgs
)

add_executable(can_transceiver_node src/can_transceiver_node.cpp)
target_compile_features(can_transceiver_node PUBLIC cxx_std_17)
ament_target_dependencies(can_transceiver_node rclcpp std_msgs)
target_include_directories(can_transceiver_node PRIVATE include)

rosidl_get_typesupport_target(cpp_typesupport_target
  ${PROJECT_NAME} "rosidl_typesupport_cpp")
target_link_libraries(can_transceiver_node "${cpp_typesupport_target}")

install(TARGETS can_transceiver_node
  DESTINATION lib/${PROJECT_NAME}
)
# Match the include root exported by the rosidl interface targets in Humble.
install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
ament_export_include_directories(include/${PROJECT_NAME})

install(DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/start_board_can0.sh
  DESTINATION lib/${PROJECT_NAME}
  RENAME start_board_can0
)
install(PROGRAMS scripts/configure_board_can0.sh
  DESTINATION lib/${PROJECT_NAME}
  RENAME configure_board_can0
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_socketcan_support test/test_socketcan_support.cpp)
  target_compile_features(test_socketcan_support PUBLIC cxx_std_17)
  target_include_directories(test_socketcan_support PRIVATE include)
  ament_add_gtest(test_heartbeat test/test_heartbeat.cpp)
  target_compile_features(test_heartbeat PUBLIC cxx_std_17)
  target_include_directories(test_heartbeat PRIVATE src)
  ament_add_gtest(test_receive_timestamp test/test_receive_timestamp.cpp)
  target_compile_features(test_receive_timestamp PUBLIC cxx_std_17)
  target_include_directories(test_receive_timestamp PRIVATE src)
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()
