cmake_minimum_required(VERSION 3.8)
project(autohar_data_capture)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosbag2_cpp REQUIRED)
find_package(rosbag2_transport REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)

add_executable(timestamped_recorder src/timestamped_recorder.cpp)
target_compile_features(timestamped_recorder PRIVATE cxx_std_17)
ament_target_dependencies(timestamped_recorder rclcpp rosbag2_cpp rosbag2_transport yaml_cpp_vendor)
target_link_libraries(timestamped_recorder yaml-cpp)
install(TARGETS timestamped_recorder DESTINATION lib/${PROJECT_NAME})

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN "*.pyc" EXCLUDE
)
install(
  FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/../../docs/packages/autohar_data_capture.md"
  DESTINATION share/${PROJECT_NAME}
  RENAME README.md
)
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_timestamped_recorder test/test_timestamped_recorder.py
    APPEND_ENV PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/../../scripts/sync_capture)
  ament_add_pytest_test(
    test_launch_contracts
    test/test_launch_contracts.py
  )
endif()

ament_package()
