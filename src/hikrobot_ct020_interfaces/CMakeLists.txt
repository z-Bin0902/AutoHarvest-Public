cmake_minimum_required(VERSION 3.8)
project(hikrobot_ct020_interfaces)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/TriggerEvent.msg"
  "msg/FrameTriggerAssociation.msg"
  DEPENDENCIES builtin_interfaces std_msgs
)

install(FILES LICENSE DESTINATION share/${PROJECT_NAME})

ament_export_dependencies(rosidl_default_runtime)
ament_package()
