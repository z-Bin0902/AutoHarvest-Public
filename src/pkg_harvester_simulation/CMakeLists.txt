cmake_minimum_required(VERSION 3.8)
project(pkg_harvester_simulation)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
ament_python_install_package(${PROJECT_NAME})

install(
  DIRECTORY launch worlds config urdf rviz behavior_trees models
  DESTINATION share/${PROJECT_NAME}
)


install(PROGRAMS
    scripts/gnss_ins_sim.py
    scripts/gt_localization.py
    scripts/nav_diag.py
    scripts/rear_wheel_states.py
    scripts/sensor_check.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
