cmake_minimum_required(VERSION 3.8)
project(autohar_shadow_sim NONE)
find_package(ament_cmake REQUIRED)
# Scripts run from the deployment root data/shadow_sim (scripts/setup_shadow_sim_root.sh); installing the
# directories keeps them discoverable through the ament index.
install(DIRECTORY code config inputs DESTINATION share/${PROJECT_NAME} PATTERN "__pycache__" EXCLUDE PATTERN "._*" EXCLUDE)
ament_package()
