#include <steering_controllers_library/steering_odometry.hpp>
#include <iostream>
#include <iomanip>
int main() {
  steering_odometry::SteeringOdometry odom(1);
  odom.set_wheel_params(0.547, 2.9365, 2.020);
  odom.set_odometry_type(steering_odometry::ACKERMANN_CONFIG);
  odom.update_from_velocity(0.0, 0.0, 0.0, 0.0, 0.01);
  std::cout << std::setprecision(12);
  for (double w : {0.0, 0.1, -0.1}) {
    auto [drive,steer] = odom.get_commands(0.65, w, true, false);
    std::cout << "v=0.65 w=" << w << " drive_r=" << drive[0] << " drive_l=" << drive[1]
      << " joint_r=" << steer[0] << " joint_l=" << steer[1] << "\n";
  }
  auto [drive,steer] = odom.get_commands(0.65, 0.1, false, false);
  std::cout << "closed_loop_initial_zero_steer joint_r=" << steer[0] << " joint_l=" << steer[1] << "\n";
  odom.reset_odometry();
  odom.update_open_loop(0.65, 0.1, 1.0);
  std::cout << "integrated_nonsteering_axle x=" << odom.get_x() << " y=" << odom.get_y()
    << " yaw=" << odom.get_heading() << "\n";
}
