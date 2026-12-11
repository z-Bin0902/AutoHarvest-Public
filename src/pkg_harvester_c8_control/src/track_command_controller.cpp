#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "pkg_harvester_c8_control/protocol.hpp"
#include "realtime_tools/realtime_buffer.h"
#include "sensor_msgs/msg/joint_state.hpp"

namespace autohar_c8
{
class TrackCommandController final : public controller_interface::ControllerInterface
{
  struct Reference
  {
    double left{0}, right{0}, sequence{0}, received{0};
    bool valid{false};
  };
  static double steady_now()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
public:
  controller_interface::CallbackReturn on_init() override
  {
    left_ = auto_declare<std::string>("left_joint", "left_track_joint");
    right_ = auto_declare<std::string>("right_joint", "right_track_joint");
    timeout_ = auto_declare<double>("command_timeout", .25);
    if (left_ == right_ || !std::isfinite(timeout_) || timeout_ <= 0 || timeout_ >= .5) {
      return controller_interface::CallbackReturn::ERROR;
    }
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::InterfaceConfiguration command_interface_configuration() const override
  {
    return {controller_interface::interface_configuration_type::INDIVIDUAL,
      {left_ + "/velocity", right_ + "/velocity", "c8/sequence"}};
  }
  controller_interface::InterfaceConfiguration state_interface_configuration() const override
  {
    return {controller_interface::interface_configuration_type::NONE, {}};
  }
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override
  {
    // This is a transport adapter, not a path/speed controller. Belt velocities are m/s.
    subscriber_ = get_node()->create_subscription<sensor_msgs::msg::JointState>(
      "~/commands", rclcpp::QoS(1).reliable().durability_volatile(),
      [this](sensor_msgs::msg::JointState::ConstSharedPtr message) {
        if (!active_.load()) {return;}
        if (message->header.stamp.sec < 0 || message->header.stamp.nanosec >= 1000000000) {return;}
        const int64_t stamp = int64_t(message->header.stamp.sec) * 1000000000 + message->header.stamp.nanosec;
        const int64_t now = get_node()->now().nanoseconds();
        if (!fresh_source_stamp(stamp, now, last_stamp_.load(), activation_stamp_.load(), timeout_))
        {return;}  // Replayed/stale timestamps do not refresh the watchdog.
        Reference ref;
        ref.received = steady_now();
        // Monotonic across controller unload/reload in the same host, still exactly representable.
        sequence_ = std::max(sequence_ + 1, std::floor(ref.received * 1e6));
        ref.sequence = sequence_;
        if (message->name.size() == 2 && message->velocity.size() == 2 &&
          message->position.empty() && message->effort.empty())
        {
          const bool ordered = message->name[0] == left_ && message->name[1] == right_;
          const bool swapped = message->name[1] == left_ && message->name[0] == right_;
          if (ordered || swapped) {
            ref.left = message->velocity[ordered ? 0 : 1];
            ref.right = message->velocity[ordered ? 1 : 0];
            ref.valid = std::isfinite(ref.left) && std::isfinite(ref.right);
          }
        }
        last_stamp_.store(stamp);
        reference_.writeFromNonRT(ref);
      });
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override
  {
    if (command_interfaces_.size() != 3) {return controller_interface::CallbackReturn::ERROR;}
    const auto names = command_interface_configuration().names;
    for (size_t expected = 0; expected < 3; ++expected) {
      bool found = false;
      for (size_t actual = 0; actual < 3; ++actual) {
        if (command_interfaces_[actual].get_name() == names[expected]) {
          indices_[expected] = actual;
          found = true;
        }
      }
      if (!found) {return controller_interface::CallbackReturn::ERROR;}
    }
    clear();
    reference_.writeFromNonRT(Reference{});
    activation_stamp_.store(get_node()->now().nanoseconds());
    active_.store(true);
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override
  {
    active_.store(false);
    clear();
    return controller_interface::CallbackReturn::SUCCESS;
  }
  controller_interface::return_type update(const rclcpp::Time &, const rclcpp::Duration &) override
  {
    const auto ref = *reference_.readFromRT();
    if (!ref.valid || steady_now() - ref.received > timeout_) {
      clear();
    } else {
      command_interfaces_[indices_[0]].set_value(ref.left);
      command_interfaces_[indices_[1]].set_value(ref.right);
      command_interfaces_[indices_[2]].set_value(ref.sequence);
    }
    return controller_interface::return_type::OK;
  }
private:
  void clear()
  {
    for (auto & interface : command_interfaces_) {interface.set_value(0.0);}
  }
  std::string left_, right_;
  double timeout_{.25}, sequence_{0};
  size_t indices_[3]{0, 1, 2};
  std::atomic<bool> active_{false};
  std::atomic<int64_t> activation_stamp_{0}, last_stamp_{0};
  realtime_tools::RealtimeBuffer<Reference> reference_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr subscriber_;
};
}  // namespace autohar_c8

PLUGINLIB_EXPORT_CLASS(autohar_c8::TrackCommandController, controller_interface::ControllerInterface)
