#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/socket.h>
#include <unistd.h>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "hardware_interface/system_interface.hpp"
#include "pkg_can_transceiver_cpp/msg/can_frame.hpp"
#include "pkg_can_transceiver_cpp/socketcan_support.hpp"
#include "pkg_harvester_c8_control/can_health.hpp"
#include "pkg_harvester_c8_control/protocol.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_srvs/srv/set_bool.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace autohar_c8
{
using CanFrame = pkg_can_transceiver_cpp::msg::CanFrame;
using CallbackReturn = hardware_interface::CallbackReturn;

class C8System final : public hardware_interface::SystemInterface
{
  static double steady_now()
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  static int64_t system_now_ns()
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  }
  static std::vector<double> numbers(std::string value)
  {
    std::replace(value.begin(), value.end(), ',', ' ');
    std::istringstream stream(value);
    std::vector<double> result;
    double number;
    while (stream >> number) {result.push_back(number);}
    if (!stream.eof()) {throw std::invalid_argument("invalid numeric list");}
    return result;
  }
public:
  ~C8System() override {shutdown();}
  CallbackReturn on_init(const hardware_interface::HardwareInfo & info) override
  {
    if (SystemInterface::on_init(info) != CallbackReturn::SUCCESS) {return CallbackReturn::ERROR;}
    try {
      if (info.joints.size() != 2 || info.joints[0].name != "left_track_joint" ||
        info.joints[1].name != "right_track_joint")
      {throw std::invalid_argument("expected left_track_joint, right_track_joint in that order");}
      for (const auto & joint : info.joints) {
        if (joint.command_interfaces.size() != 1 || joint.command_interfaces[0].name != "velocity" ||
          !joint.state_interfaces.empty())
        {throw std::invalid_argument("track joints must export command velocity only; no wheel encoders");}
      }
      const auto & p = info.hardware_parameters;
      Config cfg;
      cfg.gauge = std::stod(p.at("track_gauge"));
      cfg.min_radius = std::stod(p.at("min_turning_radius"));
      cfg.linear_deadband = std::stod(p.at("linear_deadband"));
      cfg.angular_deadband = std::stod(p.at("angular_deadband"));
      cfg.command_timeout = std::stod(p.at("command_timeout"));
      cfg.feedback_timeout = std::stod(p.at("feedback_timeout"));
      cfg.reverse_steering_sign = std::stoi(p.at("reverse_steering_sign"));
      if (p.count("request_ramp_per_s")) {cfg.request_ramp_per_s = std::stod(p.at("request_ramp_per_s"));}
      cfg.forward = {numbers(p.at("forward_speeds")), numbers(p.at("forward_requests"))};
      cfg.reverse = {numbers(p.at("reverse_speeds")), numbers(p.at("reverse_requests"))};
      session_ = std::make_unique<Session>(cfg);
      dry_run_ = p.at("dry_run") == "true";
      calibrated_ = p.at("calibration_confirmed") == "true";
      keyboard_trial_ = p.count("keyboard_trial") && p.at("keyboard_trial") == "true";
      interface_ = p.at("can_interface");
      if (p.count("operator_approved_fixed_autonomy") && p.at("operator_approved_fixed_autonomy") == "true") {
        throw std::invalid_argument("fixed 450 autonomy was replaced by the measured map 450 = 0.5 m/s: set "
          "operator_approved_measured_autonomy with speeds [0, 0.6] -> requests [0, 540] (config/c8_autonomy.yaml)");
      }
      measured_autonomy_ = p.count("operator_approved_measured_autonomy") &&
        p.at("operator_approved_measured_autonomy") == "true";
      bool fixed = false;
      if (measured_autonomy_) {
        if (keyboard_trial_ || interface_ != "can0" ||
          !measured_linear_map(cfg.forward) || !measured_linear_map(cfg.reverse))
        {
          throw std::invalid_argument("measured autonomy requires CAN0 and the linear map 450 = 0.5 m/s, "
            "ending at <= 0.6 m/s (540), in both directions");
        }
      } else if (keyboard_trial_) {
        // Explicit approved field profile, bounded at the hardware layer even for an oversized reference.
        fixed = p.count("keyboard_fixed_requests") && p.at("keyboard_fixed_requests") == "true";
        const double fwd_request = cfg.forward.requests.back();
        const double rev_request = cfg.reverse.requests.back();
        const bool requests_ok = fixed ?
          (fwd_request == rev_request && (fwd_request == 200 || fwd_request == 450)) :
          (fwd_request <= 80 && rev_request <= 60);
        if (interface_ != "can0" || !p.count("operator_approved_keyboard") ||
          p.at("operator_approved_keyboard") != "true" ||
          !requests_ok ||
          cfg.forward.speeds.back() > .20 || cfg.reverse.speeds.back() > .15) {
          throw std::invalid_argument("keyboard trial requires approved bounded CAN0 maps");
        }
      }
      session_->config.forward.fixed_request = fixed;
      session_->config.reverse.fixed_request = fixed;
      if (interface_.empty() || interface_.size() >= IFNAMSIZ) {
        throw std::invalid_argument("invalid CAN interface name");
      }
    } catch (const std::exception & error) {
      RCLCPP_ERROR(rclcpp::get_logger("C8System"), "%s", error.what());
      return CallbackReturn::ERROR;
    }
    state_.fill(std::numeric_limits<double>::quiet_NaN());
    return CallbackReturn::SUCCESS;
  }
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override
  {
    // Humble command handles are move-only; an initializer_list would try to copy them.
    std::vector<hardware_interface::CommandInterface> result;
    result.emplace_back("left_track_joint", "velocity", &left_);
    result.emplace_back("right_track_joint", "velocity", &right_);
    result.emplace_back("c8", "sequence", &sequence_);
    return result;
  }
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override
  {
    std::vector<hardware_interface::StateInterface> result;
    for (size_t i = 0; i < state_names_.size(); ++i) {
      result.emplace_back("c8", state_names_[i], &state_[i]);
    }
    return result;
  }
  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override
  {
    if (!dry_run_ && !calibrated_ && !keyboard_trial_ && !measured_autonomy_) {
      RCLCPP_ERROR(rclcpp::get_logger("C8System"),
        "Physical CAN requires confirmed calibration or an explicitly approved field profile");
      return CallbackReturn::ERROR;
    }
    try {
      health_ = CanHealth{};
      source_stamps_.fill(0);
      recovery_required_ = retire_requested_ = transport_ready_ = false;
      recovery_ready_since_ = -1.;
      idle_manual_pairs_ = 0;
      manual_idle_confirmed_ = false;
      if (!dry_run_) {open_can();}
      node_ = std::make_shared<rclcpp::Node>("c8_hardware", rclcpp::NodeOptions().use_global_arguments(false));
      tx_ = node_->create_publisher<CanFrame>(dry_run_ ? "/c8/can_tx_preview" : "/c8/can_tx_observed", 10);
      rx_ = node_->create_publisher<CanFrame>("/c8/can_rx_observed", 10);
      diagnostics_ = node_->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10);
      if (dry_run_) {
        feedback_sub_ = node_->create_subscription<CanFrame>("/c8/can_rx_preview", 10,
          [this](CanFrame::ConstSharedPtr msg) {
            if (msg->is_rtr || msg->dlc != 8) {return;}
            if (msg->header.stamp.sec < 0 || msg->header.stamp.nanosec >= 1000000000) {return;}
            if (msg->is_error) {
              const auto age = system_now_ns() - (int64_t(msg->header.stamp.sec) * 1000000000 + msg->header.stamp.nanosec);
              if (age < -50000000 || age > int64_t(session_->config.feedback_timeout * 1e9)) {return;}
              can_frame raw{}; raw.can_id = (msg->id & CAN_ERR_MASK) | CAN_ERR_FLAG; raw.can_dlc = 8;
              std::copy(msg->data.begin(), msg->data.end(), raw.data);
              observe_can_error(raw);
              return;
            }
            if (!msg->is_extended) {return;}
            accept(Frame{msg->id, msg->data},
              int64_t(msg->header.stamp.sec) * 1000000000 + msg->header.stamp.nanosec);
          });
      }
      enable_ = node_->create_service<std_srvs::srv::SetBool>(keyboard_trial_ ? "/c8/keyboard_enable" : "/c8/enable",
        [this](std_srvs::srv::SetBool::Request::SharedPtr req,
        std_srvs::srv::SetBool::Response::SharedPtr res) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!req->data) {session_->stop("operator_disabled"); res->success = true;}
          else if (!health_.fault.empty()) {
            res->success = false;
            session_->stop(health_.fault);
          } else if (!active_ || estop_ || paused_) {
            res->success = false;
            session_->stop("inactive_paused_or_estop");
          } else {
            // An explicit enable may first clear C8's stop latch using manual
            // frames, so wake a previously quiet manual sender.
            manual_idle_confirmed_ = false;
            idle_manual_pairs_ = 0;
            res->success = session_->enable(steady_now());
          }
          res->message = session_->reason;
        });
      reset_can_ = node_->create_service<std_srvs::srv::Trigger>(
        keyboard_trial_ ? "/c8/keyboard_reset_can_fault" : "/c8/reset_can_fault",
        [this](std_srvs::srv::Trigger::Request::SharedPtr,
        std_srvs::srv::Trigger::Response::SharedPtr res) {
          std::lock_guard<std::mutex> lock(mutex_);
          const double now = steady_now();
          const auto & f = session_->feedback;
          // This is deliberately separate from enable: a queued enable request
          // from before the fault cannot clear the transport latch.
          if (!recovery_required_ || health_.fault != "CAN_bus_off" ||
            !transport_ready_ || recovery_ready_since_ < 0 || now-recovery_ready_since_ < 1. ||
            !active_ || paused_ || estop_ || !f.fresh(now, session_->config.feedback_timeout) ||
            !f.healthy() || f.drive_rpm != 0 || !session_->command_fresh(now) ||
            std::abs(session_->requested.linear) > session_->config.linear_deadband ||
            std::abs(session_->requested.angular) > session_->config.angular_deadband)
          {
            res->success = false;
            res->message = "CAN_reset_requires_recovered_link_fresh_zero_command_and_stopped_healthy_feedback";
            return;
          }
          health_.fault.clear();
          health_.tx_blocked = false;
          recovery_required_ = false;
          session_->release("CAN_recovered_manual_start_required");
          session_->forget_command();
          idle_manual_pairs_ = 0;
          manual_idle_confirmed_ = false;
          res->success = true;
          res->message = "neutral_manual_frames_requested; confirm manual feedback, then start again";
        });
      release_ = node_->create_service<std_srvs::srv::Trigger>(
        keyboard_trial_ ? "/c8/keyboard_release" : "/c8/release",
        [this](std_srvs::srv::Trigger::Request::SharedPtr,
        std_srvs::srv::Trigger::Response::SharedPtr res) {
          std::lock_guard<std::mutex> lock(mutex_);
          if (!health_.fault.empty()) {
            res->success = false;
            res->message = health_.fault + "; wait for capture recovery, then explicitly reset CAN fault";
            return;
          }
          session_->stop("manual_release_requested");
          const auto & feedback = session_->feedback;
          if (!active_ || !feedback.fresh(steady_now(), session_->config.feedback_timeout) ||
            feedback.drive_rpm > session_->config.stop_rpm)
          {
            res->success = false;
            res->message = "fresh_stopped_feedback_required_for_manual_release";
            return;
          }
          session_->release("operator_released_to_manual");
          idle_manual_pairs_ = 0;
          manual_idle_confirmed_ = false;
          res->success = true;
          res->message = "neutral_manual_frames_requested; verify C8 feedback";
        });
      estop_sub_ = node_->create_subscription<std_msgs::msg::Bool>("/mission/estop", 1,
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(mutex_);
          estop_ = msg->data;
          if (estop_) {session_->stop("software_estop");}
        });
      pause_sub_ = node_->create_subscription<std_msgs::msg::Bool>("/mission/pause", 1,
        [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(mutex_);
          paused_ = msg->data;
          if (paused_) {session_->stop("paused");}
        });
      timer_ = node_->create_wall_timer(std::chrono::milliseconds(10), [this]() {poll();});
      executor_ = std::make_unique<rclcpp::executors::SingleThreadedExecutor>();
      executor_->add_node(node_);
      thread_ = std::thread([this]() {executor_->spin();});
      RCLCPP_INFO(node_->get_logger(), "C8 %s; explicit /c8/enable required; yaw magnitude is not controllable",
        dry_run_ ? "preview (no socket opened)" : interface_.c_str());
    } catch (const std::exception & error) {
      RCLCPP_ERROR(rclcpp::get_logger("C8System"), "%s", error.what());
      shutdown();
      return CallbackReturn::ERROR;
    }
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_activate(const rclcpp_lifecycle::State &) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!health_.fault.empty()) {return CallbackReturn::ERROR;}
    left_ = right_ = sequence_ = 0;
    session_->stop("activated_disarmed");
    active_ = true;
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override
  {
    deactivate();
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State &) override
  {
    shutdown();
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State &) override
  {
    shutdown();
    return CallbackReturn::SUCCESS;
  }
  CallbackReturn on_error(const rclcpp_lifecycle::State &) override
  {
    shutdown();
    return CallbackReturn::SUCCESS;
  }
  hardware_interface::return_type read(const rclcpp::Time &, const rclcpp::Duration &) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto & f = session_->feedback;
    state_ = {double(f.drive_rpm), double(f.header), double(f.run_state), double(f.fault),
      double(f.last_heartbeat), double(f.fresh(steady_now(), session_->config.feedback_timeout)),
      double(session_->armed), session_->requested.linear, session_->requested.angular,
      double(f.automatic)};
    return hardware_interface::return_type::OK;
  }
  hardware_interface::return_type write(const rclcpp::Time &, const rclcpp::Duration &) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_) {session_->command(left_, right_, sequence_, steady_now());}
    return hardware_interface::return_type::OK;
  }
private:
  void open_can()
  {
    tx_owner_.claim(interface_);
    link_ = pkg_can_transceiver_cpp::read_can_link(interface_);
    const auto problem = pkg_can_transceiver_cpp::c8_link_problem(link_);
    if (!problem.empty()) {throw std::runtime_error(problem + ": " + interface_);}
    last_link_check_ = steady_now();
    RCLCPP_INFO(rclcpp::get_logger("C8System"),
      "CAN config %s: classic bitrate=%u sample_point=%u/1000 restart_ms=%u ctrlmode=0x%X state=%u",
      interface_.c_str(), link_.bitrate, link_.sample_point, link_.restart_ms, link_.ctrlmode, link_.state);
    fd_ = socket(PF_CAN, SOCK_RAW | SOCK_NONBLOCK | SOCK_CLOEXEC, CAN_RAW);
    if (fd_ < 0) {throw std::runtime_error("cannot create SocketCAN socket");}
    const unsigned index = if_nametoindex(interface_.c_str());
    if (!index) {throw std::runtime_error("configured CAN interface does not exist");}
    const int timestamp = 1;
    if (setsockopt(fd_, SOL_SOCKET, SO_TIMESTAMPNS, &timestamp, sizeof(timestamp)) < 0) {
      throw std::runtime_error("SO_TIMESTAMPNS unavailable");
    }
    const int receive_buffer = 1024 * 1024, overflow = 1;
    const can_err_mask_t errors = CAN_ERR_MASK;
    if (setsockopt(fd_, SOL_SOCKET, SO_RCVBUF, &receive_buffer, sizeof(receive_buffer)) < 0 ||
      setsockopt(fd_, SOL_SOCKET, SO_RXQ_OVFL, &overflow, sizeof(overflow)) < 0 ||
      setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER, &errors, sizeof(errors)) < 0)
    {throw std::runtime_error("CAN error/overflow reporting unavailable");}
    can_filter filters[4]{};
    const uint32_t ids[4]{WALK_STATUS, CONTROL_STATUS, DRIVE_STATUS, REMOTE_RX_DIAG};
    for (size_t i = 0; i < 4; ++i) {
      filters[i].can_id = ids[i] | CAN_EFF_FLAG;
      filters[i].can_mask = CAN_EFF_MASK | CAN_EFF_FLAG | CAN_RTR_FLAG;
    }
    if (setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_FILTER, filters, sizeof(filters)) < 0) {
      throw std::runtime_error("cannot set CAN filters");
    }
    sockaddr_can address{};
    address.can_family = AF_CAN;
    address.can_ifindex = static_cast<int>(index);
    if (bind(fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
      throw std::runtime_error("cannot bind CAN interface (configure 250 kbit/s externally)");
    }
  }
  void refresh_can_link()
  {
    if (dry_run_ || steady_now() - last_link_check_ < .25) {return;}
    last_link_check_ = steady_now();
    try {
      const auto link = pkg_can_transceiver_cpp::read_can_link(interface_);
      std::lock_guard<std::mutex> lock(mutex_);
      link_ = link;
      const auto problem = pkg_can_transceiver_cpp::c8_link_problem(link);
      if (link.state == CAN_STATE_BUS_OFF && fd_ >= 0) {retire_requested_ = true;}
      if (recovery_required_ && !problem.empty()) {recovery_ready_since_ = -1.;}
      if (recovery_required_ && transport_ready_ && problem.empty() && recovery_ready_since_ < 0) {
        recovery_ready_since_ = steady_now();
      }
      if (!problem.empty()) {
        const auto previous = health_.fault;
        health_.fail(problem, problem != "CAN_error_passive");
        session_->stop(health_.fault);
        if (previous != health_.fault) {
          RCLCPP_ERROR(node_->get_logger(), "%s: state=%u txerr=%u rxerr=%u; explicit CAN recovery and hardware reconfigure required",
            health_.fault.c_str(), link.state, link.tx_errors, link.rx_errors);
        }
      }
    } catch (const std::exception & error) {
      std::lock_guard<std::mutex> lock(mutex_);
      health_.fail("CAN_status_unavailable", true);
      session_->stop(health_.fault);
      RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000, "%s", error.what());
    }
  }
  void observe_can_error(const can_frame & raw)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto previous = health_.fault;
    health_.observe_error(raw);
    if (raw.can_id & CAN_ERR_BUSOFF) {retire_requested_ = true;}
    if (recovery_required_) {recovery_ready_since_ = transport_ready_ ? steady_now() : -1.;}
    if (dry_run_ && recovery_required_ && (raw.can_id & CAN_ERR_RESTARTED)) {
      transport_ready_ = true;
      recovery_ready_since_ = steady_now();
      session_->feedback = Feedback{};
      source_stamps_.fill(0);
    }
    if (!health_.fault.empty()) {session_->stop(health_.fault);}
    // Critical transitions must not be hidden behind protocol-error log throttling.
    if (previous != health_.fault || (raw.can_id & (CAN_ERR_BUSOFF | CAN_ERR_RESTARTED))) {
      RCLCPP_ERROR(node_->get_logger(), "%s: error mask=0x%X ctrl=0x%02X; reconfigure required",
        health_.fault.c_str(), health_.last_error_mask, health_.controller);
    }
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
      "CAN error mask=0x%X ctrl=0x%02X protocol=0x%02X location=0x%02X data_tx=%u data_rx=%u total=%llu",
      health_.last_error_mask, health_.controller, health_.protocol, health_.location,
      raw.data[6], raw.data[7], static_cast<unsigned long long>(health_.errors));
  }
  void accept(const Frame & frame, int64_t stamp)
  {
    if (frame.id == REMOTE_RX_DIAG) {  // diagnostics only: not part of feedback freshness
      std::lock_guard<std::mutex> lock(mutex_);
      session_->feedback.accept(frame, steady_now());
      return;
    }
    const uint32_t ids[3]{WALK_STATUS, CONTROL_STATUS, DRIVE_STATUS};
    for (size_t i = 0; i < 3; ++i) {
      if (frame.id != ids[i]) {continue;}
      const int64_t age = system_now_ns() - stamp;
      std::lock_guard<std::mutex> lock(mutex_);
      if (stamp <= source_stamps_[i] || age < -50000000 ||
        age > static_cast<int64_t>(session_->config.feedback_timeout * 1e9)) {return;}
      source_stamps_[i] = stamp;
      session_->feedback.accept(frame, steady_now());
      return;
    }
  }
  void receive()
  {
    for (int count = 0; count < 256; ++count) {
      can_frame raw{};
      iovec buffer{&raw, sizeof(raw)};
      alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec)) + CMSG_SPACE(sizeof(uint32_t))]{};
      msghdr packet{};
      packet.msg_iov = &buffer; packet.msg_iovlen = 1;
      packet.msg_control = control; packet.msg_controllen = sizeof(control);
      const auto received = recvmsg(fd_, &packet, MSG_DONTWAIT);
      if (received < 0) {
        const int error = errno;
        if (error == EINTR) {continue;}
        if (error != EAGAIN && error != EWOULDBLOCK) {
          std::lock_guard<std::mutex> lock(mutex_);
          health_.last_rx_errno = error;
          health_.fail("CAN_receive_failed", error == ENETDOWN || error == ENODEV || error == EBADF);
          session_->stop(health_.fault);
          RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
            "CAN recvmsg failed: errno=%d (%s)", error, std::strerror(error));
        }
        break;
      }
      if (received != sizeof(raw) || (packet.msg_flags & MSG_TRUNC) || raw.can_dlc != 8) {continue;}
      const bool is_error = (raw.can_id & CAN_ERR_FLAG) != 0;
      if (is_error) {observe_can_error(raw);}
      else if (!(raw.can_id & CAN_EFF_FLAG) || (raw.can_id & CAN_RTR_FLAG)) {continue;}
      if (packet.msg_flags & MSG_CTRUNC) {
        std::lock_guard<std::mutex> lock(mutex_);
        health_.fail("CAN_receive_metadata_truncated"); session_->stop(health_.fault);
        continue;
      }
      int64_t stamp = 0;
      for (auto * c = CMSG_FIRSTHDR(&packet); c; c = CMSG_NXTHDR(&packet, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SO_RXQ_OVFL && c->cmsg_len >= CMSG_LEN(sizeof(uint32_t))) {
          uint32_t drops = 0; std::memcpy(&drops, CMSG_DATA(c), sizeof(drops));
          std::lock_guard<std::mutex> lock(mutex_);
          if (drops != health_.socket_drops) {
            health_.socket_drops = drops; health_.fail("CAN_receive_overflow"); session_->stop(health_.fault);
            RCLCPP_ERROR(node_->get_logger(), "CAN receive queue dropped %u frames total", drops);
          }
        }
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_TIMESTAMPNS &&
          c->cmsg_len >= CMSG_LEN(sizeof(timespec)))
        {
          timespec ts{};
          std::memcpy(&ts, CMSG_DATA(c), sizeof(ts));
          stamp = int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
        }
      }
      if (!stamp) {continue;}
      Frame frame{raw.can_id & (is_error ? CAN_ERR_MASK : CAN_EFF_MASK), {}};
      std::copy(raw.data, raw.data + 8, frame.data.begin());
      if (!is_error) {accept(frame, stamp);}
      auto message = as_message(frame);
      message.is_error = is_error;
      message.is_extended = !is_error;
      message.header.stamp = rclcpp::Time(stamp);
      rx_->publish(message);
    }
  }
  CanFrame as_message(const Frame & frame) const
  {
    CanFrame msg;
    msg.header.stamp = rclcpp::Time(system_now_ns());
    msg.header.frame_id = dry_run_ ? "c8_preview" : interface_;
    msg.id = frame.id; msg.is_extended = true; msg.dlc = 8; msg.data = frame.data;
    return msg;
  }
  bool send(const Frame & frame)
  {
    if (health_.tx_blocked) {return false;}
    if (!dry_run_) {
      can_frame raw{};
      raw.can_id = frame.id | CAN_EFF_FLAG; raw.can_dlc = 8;
      std::copy(frame.data.begin(), frame.data.end(), raw.data);
      const auto written = ::write(fd_, &raw, sizeof(raw));
      const int error = written < 0 ? errno : (written == sizeof(raw) ? 0 : EIO);
      health_.record_write(frame.id, written == sizeof(raw), error);
      if (written != sizeof(raw)) {
        session_->stop(health_.fault);
        RCLCPP_ERROR_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
          "CAN enqueue failed id=0x%08X bytes=%zd errno=%d (%s) failures=%llu; write success only means queued",
          frame.id, written, error, std::strerror(error), static_cast<unsigned long long>(health_.tx_failures));
        return false;
      }
    } else {health_.record_write(frame.id, true, 0);}
    if (frame.id == WALK_CMD) {health_.last_mode_enqueued = frame.data[4];}
    if (tx_ && rclcpp::ok()) {tx_->publish(as_message(frame));}
    return true;
  }
  void recover_transport()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (retire_requested_) {
      retire_requested_ = false;
      recovery_required_ = true;
      transport_ready_ = false;
      recovery_ready_since_ = -1.;
      session_->stop("CAN_bus_off");
      session_->forget_command();
      session_->feedback = Feedback{};
      source_stamps_.fill(0);
      if (fd_ >= 0) {close(fd_); fd_ = -1;}
      // The recovery service must acquire this ownership before down/up.
      // Close the old socket first so no old control sender survives the reset.
      tx_owner_.release();
      RCLCPP_ERROR(node_->get_logger(),
        "CAN BUS-OFF: TX socket closed; capture may recover; operator reset and start required");
    }
    if (dry_run_ || !recovery_required_ || fd_ >= 0 || steady_now()-last_reopen_ < .5) {return;}
    last_reopen_ = steady_now();
    try {
      const auto link = pkg_can_transceiver_cpp::read_can_link(interface_);
      if (!pkg_can_transceiver_cpp::c8_link_problem(link).empty()) {return;}
      open_can();  // Fails while the recovery service still owns the TX lock.
      source_stamps_.fill(0);
      session_->feedback = Feedback{};
      session_->forget_command();
      health_.socket_drops = 0;  // SO_RXQ_OVFL is a per-socket counter.
      transport_ready_ = true;
      recovery_ready_since_ = steady_now();
      RCLCPP_WARN(node_->get_logger(),
        "CAN socket reopened for feedback; all TX remains blocked until operator reset");
    } catch (const std::exception & error) {
      if (fd_ >= 0) {close(fd_); fd_ = -1;}
      tx_owner_.release();
      RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 5000,
        "CAN recovery waiting: %s", error.what());
    }
  }
  void poll()
  {
    if (fd_ >= 0) {receive(); refresh_can_link();}
    recover_transport();
    if (!active_ || steady_now() - last_tx_ < .05) {return;}
    std::lock_guard<std::mutex> lock(mutex_);
    // Read the clock only once the lock is held: write() and the feedback callbacks stamp commands/feedback
    // under the same lock, so a clock read taken before waiting for it can be older than those stamps and
    // fresh data would be judged stale ("command_timeout"/"feedback_timeout" with commands arriving at 20 Hz).
    const double now = steady_now();
    last_tx_ = now;
    if (!active_) {return;}
    if (!health_.fault.empty()) {session_->stop(health_.fault);}
    auto frames = session_->tick(now);
    // Install steering before travel. One bounded zero-motion fallback on failure;
    // subsequent cycles stay disarmed. A dead/reset interface blocks all writes.
    bool pair_enqueued = false;
    const auto & feedback = session_->feedback;
    const bool manual_confirmed = !session_->armed && !session_->hold &&
      feedback.fresh(now, session_->config.feedback_timeout) &&
      !feedback.automatic && !feedback.remote_selected() && !feedback.stop_latched();
    if (manual_confirmed && idle_manual_pairs_ >= 3) {manual_idle_confirmed_ = true;}
    if (session_->armed || session_->hold) {
      idle_manual_pairs_ = 0;
      manual_idle_confirmed_ = false;
    }
    // Once confirmed manual, a feedback gap must NOT wake an idle transmitter.
    const bool idle_quiet = manual_idle_confirmed_ && !session_->armed && !session_->hold;
    if (idle_quiet) {
      // Before takeover / after confirmed manual release, receive only.
    } else if (!health_.fault.empty()) {
      // Already faulted: at most one zero pair per period, even under ENOBUFS.
      const bool steering = send(frames[1]);
      const bool walking = send(frames[0]);
      pair_enqueued = steering && walking;
    } else {
      pair_enqueued = send(frames[1]) && send(frames[0]);
      if (!pair_enqueued && !health_.tx_blocked) {
        frames = session_->tick(now);
        const bool steering = send(frames[1]);
        const bool walking = send(frames[0]);
        pair_enqueued = steering && walking;
      }
    }
    if (pair_enqueued && frames[0].data[4] == MODE_MANUAL) {++idle_manual_pairs_;}
    diagnostic_msgs::msg::DiagnosticArray report;
    report.header.stamp = node_->now();
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "c8/control";
    status.hardware_id = dry_run_ ? "preview" : interface_;
    status.level = !health_.fault.empty() ? 2 : (session_->armed && health_.errors == 0 ? 0 : 1);
    status.message = health_.fault.empty() ? session_->reason : health_.fault;
    auto add = [&status](const std::string & key, const std::string & value) {
        diagnostic_msgs::msg::KeyValue kv; kv.key = key; kv.value = value;
        status.values.push_back(kv);
      };
    add("keyboard_trial", keyboard_trial_ ? "true" : "false");
    add("measured_autonomy", measured_autonomy_ ? "true" : "false");
    add("request_ramp_per_s", std::to_string(session_->config.request_ramp_per_s));
    add("dry_run", dry_run_ ? "true" : "false");
    add("armed", session_->armed ? "true" : "false");
    add("hold_c8_automatic", session_->hold ? "true" : "false");
    // Retain the legacy key, but report the last successful enqueue, never a failed request.
    add("mode_byte_sent", std::to_string(health_.last_mode_enqueued));
    add("mode_byte_requested", std::to_string(frames[0].data[4]));
    add("tx_semantics", dry_run_ ? "preview_only" : "kernel_enqueue_not_bus_ack");
    add("tx_pair_enqueued", pair_enqueued ? "true" : "false");
    add("can_fault", health_.fault);
    add("can_recovery_required", recovery_required_ ? "true" : "false");
    add("can_transport_recovered", transport_ready_ ? "true" : "false");
    add("can_idle_receive_only", idle_quiet ? "true" : "false");
    add("can_tx_blocked", health_.tx_blocked ? "true" : "false");
    add("can_tx_attempts", std::to_string(health_.tx_attempts));
    add("can_tx_enqueued", std::to_string(health_.tx_enqueued));
    add("can_tx_failures", std::to_string(health_.tx_failures));
    add("can_last_tx_errno", std::to_string(health_.last_tx_errno));
    add("can_last_failed_id", std::to_string(health_.last_failed_id));
    add("can_last_rx_errno", std::to_string(health_.last_rx_errno));
    add("can_error_frames", std::to_string(health_.errors));
    add("can_bus_off_events", std::to_string(health_.bus_off_events));
    add("can_last_error_mask", std::to_string(health_.last_error_mask));
    add("can_last_error_ctrl", std::to_string(health_.controller));
    add("can_last_error_protocol", std::to_string(health_.protocol));
    add("can_last_error_location", std::to_string(health_.location));
    add("can_socket_drops", std::to_string(health_.socket_drops));
    add("can_link_state", dry_run_ ? "preview" : std::to_string(link_.state));
    add("can_bitrate", std::to_string(link_.bitrate));
    add("can_sample_point_per_mille", std::to_string(link_.sample_point));
    add("can_restart_ms", dry_run_ ? "preview" : std::to_string(link_.restart_ms));
    add("can_counter_valid", link_.counters_valid ? "true" : "false");
    add("can_tx_error_counter", std::to_string(link_.tx_errors));
    add("can_rx_error_counter", std::to_string(link_.rx_errors));
    add("command_fresh", session_->command_fresh(now) ? "true" : "false");
    add("feedback_fresh", session_->feedback.fresh(now, session_->config.feedback_timeout) ? "true" : "false");
    add("requested_linear_mps", std::to_string(session_->requested.linear));
    add("requested_angular_radps", std::to_string(session_->requested.angular));
    add("drive_rpm_unsigned", std::to_string(session_->feedback.drive_rpm));
    add("header_percent", std::to_string(session_->feedback.header));
    add("c8_run_state", std::to_string(session_->feedback.run_state));
    add("c8_fault", std::to_string(session_->feedback.fault));
    add("c8_auto_feedback", session_->feedback.automatic ? "true" : "false");
    add("c8_remote_flags", std::to_string(session_->feedback.remote_flags));
    add("c8_remote_selected", session_->feedback.remote_selected() ? "true" : "false");
    add("c8_stop_latched", session_->feedback.stop_latched() ? "true" : "false");
    add("c8_rx_count", std::to_string(session_->feedback.rx_count));
    add("c8_rx_mode_last", std::to_string(session_->feedback.rx_mode));
    add("steering_capability", "direction_only_fixed_current_no_yaw_rate_feedback");
    report.status.push_back(status);
    diagnostics_->publish(report);
  }
  void deactivate()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_.exchange(false) || !session_) {return;}
    session_->release("deactivated");
    const auto frames = encode(Motion{}, MODE_MANUAL, session_->feedback.header);
    // chaofei_58 never returns to the lever on a timeout: without these neutral 00 frames C8 stays automatic,
    // stopped, after this process exits. Best effort only (a dead bus or a killed process sends nothing).
    for (int i = 0; i < 3; ++i) {send(frames[1]); send(frames[0]);}
  }
  void shutdown()
  {
    deactivate();
    if (executor_) {executor_->cancel();}
    if (thread_.joinable()) {thread_.join();}
    timer_.reset(); executor_.reset();
    enable_.reset(); release_.reset(); reset_can_.reset(); feedback_sub_.reset(); estop_sub_.reset(); pause_sub_.reset();
    tx_.reset(); rx_.reset(); diagnostics_.reset(); node_.reset();
    if (fd_ >= 0) {close(fd_); fd_ = -1;}
    tx_owner_.release();
  }
  CanHealth health_;
  pkg_can_transceiver_cpp::CanTxOwner tx_owner_;
  pkg_can_transceiver_cpp::CanLinkStatus link_;
  double last_link_check_{0}, last_reopen_{0}, recovery_ready_since_{-1};
  bool recovery_required_{false}, retire_requested_{false}, transport_ready_{false};
  unsigned idle_manual_pairs_{0};
  bool manual_idle_confirmed_{false};
  std::unique_ptr<Session> session_;
  std::mutex mutex_;
  std::atomic<bool> active_{false};
  bool dry_run_{true}, calibrated_{false}, keyboard_trial_{false}, measured_autonomy_{false};
  bool estop_{false}, paused_{false};
  std::string interface_;
  int fd_{-1};
  double left_{0}, right_{0}, sequence_{0}, last_tx_{0};
  std::array<int64_t, 3> source_stamps_{};
  const std::array<std::string, 10> state_names_{
    "drive_rpm", "header_percent", "run_state", "fault_code", "heartbeat",
    "feedback_fresh", "armed", "requested_linear", "requested_angular", "auto_feedback"};
  std::array<double, 10> state_{};
  rclcpp::Node::SharedPtr node_;
  std::unique_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  std::thread thread_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<CanFrame>::SharedPtr tx_, rx_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_;
  rclcpp::Subscription<CanFrame>::SharedPtr feedback_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_, pause_sub_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr release_, reset_can_;
};
}  // namespace autohar_c8

PLUGINLIB_EXPORT_CLASS(autohar_c8::C8System, hardware_interface::SystemInterface)
