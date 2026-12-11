#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/error.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/socket.h>
#include <unistd.h>

#include "pkg_can_transceiver_cpp/msg/can_frame.hpp"
#include "pkg_can_transceiver_cpp/socketcan_support.hpp"
#include "rclcpp/rclcpp.hpp"
#include "heartbeat.hpp"
#include "receive_timestamp.hpp"

namespace pkg_can_transceiver_cpp
{

class CanTransceiverNode final : public rclcpp::Node
{
public:
  CanTransceiverNode()
  : Node("can_transceiver")
  {
    interface_ = declare_parameter<std::string>("interface", "can0");
    const int poll_period_ms = declare_parameter<int>("poll_period_ms", 1);
    receive_own_messages_ = declare_parameter<bool>("receive_own_messages", false);
    enable_error_frames_ = declare_parameter<bool>("enable_error_frames", true);
    const int64_t heartbeat_id = declare_parameter<int64_t>("heartbeat_can_id", 0x18FF1020);
    if (heartbeat_id < -1 || heartbeat_id > static_cast<int64_t>(CAN_EFF_MASK)) {
      throw std::invalid_argument("heartbeat_can_id must be -1 or a 29-bit CAN ID");
    }
    receive_only_ = declare_parameter<bool>("receive_only", false);
    if (!receive_only_ && !enable_error_frames_) {
      throw std::invalid_argument("CAN transmit mode requires enable_error_frames:=true");
    }
    heartbeat_enabled_ = !receive_only_ && heartbeat_id >= 0;
    heartbeat_can_id_ = heartbeat_enabled_ ? static_cast<canid_t>(heartbeat_id) : 0U;

    const auto qos = rclcpp::QoS(rclcpp::KeepLast(1000)).reliable();
    rx_publisher_ = create_publisher<CanFrame>("can_rx", qos);
    if (!receive_only_) {
      tx_subscription_ = create_subscription<CanFrame>(
        "can_tx", qos,
        [this](const CanFrame::SharedPtr message) {send_frame(*message);});
    }

    try {
      if (!receive_only_) {
        tx_owner_.claim(interface_);
        const auto link = read_can_link(interface_);
        if (!link.up || (link.kind == "can" && link.state >= CAN_STATE_BUS_OFF)) {
          throw std::runtime_error("CAN transmitter requires an UP interface without bus-off; recover it before starting");
        }
      }
      open_socket();
    } catch (...) {close_socket(); throw;}

    const auto period = std::chrono::milliseconds(std::max(1, poll_period_ms));
    receive_timer_ = create_wall_timer(period, [this]() {receive_pending_frames();});
    if (heartbeat_enabled_) {
      heartbeat_timer_ = create_wall_timer(
        std::chrono::seconds(1),
        [this]() {write_frame(make_heartbeat_frame(heartbeat_can_id_, received_frame_count_));});
      RCLCPP_INFO(
        get_logger(), "Heartbeat: 1 Hz, extended ID 0x%08X, cumulative RX count uint64 little-endian",
        heartbeat_can_id_);
    } else {
      RCLCPP_INFO(get_logger(), "Heartbeat disabled: heartbeat_can_id is not configured");
    }

    RCLCPP_INFO(
      get_logger(), "Listening for all classic CAN frames on %s; topics: can_rx, can_tx; stamp: kernel CLOCK_REALTIME",
      interface_.c_str());
  }

  ~CanTransceiverNode() override
  {
    close_socket();
  }

private:
  using CanFrame = pkg_can_transceiver_cpp::msg::CanFrame;

  void open_socket()
  {
    socket_fd_ = socket(PF_CAN, SOCK_RAW | SOCK_CLOEXEC, CAN_RAW);
    if (socket_fd_ < 0) {
      throw std::runtime_error("socket(PF_CAN) failed: " + std::string(std::strerror(errno)));
    }

    const unsigned int interface_index = if_nametoindex(interface_.c_str());
    if (interface_index == 0U) {
      const std::string error = "SocketCAN interface '" + interface_ +
        "' was not found: " + std::strerror(errno);
      close_socket();
      throw std::runtime_error(error);
    }

    const int requested_buffer = 1024 * 1024;
    const int overflow_enabled = 1;
    if (setsockopt(socket_fd_, SOL_SOCKET, SO_RCVBUF, &requested_buffer, sizeof(requested_buffer)) < 0 ||
        setsockopt(socket_fd_, SOL_SOCKET, SO_RXQ_OVFL, &overflow_enabled, sizeof(overflow_enabled)) < 0)
    {
      throw std::runtime_error("CAN receive buffer/overflow diagnostics unavailable");
    }
    int actual_buffer = 0;
    socklen_t buffer_size = sizeof(actual_buffer);
    getsockopt(socket_fd_, SOL_SOCKET, SO_RCVBUF, &actual_buffer, &buffer_size);
    RCLCPP_INFO(get_logger(), "CAN socket receive buffer: %d bytes (kernel may cap request)", actual_buffer);

    const int timestamp_enabled = 1;
    if (setsockopt(
        socket_fd_, SOL_SOCKET, SO_TIMESTAMPNS,
        &timestamp_enabled, sizeof(timestamp_enabled)) < 0)
    {
      const std::string error = "SO_TIMESTAMPNS failed: " +
        std::string(std::strerror(errno));
      close_socket();
      throw std::runtime_error(error);
    }

    const int receive_own = receive_own_messages_ ? 1 : 0;
    if (setsockopt(
        socket_fd_, SOL_CAN_RAW, CAN_RAW_RECV_OWN_MSGS,
        &receive_own, sizeof(receive_own)) < 0)
    {
      const std::string error = "CAN_RAW_RECV_OWN_MSGS failed: " +
        std::string(std::strerror(errno));
      close_socket();
      throw std::runtime_error(error);
    }

    const can_err_mask_t error_mask = enable_error_frames_ ? CAN_ERR_MASK : 0U;
    if (setsockopt(
        socket_fd_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER,
        &error_mask, sizeof(error_mask)) < 0)
    {
      const std::string error = "CAN_RAW_ERR_FILTER failed: " +
        std::string(std::strerror(errno));
      close_socket();
      throw std::runtime_error(error);
    }

    sockaddr_can address{};
    address.can_family = AF_CAN;
    address.can_ifindex = static_cast<int>(interface_index);
    if (bind(socket_fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) < 0) {
      const std::string error = "bind(" + interface_ + ") failed: " +
        std::string(std::strerror(errno));
      close_socket();
      throw std::runtime_error(error);
    }

    const int flags = fcntl(socket_fd_, F_GETFL, 0);
    if (flags < 0 || fcntl(socket_fd_, F_SETFL, flags | O_NONBLOCK) < 0) {
      const std::string error = "Failed to make CAN socket non-blocking: " +
        std::string(std::strerror(errno));
      close_socket();
      throw std::runtime_error(error);
    }
  }

  void close_socket()
  {
    if (socket_fd_ >= 0) {
      close(socket_fd_);
      socket_fd_ = -1;
    }
  }

  void receive_pending_frames()
  {
    // Yield to the heartbeat timer even when receive traffic is continuous.
    for (std::size_t processed = 0; processed < 256 && rclcpp::ok(); ++processed) {
      can_frame frame{};
      iovec buffer{&frame, sizeof(frame)};
      alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec)) + CMSG_SPACE(sizeof(uint32_t))]{};
      msghdr packet{};
      packet.msg_control = control;
      packet.msg_controllen = sizeof(control);
      packet.msg_iov = &buffer;
      packet.msg_iovlen = 1;
      const ssize_t bytes_read = recvmsg(socket_fd_, &packet, 0);

      if (bytes_read < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          return;
        }
        if (errno == EINTR) {
          continue;
        }
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 1000, "CAN read failed: %s", std::strerror(errno));
        return;
      }

      if (bytes_read != CAN_MTU || (packet.msg_flags & MSG_TRUNC) != 0) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Ignoring a non-classic CAN frame of %zd bytes", bytes_read);
        continue;
      }

      const auto receive_stamp = kernel_receive_timestamp(packet);
      if (!receive_stamp) {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 1000,
          "Ignoring CAN frame without a valid kernel CLOCK_REALTIME receive timestamp");
        continue;
      }

      for (auto * header = CMSG_FIRSTHDR(&packet); header; header = CMSG_NXTHDR(&packet, header)) {
        if (header->cmsg_level == SOL_SOCKET && header->cmsg_type == SO_RXQ_OVFL &&
            header->cmsg_len >= CMSG_LEN(sizeof(uint32_t))) {
          uint32_t drops = 0;
          std::memcpy(&drops, CMSG_DATA(header), sizeof(drops));
          if (drops != socket_drops_) {
            RCLCPP_ERROR(get_logger(), "CAN socket receive overflow: total=%u delta=%u",
              drops, drops - socket_drops_);
            socket_drops_ = drops;
            if (!receive_only_) {
              tx_fault_latched_ = true;
              RCLCPP_ERROR(get_logger(), "CAN RX overflow may hide error events; TX disabled until node restart");
            }
          }
        }
      }
      if (frame.can_id & CAN_ERR_FLAG) {
        if (frame.can_id & (CAN_ERR_BUSOFF | CAN_ERR_RESTARTED)) {
          tx_fault_latched_ = true;
          RCLCPP_ERROR(get_logger(), "CAN %s: error mask=0x%X; transmission disabled until node restart",
            (frame.can_id & CAN_ERR_BUSOFF) ? "BUS-OFF" : "restarted", frame.can_id & CAN_ERR_MASK);
        }
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
          "CAN error mask=0x%08X ctrl=0x%02X protocol=0x%02X location=0x%02X tx=%u rx=%u",
          frame.can_id & CAN_ERR_MASK, frame.data[1], frame.data[2], frame.data[3],
          frame.data[6], frame.data[7]);
      }

      if (is_counted_rx_frame(frame, packet.msg_flags)) {
        ++received_frame_count_;
      }

      CanFrame message;
      message.header.stamp.sec = static_cast<int32_t>(receive_stamp->tv_sec);
      message.header.stamp.nanosec = static_cast<uint32_t>(receive_stamp->tv_nsec);
      message.header.frame_id = interface_;
      message.is_extended = (frame.can_id & CAN_EFF_FLAG) != 0U;
      message.is_rtr = (frame.can_id & CAN_RTR_FLAG) != 0U;
      message.is_error = (frame.can_id & CAN_ERR_FLAG) != 0U;
      message.id = frame.can_id & (message.is_error ? CAN_ERR_MASK : (message.is_extended ? CAN_EFF_MASK : CAN_SFF_MASK));
      message.dlc = std::min<uint8_t>(frame.can_dlc, CAN_MAX_DLEN);
      std::copy_n(frame.data, CAN_MAX_DLEN, message.data.begin());
      rx_publisher_->publish(message);
    }
  }

  void send_frame(const CanFrame & message)
  {
    if (message.is_error) {
      RCLCPP_WARN(get_logger(), "Error frames are kernel-generated and cannot be transmitted");
      return;
    }

    const canid_t maximum_id = message.is_extended ? CAN_EFF_MASK : CAN_SFF_MASK;
    if (message.id > maximum_id) {
      RCLCPP_WARN(
        get_logger(), "CAN ID 0x%X is outside the %s-frame range", message.id,
        message.is_extended ? "extended" : "standard");
      return;
    }
    if (message.dlc > CAN_MAX_DLEN) {
      RCLCPP_WARN(get_logger(), "Classic CAN DLC must be between 0 and 8");
      return;
    }

    can_frame frame{};
    frame.can_id = message.id;
    if (message.is_extended) {
      frame.can_id |= CAN_EFF_FLAG;
    }
    if (message.is_rtr) {
      frame.can_id |= CAN_RTR_FLAG;
    }
    frame.can_dlc = message.dlc;
    std::copy_n(message.data.begin(), CAN_MAX_DLEN, frame.data);

    write_frame(frame);
  }

  void write_frame(const can_frame & frame)
  {
    if (receive_only_ || tx_fault_latched_) {return;}
    const ssize_t bytes_written = write(socket_fd_, &frame, sizeof(frame));
    if (bytes_written != CAN_MTU) {
      const int error = bytes_written < 0 ? errno : EIO;
      tx_fault_latched_ = true;
      RCLCPP_ERROR(get_logger(),
        "CAN enqueue failed for ID 0x%X: bytes=%zd errno=%d (%s); TX disabled until node restart",
        frame.can_id & CAN_EFF_MASK, bytes_written, error, std::strerror(error));
    }
  }

  CanTxOwner tx_owner_;
  bool tx_fault_latched_{false};
  int socket_fd_{-1};
  std::string interface_;
  bool receive_own_messages_{false};
  bool enable_error_frames_{true};
  bool heartbeat_enabled_{false};
  bool receive_only_{false};
  canid_t heartbeat_can_id_{0};
  uint64_t received_frame_count_{0};
  uint32_t socket_drops_{0};
  rclcpp::Publisher<CanFrame>::SharedPtr rx_publisher_;
  rclcpp::Subscription<CanFrame>::SharedPtr tx_subscription_;
  rclcpp::TimerBase::SharedPtr receive_timer_;
  rclcpp::TimerBase::SharedPtr heartbeat_timer_;
};

}  // namespace pkg_can_transceiver_cpp

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<pkg_can_transceiver_cpp::CanTransceiverNode>());
  } catch (const std::exception & exception) {
    RCLCPP_FATAL(rclcpp::get_logger("can_transceiver"), "%s", exception.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
