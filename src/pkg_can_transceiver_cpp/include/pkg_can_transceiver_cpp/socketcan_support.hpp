#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <linux/can.h>
#include <linux/can/netlink.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace pkg_can_transceiver_cpp
{
class ScopedFd
{
public:
  explicit ScopedFd(int value = -1) : value_(value) {}
  ~ScopedFd() {reset();}
  ScopedFd(const ScopedFd &) = delete;
  ScopedFd & operator=(const ScopedFd &) = delete;
  int get() const {return value_;}
  void reset(int value = -1) {if (value_ >= 0) {::close(value_);} value_ = value;}
private:
  int value_;
};

// Cooperative, process-wide ownership for this project's physical senders. Abstract Unix
// sockets are released on exit/crash and shared across users in the network namespace.
// Receive-only sockets do not claim this lock. External can-utils do not participate.
class CanTxOwner
{
public:
  void claim(const std::string & interface)
  {
    if (fd_.get() >= 0) {throw std::runtime_error("CAN transmitter already claimed");}
    const std::string name = "autohar.can.tx." + interface;
    sockaddr_un address{};
    if (name.size() + 1 > sizeof(address.sun_path)) {
      throw std::invalid_argument("CAN transmitter lock name too long");
    }
    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {throw std::runtime_error("CAN transmitter lock socket: " + std::string(std::strerror(errno)));}
    fd_.reset(fd);
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path + 1, name.data(), name.size());
    if (::bind(fd, reinterpret_cast<sockaddr *>(&address),
      offsetof(sockaddr_un, sun_path) + 1 + name.size()) < 0)
    {
      const int error = errno;
      fd_.reset();
      throw std::runtime_error("Cannot own CAN transmitter on " + interface + ": " +
        std::strerror(error) + "; stop the other sender, or use receive_only:=true for recording");
    }
  }
  void release() {fd_.reset();}
private:
  ScopedFd fd_;
};

struct CanLinkStatus
{
  bool up{false};
  std::string kind;
  uint32_t mtu{0}, bitrate{0}, sample_point{0}, restart_ms{UINT32_MAX};
  uint32_t state{CAN_STATE_MAX}, ctrlmode{0};
  bool counters_valid{false};
  uint16_t tx_errors{0}, rx_errors{0};
};

template<typename T>
inline bool read_can_attribute(const rtattr * attribute, T & value)
{
  if (RTA_PAYLOAD(attribute) < sizeof(T)) {return false;}
  std::memcpy(&value, RTA_DATA(attribute), sizeof(T));
  return true;
}

inline CanLinkStatus parse_can_link(const nlmsghdr * header)
{
  CanLinkStatus result;
  if (header->nlmsg_type != RTM_NEWLINK || header->nlmsg_len < NLMSG_LENGTH(sizeof(ifinfomsg))) {
    throw std::runtime_error("invalid CAN link response");
  }
  const auto * info = static_cast<const ifinfomsg *>(NLMSG_DATA(header));
  result.up = (info->ifi_flags & IFF_UP) != 0;
  int length = IFLA_PAYLOAD(header);
  for (auto * attr = IFLA_RTA(info); RTA_OK(attr, length); attr = RTA_NEXT(attr, length)) {
    if ((attr->rta_type & NLA_TYPE_MASK) == IFLA_MTU) {read_can_attribute(attr, result.mtu);}
    if ((attr->rta_type & NLA_TYPE_MASK) != IFLA_LINKINFO) {continue;}
    int nested = RTA_PAYLOAD(attr);
    for (auto * item = static_cast<rtattr *>(RTA_DATA(attr)); RTA_OK(item, nested); item = RTA_NEXT(item, nested)) {
      if ((item->rta_type & NLA_TYPE_MASK) == IFLA_INFO_KIND) {
        const auto * name = static_cast<const char *>(RTA_DATA(item));
        result.kind.assign(name, strnlen(name, RTA_PAYLOAD(item)));
      }
      if ((item->rta_type & NLA_TYPE_MASK) != IFLA_INFO_DATA) {continue;}
      int data_length = RTA_PAYLOAD(item);
      for (auto * data = static_cast<rtattr *>(RTA_DATA(item)); RTA_OK(data, data_length);
        data = RTA_NEXT(data, data_length))
      {
        switch (data->rta_type & NLA_TYPE_MASK) {
          case IFLA_CAN_STATE: read_can_attribute(data, result.state); break;
          case IFLA_CAN_RESTART_MS: read_can_attribute(data, result.restart_ms); break;
          case IFLA_CAN_BITTIMING: {
            can_bittiming timing{};
            if (read_can_attribute(data, timing)) {result.bitrate = timing.bitrate; result.sample_point = timing.sample_point;}
            break;
          }
          case IFLA_CAN_CTRLMODE: {
            can_ctrlmode mode{};
            if (read_can_attribute(data, mode)) {result.ctrlmode = mode.flags;}
            break;
          }
          case IFLA_CAN_BERR_COUNTER: {
            can_berr_counter counters{};
            result.counters_valid = read_can_attribute(data, counters);
            result.tx_errors = counters.txerr; result.rx_errors = counters.rxerr;
            break;
          }
          default: break;
        }
      }
    }
  }
  return result;
}

// Read-only RTM_GETLINK: catches a bus-off that preceded subscription or whose error
// notification was dropped. Never configures/restarts an interface or transmits CAN.
inline CanLinkStatus read_can_link(const std::string & interface)
{
  const unsigned index = if_nametoindex(interface.c_str());
  if (!index) {throw std::runtime_error("CAN interface not found: " + interface);}
  ScopedFd fd(::socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE));
  if (fd.get() < 0) {throw std::runtime_error("CAN status socket unavailable");}
  const timeval timeout{0, 50000};
  if (setsockopt(fd.get(), SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) < 0) {
    throw std::runtime_error("CAN status timeout unavailable");
  }
  struct {nlmsghdr header; ifinfomsg link;} request{};
  request.header.nlmsg_len = NLMSG_LENGTH(sizeof(ifinfomsg));
  request.header.nlmsg_type = RTM_GETLINK;
  request.header.nlmsg_flags = NLM_F_REQUEST;
  request.header.nlmsg_seq = 1;
  request.link.ifi_family = AF_UNSPEC;
  request.link.ifi_index = static_cast<int>(index);
  sockaddr_nl kernel{}; kernel.nl_family = AF_NETLINK;
  if (sendto(fd.get(), &request, request.header.nlmsg_len, 0,
    reinterpret_cast<sockaddr *>(&kernel), sizeof(kernel)) < 0)
  {throw std::runtime_error("CAN status request: " + std::string(std::strerror(errno)));}
  alignas(nlmsghdr) char buffer[16384]{};
  iovec io{buffer, sizeof(buffer)};
  sockaddr_nl source{};
  msghdr packet{};
  packet.msg_name = &source; packet.msg_namelen = sizeof(source);
  packet.msg_iov = &io; packet.msg_iovlen = 1;
  const auto received = recvmsg(fd.get(), &packet, 0);
  if (received < 0) {throw std::runtime_error("CAN status receive: " + std::string(std::strerror(errno)));}
  if (source.nl_pid != 0 || (packet.msg_flags & MSG_TRUNC)) {throw std::runtime_error("invalid CAN status sender/length");}
  int length = static_cast<int>(received);
  for (auto * header = reinterpret_cast<nlmsghdr *>(buffer); NLMSG_OK(header, length);
    header = NLMSG_NEXT(header, length))
  {
    if (header->nlmsg_seq != 1) {continue;}
    if (header->nlmsg_type == RTM_NEWLINK && header->nlmsg_len >= NLMSG_LENGTH(sizeof(ifinfomsg)) &&
      static_cast<ifinfomsg *>(NLMSG_DATA(header))->ifi_index == static_cast<int>(index))
    {return parse_can_link(header);}
  }
  throw std::runtime_error("CAN status response missing interface");
}

inline std::string c8_link_problem(const CanLinkStatus & link)
{
  if (link.kind != "can" || link.mtu != CAN_MTU || link.bitrate != 250000 || link.restart_ms != 0 ||
    !(link.ctrlmode & CAN_CTRLMODE_BERR_REPORTING) ||
    (link.ctrlmode & (CAN_CTRLMODE_LOOPBACK | CAN_CTRLMODE_LISTENONLY | CAN_CTRLMODE_FD |
    CAN_CTRLMODE_ONE_SHOT | CAN_CTRLMODE_PRESUME_ACK | CAN_CTRLMODE_FD_NON_ISO)))
  {return "CAN_configuration_mismatch";}
  if (link.state == CAN_STATE_BUS_OFF) {return "CAN_bus_off";}
  if (!link.up || link.state >= CAN_STATE_STOPPED) {return "CAN_interface_unavailable";}
  if (link.state == CAN_STATE_ERROR_PASSIVE) {return "CAN_error_passive";}
  return {};
}
}  // namespace pkg_can_transceiver_cpp
