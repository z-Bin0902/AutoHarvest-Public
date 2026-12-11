#include <array>
#include <vector>
#include <sys/wait.h>
#include "gtest/gtest.h"
#include "pkg_can_transceiver_cpp/socketcan_support.hpp"
using namespace pkg_can_transceiver_cpp;

TEST(CanTxOwner, RejectsCompetingSenderAndReleasesOnExit)
{
  const auto name = "test" + std::to_string(getpid());
  CanTxOwner second;
  {
    CanTxOwner first;
    first.claim(name);
    EXPECT_THROW(second.claim(name), std::runtime_error);
    const auto pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      try {CanTxOwner other; other.claim(name); _exit(1);}
      catch (const std::runtime_error &) {_exit(0);}
    }
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    CanTxOwner different_bus;
    EXPECT_NO_THROW(different_bus.claim(name + "b"));
  }
  EXPECT_NO_THROW(second.claim(name));
  second.release();
  CanTxOwner third;
  EXPECT_NO_THROW(third.claim(name));
}

namespace
{
std::vector<uint8_t> attr(uint16_t type, const void * data, size_t size)
{
  std::vector<uint8_t> out(RTA_ALIGN(RTA_LENGTH(size)), 0);
  rtattr header{}; header.rta_type = type; header.rta_len = RTA_LENGTH(size);
  std::memcpy(out.data(), &header, sizeof(header));
  std::memcpy(out.data() + RTA_LENGTH(0), data, size);
  return out;
}
template<typename T> std::vector<uint8_t> attr(uint16_t type, const T & value)
{return attr(type, &value, sizeof(value));}
void append(std::vector<uint8_t> & out, const std::vector<uint8_t> & value)
{out.insert(out.end(), value.begin(), value.end());}
CanLinkStatus ready()
{
  CanLinkStatus link; link.up = true; link.kind = "can"; link.mtu = CAN_MTU;
  link.bitrate = 250000; link.restart_ms = 0; link.state = CAN_STATE_ERROR_ACTIVE;
  link.ctrlmode = CAN_CTRLMODE_BERR_REPORTING;
  return link;
}
}

TEST(CanLink, ParsesActualNetlinkLayoutWithNestedFlags)
{
  can_bittiming timing{}; timing.bitrate = 250000; timing.sample_point = 875;
  can_ctrlmode mode{}; mode.flags = CAN_CTRLMODE_BERR_REPORTING;
  can_berr_counter counts{251, 127};
  std::vector<uint8_t> data;
  append(data, attr(IFLA_CAN_BITTIMING, timing));
  append(data, attr(IFLA_CAN_CTRLMODE, mode));
  append(data, attr(IFLA_CAN_RESTART_MS, uint32_t{0}));
  append(data, attr(IFLA_CAN_STATE, uint32_t{CAN_STATE_BUS_OFF}));
  append(data, attr(IFLA_CAN_BERR_COUNTER, counts));
  std::vector<uint8_t> info = attr(IFLA_INFO_KIND, "can", 4);
  append(info, attr(IFLA_INFO_DATA | NLA_F_NESTED, data.data(), data.size()));
  std::vector<uint8_t> attrs = attr(IFLA_MTU, uint32_t{CAN_MTU});
  append(attrs, attr(IFLA_LINKINFO | NLA_F_NESTED, info.data(), info.size()));
  alignas(nlmsghdr) std::array<uint8_t, 2048> packet{};
  auto * header = reinterpret_cast<nlmsghdr *>(packet.data());
  header->nlmsg_type = RTM_NEWLINK;
  header->nlmsg_len = NLMSG_LENGTH(sizeof(ifinfomsg)) + attrs.size();
  static_cast<ifinfomsg *>(NLMSG_DATA(header))->ifi_flags = IFF_UP;
  std::memcpy(packet.data() + NLMSG_LENGTH(sizeof(ifinfomsg)), attrs.data(), attrs.size());
  const auto link = parse_can_link(header);
  EXPECT_TRUE(link.up); EXPECT_EQ(link.kind, "can"); EXPECT_EQ(link.mtu, CAN_MTU);
  EXPECT_EQ(link.bitrate, 250000U); EXPECT_EQ(link.sample_point, 875U);
  EXPECT_EQ(link.restart_ms, 0U); EXPECT_EQ(link.ctrlmode, CAN_CTRLMODE_BERR_REPORTING);
  EXPECT_TRUE(link.counters_valid); EXPECT_EQ(link.tx_errors, 251); EXPECT_EQ(link.rx_errors, 127);
  EXPECT_EQ(c8_link_problem(link), "CAN_bus_off");
  header->nlmsg_len = sizeof(nlmsghdr);
  EXPECT_THROW(parse_can_link(header), std::runtime_error);
}

TEST(CanLink, RejectsBadConfigurationAndUnavailableController)
{
  EXPECT_TRUE(c8_link_problem(ready()).empty());
  auto link = ready(); link.state = CAN_STATE_ERROR_WARNING;
  EXPECT_TRUE(c8_link_problem(link).empty());
  for (const auto mode : {CAN_CTRLMODE_LOOPBACK, CAN_CTRLMODE_LISTENONLY, CAN_CTRLMODE_FD,
    CAN_CTRLMODE_ONE_SHOT, CAN_CTRLMODE_PRESUME_ACK, CAN_CTRLMODE_FD_NON_ISO})
  {
    link = ready(); link.ctrlmode |= mode;
    EXPECT_EQ(c8_link_problem(link), "CAN_configuration_mismatch");
  }
  link = ready(); link.bitrate = 500000;
  EXPECT_EQ(c8_link_problem(link), "CAN_configuration_mismatch");
  link = ready(); link.restart_ms = 100;
  EXPECT_EQ(c8_link_problem(link), "CAN_configuration_mismatch");
  link = ready(); link.ctrlmode = 0;
  EXPECT_EQ(c8_link_problem(link), "CAN_configuration_mismatch");
  link = ready(); link.up = false;
  EXPECT_EQ(c8_link_problem(link), "CAN_interface_unavailable");
  for (const auto state : {CAN_STATE_STOPPED, CAN_STATE_SLEEPING, CAN_STATE_MAX}) {
    link = ready(); link.state = state;
    EXPECT_EQ(c8_link_problem(link), "CAN_interface_unavailable");
  }
  link = ready(); link.state = CAN_STATE_ERROR_PASSIVE;
  EXPECT_EQ(c8_link_problem(link), "CAN_error_passive");
}

TEST(CanLink, ReadsKernelWithoutConfiguringOrSendingCan)
{
  const auto link = read_can_link("lo");
  EXPECT_GT(link.mtu, 0U);
  EXPECT_NE(link.kind, "can");
  EXPECT_EQ(c8_link_problem(link), "CAN_configuration_mismatch");
  EXPECT_THROW(read_can_link("no_such_can"), std::runtime_error);
}
