#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <thread>
#include <netinet/in.h>
#include <unistd.h>

#include "receive_timestamp.hpp"

using pkg_can_transceiver_cpp::kernel_receive_timestamp;

namespace
{
struct TimestampPacket
{
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec))]{};
  msghdr packet{};
  TimestampPacket()
  {
    packet.msg_control = control;
    packet.msg_controllen = sizeof(control);
    auto * header = CMSG_FIRSTHDR(&packet);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_TIMESTAMPNS;
    header->cmsg_len = CMSG_LEN(sizeof(timespec));
  }
  void set(timespec value)
  {
    std::memcpy(CMSG_DATA(CMSG_FIRSTHDR(&packet)), &value, sizeof(value));
  }
};
int64_t nanoseconds(timespec value)
{
  return static_cast<int64_t>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}
struct Socket
{
  int fd{socket(AF_INET, SOCK_DGRAM, 0)};
  ~Socket() {if (fd >= 0) {close(fd);}}
};
}  // namespace

TEST(ReceiveTimestamp, PreservesSecondsAndNanoseconds)
{
  TimestampPacket sample;
  sample.set({1791676800, 123456789});
  auto stamp = kernel_receive_timestamp(sample.packet);
  ASSERT_TRUE(stamp);
  EXPECT_EQ(stamp->tv_sec, 1791676800);
  EXPECT_EQ(stamp->tv_nsec, 123456789);
}

TEST(ReceiveTimestamp, RejectsMissingTruncatedAndMalformedAncillaryData)
{
  msghdr empty{};
  EXPECT_FALSE(kernel_receive_timestamp(empty));
  TimestampPacket sample;
  sample.set({1, 2});
  sample.packet.msg_flags = MSG_CTRUNC;
  EXPECT_FALSE(kernel_receive_timestamp(sample.packet));
  sample.packet.msg_flags = 0;
  auto * header = CMSG_FIRSTHDR(&sample.packet);
  header->cmsg_len = CMSG_LEN(sizeof(timespec)) - 1;
  EXPECT_FALSE(kernel_receive_timestamp(sample.packet));
  header->cmsg_len = sizeof(sample.control) + 1;
  EXPECT_FALSE(kernel_receive_timestamp(sample.packet));
}

TEST(ReceiveTimestamp, RejectsInvalidRosTime)
{
  TimestampPacket sample;
  for (const timespec value : {timespec{-1, 0}, timespec{1, -1},
    timespec{1, 1000000000L}, timespec{2147483648LL, 0}})
  {
    sample.set(value);
    EXPECT_FALSE(kernel_receive_timestamp(sample.packet));
  }
}

TEST(ReceiveTimestamp, KernelArrivalPrecedesDelayedUserspaceRead)
{
  // Local UDP only: exercise the real Linux ancillary timestamp API without CAN traffic.
  Socket receiver;
  ASSERT_GE(receiver.fd, 0);
  int enabled = 1;
  ASSERT_EQ(setsockopt(receiver.fd, SOL_SOCKET, SO_TIMESTAMPNS, &enabled, sizeof(enabled)), 0);
  timeval timeout{1, 0};
  ASSERT_EQ(setsockopt(receiver.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), 0);
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(bind(receiver.fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)), 0);
  socklen_t address_size = sizeof(address);
  ASSERT_EQ(getsockname(receiver.fd, reinterpret_cast<sockaddr *>(&address), &address_size), 0);
  timespec before{}, sent{}, read_time{};
  ASSERT_EQ(clock_gettime(CLOCK_REALTIME, &before), 0);
  char byte = 't';
  ASSERT_EQ(sendto(receiver.fd, &byte, 1, 0, reinterpret_cast<sockaddr *>(&address),
    address_size), 1);
  ASSERT_EQ(clock_gettime(CLOCK_REALTIME, &sent), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  ASSERT_EQ(clock_gettime(CLOCK_REALTIME, &read_time), 0);
  TimestampPacket sample;
  iovec buffer{&byte, 1};
  sample.packet.msg_iov = &buffer;
  sample.packet.msg_iovlen = 1;
  ASSERT_EQ(recvmsg(receiver.fd, &sample.packet, 0), 1);
  const auto stamp = kernel_receive_timestamp(sample.packet);
  ASSERT_TRUE(stamp);
  EXPECT_GE(nanoseconds(*stamp), nanoseconds(before));
  EXPECT_LE(nanoseconds(*stamp), nanoseconds(sent));
  EXPECT_LT(nanoseconds(*stamp), nanoseconds(read_time));
}
