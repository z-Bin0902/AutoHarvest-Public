#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "heartbeat.hpp"

using pkg_can_transceiver_cpp::is_counted_rx_frame;
using pkg_can_transceiver_cpp::make_heartbeat_frame;

TEST(Heartbeat, ExtendedFrameEvenWithSmallIdentifier)
{
  const auto frame = make_heartbeat_frame(0x123, 0);
  EXPECT_EQ(frame.can_id, CAN_EFF_FLAG | 0x123U);
  EXPECT_EQ(frame.can_dlc, 8U);
  for (const auto byte : frame.data) {
    EXPECT_EQ(byte, 0U);
  }
}

TEST(Heartbeat, LittleEndianCarryAcrossBytes)
{
  const auto one = make_heartbeat_frame(0x123, 1);
  EXPECT_EQ(one.data[0], 1U);
  EXPECT_EQ(one.data[1], 0U);
  const auto frame = make_heartbeat_frame(0x123, 256);
  const std::array<uint8_t, 8> expected{0, 1, 0, 0, 0, 0, 0, 0};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(frame.data[i], expected[i]);
  }
}

TEST(Heartbeat, FullWidthPayloadAndIdentifier)
{
  const auto frame = make_heartbeat_frame(CAN_EFF_MASK, UINT64_C(0x0123456789ABCDEF));
  EXPECT_EQ(frame.can_id, CAN_EFF_FLAG | CAN_EFF_MASK);
  const std::array<uint8_t, 8> expected{0xEF, 0xCD, 0xAB, 0x89, 0x67, 0x45, 0x23, 0x01};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(frame.data[i], expected[i]);
  }
  const auto maximum = make_heartbeat_frame(0, std::numeric_limits<uint64_t>::max());
  for (const auto byte : maximum.data) {
    EXPECT_EQ(byte, 0xFFU);
  }
}

TEST(Heartbeat, RejectsIdentifiersContainingFlagBits)
{
  EXPECT_THROW(make_heartbeat_frame(CAN_EFF_MASK + 1U, 0), std::invalid_argument);
  EXPECT_THROW(make_heartbeat_frame(CAN_EFF_FLAG | 0x123U, 0), std::invalid_argument);
}

TEST(Heartbeat, CountsExtendedDataButNotStandardRemoteOrErrorFrames)
{
  can_frame frame{};
  frame.can_id = CAN_EFF_FLAG | 0x123U;
  frame.can_dlc = 8;
  EXPECT_TRUE(is_counted_rx_frame(frame, 0));
  frame.can_dlc = 0;
  EXPECT_TRUE(is_counted_rx_frame(frame, 0));
  frame.can_id = 0x123;
  EXPECT_FALSE(is_counted_rx_frame(frame, 0));
  frame.can_id = CAN_EFF_FLAG | CAN_RTR_FLAG | 0x123U;
  EXPECT_FALSE(is_counted_rx_frame(frame, 0));
  frame.can_id = CAN_EFF_FLAG | CAN_ERR_FLAG | 0x123U;
  EXPECT_FALSE(is_counted_rx_frame(frame, 0));
  frame.can_id = CAN_EFF_FLAG | 0x123U;
  frame.can_dlc = 9;
  EXPECT_FALSE(is_counted_rx_frame(frame, 0));
}

TEST(Heartbeat, ExcludesOwnEchoWithoutExcludingOtherSendersWithSameIdentifier)
{
  const auto frame = make_heartbeat_frame(0x123, 100);
  EXPECT_TRUE(is_counted_rx_frame(frame, 0));
  EXPECT_TRUE(is_counted_rx_frame(frame, MSG_DONTROUTE));
  EXPECT_FALSE(is_counted_rx_frame(frame, MSG_CONFIRM));
  EXPECT_FALSE(is_counted_rx_frame(frame, MSG_DONTROUTE | MSG_CONFIRM));
}
