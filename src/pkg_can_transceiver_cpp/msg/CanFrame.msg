# Kernel receive time (SO_TIMESTAMPNS / CLOCK_REALTIME), not ROS callback or bag time.
# frame_id contains the SocketCAN interface. TX ignores this header.
std_msgs/Header header

# 11-bit standard ID or 29-bit extended ID, without SocketCAN flag bits.
uint32 id
bool is_rtr
bool is_extended
bool is_error
uint8 dlc
uint8[8] data
