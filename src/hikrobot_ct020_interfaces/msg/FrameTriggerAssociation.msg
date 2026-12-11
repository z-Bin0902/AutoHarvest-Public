uint8 STATUS_MATCHED=0
uint8 STATUS_FRAME_WITHOUT_TRIGGER=1
uint8 STATUS_TRIGGER_TIMEOUT=2
uint8 STATUS_RECEIVE_BEFORE_TRIGGER=3
uint8 STATUS_BAD_BUFFER=4
uint8 STATUS_AMBIGUOUS=5
uint8 STATUS_FRAME_ID_INVALID=6
uint8 STATUS_FRAME_ID_DISCONTINUITY=7
uint8 STATUS_LATE_TRIGGER=8
uint8 STATUS_SOURCE_REJECTED=9
uint8 STATUS_SESSION_CONFLICT=10
uint8 STATUS_TRIGGER_TIME_INVALID=11
uint8 STATUS_RELEASE_FAILED=12

uint8 STATE_UNLOCKED=0
uint8 STATE_LOCKED=1
uint8 STATE_DESYNC=2
uint8 STATE_RESYNC=3

# For every causally matched frame (including invalid realtime/release fault),
# header.stamp is the trigger edge time. For an unmatched frame or expired
# trigger, it is the buffer-pop/expiry report time. header_rewritten says only
# whether the separately published sensor_msgs/Image used the trigger stamp.
std_msgs/Header header

uint8 status
bool matched
bool header_rewritten
uint8 association_state
bool source_valid
bool trigger_time_valid
bool trigger_release_succeeded
bool frame_id_valid
bool frame_id_contiguous
string trigger_session_id
uint64 acquisition_epoch
uint64 trigger_sequence
uint64 camera_frame_id
builtin_interfaces/Time trigger_stamp
# Adjacent CLOCK_REALTIME sample taken while the completed Aravis buffer is
# popped/decided; it is deliberately not Aravis' leader-packet timestamp.
builtin_interfaces/Time receive_stamp
uint64 trigger_monotonic_ns
uint64 receive_monotonic_ns
uint64 decision_monotonic_ns
int64 receive_latency_ns
uint32 aravis_buffer_status
string detail
