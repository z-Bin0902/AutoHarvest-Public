# One successfully commanded camera trigger edge.
# header.stamp is sampled from CLOCK_REALTIME immediately after the
# libgpiod active-value request returns. It is a software timestamp for the
# DO3 command completion, not a hardware-captured electrical/exposure time.
# header.frame_id identifies the source.
std_msgs/Header header

# Unique for one trigger-node process; sequence restarts in a new session.
string session_id
uint64 sequence
uint64 schedule_slot

# CLOCK_REALTIME projection of the absolute CLOCK_MONOTONIC deadline.
builtin_interfaces/Time scheduled_stamp
uint64 scheduled_monotonic_ns
uint64 edge_monotonic_ns
int64 schedule_error_ns
# Conservative upper bound from the pre-set MONOTONIC sample through the
# first post-set CLOCK_REALTIME sample and following MONOTONIC sample.
uint64 set_call_duration_ns
uint64 software_timestamp_uncertainty_ns

uint32 pulse_width_us
uint64 observed_pulse_width_ns
string gpio_chip
uint32 gpio_line
uint8 active_value
uint8 idle_value
uint64 missed_schedule_slots
bool release_succeeded
# True only if software confirmed idle before retaining or releasing the line.
bool line_low_confirmed
bool realtime_step_detected
