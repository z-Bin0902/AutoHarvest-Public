#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autohar_c8
{
constexpr uint32_t WALK_CMD = 0x18FF0360;
constexpr uint32_t STEER_CMD = 0x18FF0160;
constexpr uint32_t WALK_STATUS = 0x18FF0064;
constexpr uint32_t CONTROL_STATUS = 0x18FF0164;
constexpr uint32_t DRIVE_STATUS = 0x18FF0364;
constexpr uint32_t REMOTE_RX_DIAG = 0x18FF0764;  // chaofei_58: what C8 accepted; diagnostics only
// chaofei_58 0360 Byte4: 00 hands C8 to the local lever (a neutral 00 frame also clears its remote stop latch);
// 01 is reserved and latches a stop once C8 is automatic; 02..FF must change every frame (heartbeat, FF -> 02).
constexpr uint8_t MODE_MANUAL = 0x00;
constexpr uint8_t STEER_REMOTE = 0x01;  // 0160 Byte7: chaofei_56+ accept remote steering only with 01

inline bool fresh_source_stamp(int64_t stamp, int64_t now, int64_t previous,
  int64_t activated, double timeout)
{
  return stamp > 0 && stamp > previous && stamp > activated &&
         stamp <= now + 50000000 && now - stamp <= static_cast<int64_t>(timeout * 1e9);
}

struct Frame
{
  uint32_t id{0};
  std::array<uint8_t, 8> data{};
};

inline uint16_t u16(const std::array<uint8_t, 8> & data, size_t offset)
{
  return static_cast<uint16_t>(data[offset] | (uint16_t(data[offset + 1]) << 8));
}
inline void put_u16(std::array<uint8_t, 8> & data, size_t offset, uint16_t value)
{
  data[offset] = value & 0xff;
  data[offset + 1] = (value >> 8) & 0xff;
}

struct SpeedMap
{
  // Example only, NOT a measured speed calibration. Physical operation requires explicit opt-in.
  std::vector<double> speeds{0.0, 2.5};
  std::vector<double> requests{0.0, 1000.0};
  bool fixed_request{false};  // Field keyboard: all travel above the deadband uses the approved endpoint.
  void validate() const
  {
    if (speeds.size() < 2 || speeds.size() != requests.size() ||
      speeds.front() != 0.0 || requests.front() != 0.0)
    {
      throw std::invalid_argument("speed maps must start at (0,0) and contain >=2 pairs");
    }
    for (size_t i = 0; i < speeds.size(); ++i) {
      if (!std::isfinite(speeds[i]) || !std::isfinite(requests[i]) || speeds[i] < 0 ||
        requests[i] < 0 || requests[i] > 1000 ||
        (i && (speeds[i] <= speeds[i - 1] || requests[i] <= requests[i - 1])))
      {
        throw std::invalid_argument("speed maps must be finite, increasing, requests in 0..1000");
      }
    }
  }
  uint16_t lookup(double speed) const
  {
    if (fixed_request && speed > 0.0) {return static_cast<uint16_t>(requests.back());}
    speed = std::clamp(speed, 0.0, speeds.back());
    for (size_t i = 1; i < speeds.size(); ++i) {
      if (speed <= speeds[i]) {
        const double value = requests[i - 1] + (speed - speeds[i - 1]) *
          (requests[i] - requests[i - 1]) / (speeds[i] - speeds[i - 1]);
        return static_cast<uint16_t>(std::clamp(std::lround(value), 0L, 1000L));
      }
    }
    return static_cast<uint16_t>(requests.back());
  }
};

// Field measurement (2026-11-03): request 450 = 0.5 m/s. The machine must not travel faster than 0.6 m/s, so
// every travel request is computed from at most 0.6 m/s whatever the upper layer asks (the planner caps too).
constexpr double MAX_TRAVEL_SPEED_MPS = 0.6;
constexpr double MEASURED_REQUEST_PER_MPS = 900.0;

// The approved autonomy profile: linear through the origin at the measured ratio (1 %), ending at <= 0.6 m/s.
inline bool measured_linear_map(const SpeedMap & map)
{
  return map.speeds.size() == 2 && map.requests.size() == 2 && map.speeds[1] <= MAX_TRAVEL_SPEED_MPS + 1e-9 &&
         std::abs(map.requests[1] / map.speeds[1] - MEASURED_REQUEST_PER_MPS) <= .01 * MEASURED_REQUEST_PER_MPS &&
         !map.fixed_request;
}

struct Config
{
  double gauge{1.68};
  double min_radius{3.0};
  double linear_deadband{0.01};
  double angular_deadband{0.01};
  double command_timeout{0.25};
  double feedback_timeout{0.5};
  double stop_rpm{0.0};
  int reverse_steering_sign{-1};
  double request_ramp_per_s{0.0};  // >0: a new travel request rises at most this fast; 0 = immediate
  SpeedMap forward, reverse;
  void validate() const
  {
    if (!std::isfinite(gauge) || gauge <= 0 || !std::isfinite(min_radius) || min_radius <= 0 ||
      !std::isfinite(linear_deadband) || linear_deadband < 0 ||
      !std::isfinite(angular_deadband) || angular_deadband < 0 ||
      !std::isfinite(command_timeout) || command_timeout <= 0 || command_timeout >= .5 ||
      !std::isfinite(feedback_timeout) || feedback_timeout <= 0 || feedback_timeout > .5 ||
      !std::isfinite(stop_rpm) || stop_rpm < 0 ||
      !std::isfinite(request_ramp_per_s) || request_ramp_per_s < 0 ||
      (reverse_steering_sign != -1 && reverse_steering_sign != 1))
    {
      throw std::invalid_argument("invalid C8 geometry, thresholds, timeout, ramp or steering sign");
    }
    forward.validate();
    reverse.validate();
  }
};

struct Motion
{
  double linear{0}, angular{0};
  uint16_t forward{0}, reverse{0};
  uint8_t steer{0};
  bool valid{true};
};

inline Motion map_tracks(double left, double right, const Config & cfg)
{
  Motion result;
  if (!std::isfinite(left) || !std::isfinite(right)) {
    result.valid = false;
    return result;
  }
  result.linear = left * .5 + right * .5;
  result.angular = (right - left) / cfg.gauge;
  if (!std::isfinite(result.linear) || !std::isfinite(result.angular) ||
    std::abs(result.angular) > std::abs(result.linear) / cfg.min_radius + 1e-9 ||
    (std::abs(result.linear) <= cfg.linear_deadband &&
    std::abs(result.angular) > cfg.angular_deadband))
  {
    result.valid = false;  // No pivot turns or fabricated yaw-rate control.
    return result;
  }
  if (std::abs(result.linear) <= cfg.linear_deadband) {return result;}
  const double speed = std::min(std::abs(result.linear), MAX_TRAVEL_SPEED_MPS);
  if (result.linear > 0) {result.forward = cfg.forward.lookup(speed);}
  else {result.reverse = cfg.reverse.lookup(speed);}
  // chaofei_54 ignores iDiffRatio: send direction only, never claim continuous yaw control.
  const double direction = result.angular * (result.linear < 0 ? cfg.reverse_steering_sign : 1);
  if (std::abs(direction) > cfg.angular_deadband) {
    result.steer = direction > 0 ? 0x01 : 0x10;
  }
  return result;
}

inline std::array<Frame, 2> encode(const Motion & motion, uint8_t mode, uint8_t header)
{
  Frame walk{WALK_CMD, {}}, steer{STEER_CMD, {}};
  if (motion.valid) {
    put_u16(walk.data, 0, motion.forward);
    put_u16(walk.data, 2, motion.reverse);
    steer.data[0] = motion.steer;
  }
  walk.data[4] = mode;
  walk.data[5] = header;  // Auto mode must hold the fresh measured header height, not send zero.
  // Walk Byte6/7 and the steering ratio stay zero: no implement/engine commands, no remote e-stop.
  if (mode >= 2) {steer.data[7] = STEER_REMOTE;}
  return {walk, steer};
}

struct Feedback
{
  double walk_time{-1}, control_time{-1}, drive_time{-1}, heartbeat_time{-1};
  int last_heartbeat{-1};
  bool heartbeat_progressed{false};
  uint8_t header{0}, run_state{0}, fault{0}, output_flags{0};
  // 0164 Byte5 when bit7 is set (chaofei_56+, else 0): 01 heartbeat valid, 02 armed, 04 stop latch,
  // 08 remote e-stop latch, 10 travel valid, 20 steering valid, 40 automatic selected.
  uint8_t remote_flags{0};
  int rx_count{-1};  // 0764 (chaofei_58): C8's count of accepted 0360 frames and the last mode byte it read
  uint8_t rx_mode{0};
  bool estop{false}, automatic{false};
  uint16_t drive_rpm{0};
  void accept(const Frame & frame, double now)
  {
    if (frame.id == WALK_STATUS) {
      if (frame.data[5] > 100) {return;}
      header = frame.data[5];
      estop = (frame.data[6] & 0x10) != 0;
      automatic = (frame.data[6] & 0x40) != 0;
      walk_time = now;
    } else if (frame.id == CONTROL_STATUS) {
      run_state = frame.data[0] & 0x0f;
      fault = frame.data[0] >> 4;
      if (last_heartbeat >= 0 && last_heartbeat != frame.data[1]) {
        heartbeat_progressed = true;
        heartbeat_time = now;
      }
      last_heartbeat = frame.data[1];
      remote_flags = (frame.data[5] & 0x80) ? frame.data[5] : 0;
      control_time = now;
    } else if (frame.id == DRIVE_STATUS) {
      drive_rpm = u16(frame.data, 0);
      output_flags = frame.data[7];
      drive_time = now;
    } else if (frame.id == REMOTE_RX_DIAG && frame.data[0] == 0x58) {
      rx_count = frame.data[1];
      rx_mode = frame.data[5];
    }
  }
  bool stop_latched() const {return remote_flags & 0x0c;}
  bool remote_selected() const {return remote_flags & 0x40;}
  bool fresh(double now, double timeout) const
  {
    for (double stamp : {walk_time, control_time, drive_time, heartbeat_time}) {
      if (stamp < 0 || now < stamp || now - stamp > timeout) {return false;}
    }
    return heartbeat_progressed;
  }
  bool healthy() const
  {
    // More conservative than C8: don't arm with an output alarm or invalid header position.
    return !estop && fault == 0 && run_state <= 2 && (output_flags & 0x01) &&
           (output_flags & 0x3e) == 0;
  }
};

class Session
{
public:
  explicit Session(Config cfg) : config(std::move(cfg)) {config.validate();}
  Config config;
  Feedback feedback;
  bool armed{false};
  bool hold{false};  // stopped, but C8 kept in automatic by a zero-motion heartbeat until release()
  std::string reason{"disarmed"};
  Motion requested;

  void stop(const std::string & why)
  {
    // chaofei_58 latches a stop on anything but a changing heartbeat once automatic, and stays automatic
    // until an explicit 00: a stop after C8 acknowledged automatic keeps it there at zero motion instead
    // of handing travel to a lever that may not be centred. Re-enabling resumes without a new takeover.
    if (armed && auto_seen_) {hold = true;}
    armed = false;
    reason = why;
  }
  void release(const std::string & why)
  {
    // Neutral 00 frames from the next tick on: C8 goes back to the local lever and clears its stop latch.
    armed = hold = false;
    reason = why;
  }
  void forget_command()
  {
    requested = Motion{};
    command_time_ = -1;
    auto_seen_ = false;
    ramp_direction_ = 0;
    ramp_value_ = 0;
    // Keep last_sequence_: repeating a pre-fault reference is never a new command.
  }
  void command(double left, double right, double sequence, double now)
  {
    if (!std::isfinite(sequence) || sequence < 1 || std::floor(sequence) != sequence ||
      sequence > 9007199254740991.0)
    {
      command_time_ = -1;
      if (armed) {stop("command_missing_or_invalid");}
      return;
    }
    if (sequence <= last_sequence_) {return;}  // write() repeating a reference is NOT a new command.
    last_sequence_ = sequence;
    requested = map_tracks(left, right, config);
    command_time_ = now;
    if (!requested.valid) {stop("unsupported_track_command");}
  }
  bool command_fresh(double now) const
  {
    return command_time_ >= 0 && now >= command_time_ &&
           now - command_time_ <= config.command_timeout && requested.valid;
  }
  bool enable(double now)
  {
    if (feedback.fresh(now, config.feedback_timeout) && feedback.stop_latched()) {
      // Only a neutral 00 clears the latch; C8 then needs its safety recovery delay before a new enable.
      release("c8_stop_latch_released_to_manual_enable_again");
    } else if (!feedback.fresh(now, config.feedback_timeout) || !feedback.healthy()) {
      stop("feedback_not_ready");
    } else if (!command_fresh(now) || std::abs(requested.linear) > config.linear_deadband ||
      std::abs(requested.angular) > config.angular_deadband || feedback.drive_rpm > config.stop_rpm)
    {
      stop("fresh_zero_command_and_stopped_feedback_required");
    } else {
      armed = true;
      reason = "armed";
      last_direction_ = 0;
      enable_time_ = now;
      auto_seen_ = false;
    }
    return armed;
  }
  std::array<Frame, 2> tick(double now)
  {
    if (armed && !command_fresh(now)) {stop("command_timeout");}
    if (armed && !feedback.fresh(now, config.feedback_timeout)) {stop("feedback_timeout");}
    if (armed && feedback.stop_latched()) {stop("c8_remote_stop_latched");}
    if (armed && !feedback.healthy()) {stop("c8_fault");}
    if (armed && feedback.automatic) {auto_seen_ = true;}
    if (armed && ((auto_seen_ && !feedback.automatic) ||
      (!auto_seen_ && now - enable_time_ > 1.0))) {stop("auto_mode_not_acknowledged");}
    if (armed) {
      const int direction = requested.forward ? 1 : requested.reverse ? -1 : 0;
      if (direction && last_direction_ && direction != last_direction_) {
        stop("direction_change_requires_stop_and_reenable");
      }
      if (direction) {last_direction_ = direction;}
    }
    if (!armed) {
      ramp_direction_ = 0;
      // Never 01 (chaofei_58 reserved; latches a stop when automatic). Before the first takeover and after
      // release, 00 leaves C8 on the local lever. A zero request is not a physical e-stop either way.
      return encode(Motion{}, hold ? next_heartbeat() : MODE_MANUAL, feedback.header);
    }
    // Send zero motion while requesting auto, until C8 explicitly acknowledges auto mode.
    return encode(ramp(auto_seen_ ? requested : Motion{}, now), next_heartbeat(), feedback.header);
  }
private:
  Motion ramp(Motion motion, double now)
  {
    // A new travel request rises at request_ramp_per_s (keyboard: 450 within 1.0 s); stopping and any
    // reduction are immediate.
    if (config.request_ramp_per_s <= 0) {return motion;}
    const int direction = motion.forward ? 1 : motion.reverse ? -1 : 0;
    if (!direction || direction != ramp_direction_) {
      ramp_value_ = 0;
    } else {
      ramp_value_ += config.request_ramp_per_s * std::max(0., now - ramp_time_);
    }
    ramp_direction_ = direction;
    ramp_time_ = now;
    ramp_value_ = std::min<double>(ramp_value_, direction > 0 ? motion.forward : motion.reverse);
    const auto value = static_cast<uint16_t>(std::lround(ramp_value_));
    if (direction > 0) {motion.forward = value;} else if (direction < 0) {motion.reverse = value;}
    return motion;
  }
  uint8_t next_heartbeat()
  {
    const uint8_t value = heartbeat_;
    heartbeat_ = heartbeat_ == 255 ? 2 : heartbeat_ + 1;
    return value;
  }
  double last_sequence_{0}, command_time_{-1};
  uint8_t heartbeat_{2};
  int last_direction_{0};
  double enable_time_{0};
  bool auto_seen_{false};
  int ramp_direction_{0};
  double ramp_value_{0}, ramp_time_{0};
};
}  // namespace autohar_c8
