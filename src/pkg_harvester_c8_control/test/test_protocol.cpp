#include <cstdlib>
#include <iostream>
#include <limits>
#include "pkg_harvester_c8_control/protocol.hpp"

using namespace autohar_c8;
int checks = 0;
#define CHECK(condition) do { ++checks; if (!(condition)) { \
  std::cerr << "FAIL line " << __LINE__ << ": " << #condition << '\n'; std::exit(1); } } while (false)

void refresh(Session & session, double time, uint8_t heartbeat, bool automatic = true, uint8_t remote = 0)
{
  Frame walk{WALK_STATUS, {}}, control{CONTROL_STATUS, {}}, drive{DRIVE_STATUS, {}};
  walk.data[5] = 63;
  walk.data[6] = automatic ? 0x40 : 0;
  control.data[0] = (remote & 0x04) ? 4 : 0;  // chaofei_58 reports run state 4 while its stop latch is set
  control.data[1] = heartbeat;
  control.data[5] = remote;
  drive.data[7] = 1;
  session.feedback.accept(walk, time);
  session.feedback.accept(control, time);
  session.feedback.accept(drive, time);
}
Session ready()
{
  Session session(Config{});
  refresh(session, 0, 20);
  refresh(session, .1, 21);
  session.command(0, 0, 1, .1);
  CHECK(session.enable(.1));
  return session;
}

int main()
{
  Config cfg;
  cfg.validate();
  auto motion = map_tracks(.5, .5, cfg);
  CHECK(motion.valid && motion.forward == 200 && motion.reverse == 0 && motion.steer == 0);
  auto frames = encode(motion, 2, 63);
  CHECK(frames[0].id == WALK_CMD && frames[1].id == STEER_CMD);
  CHECK(frames[0].data == (std::array<uint8_t, 8>{200, 0, 0, 0, 2, 63, 0, 0}));
  CHECK(frames[1].data == (std::array<uint8_t, 8>{0, 0, 0, 0, 0, 0, 0, STEER_REMOTE}));
  frames = encode(Motion{}, MODE_MANUAL, 63);  // chaofei_58 neutral release: no remote steering byte
  CHECK(frames[0].data == (std::array<uint8_t, 8>{0, 0, 0, 0, 0, 63, 0, 0}));
  CHECK(frames[1].data == (std::array<uint8_t, 8>{}));
  motion = map_tracks(-.5, -.5, cfg);
  CHECK(motion.valid && motion.reverse == 200 && motion.forward == 0);
  CHECK(map_tracks(.416, .584, cfg).steer == 1);  // v=.5, omega=.1, gauge=1.68
  CHECK(map_tracks(.584, .416, cfg).steer == 0x10);
  CHECK(map_tracks(-.584, -.416, cfg).steer == 0x10);  // reverse steering sign configurable
  cfg.reverse_steering_sign = 1;
  CHECK(map_tracks(-.584, -.416, cfg).steer == 1);
  // Every request is computed from at most 0.6 m/s (C8 travel limit), whatever the map would allow.
  CHECK(map_tracks(10, 10, cfg).forward == 240);
  CHECK(map_tracks(2.5, 2.5, cfg).forward == 240);
  CHECK(map_tracks(.25, .25, cfg).forward == 100);
  CHECK(map_tracks(-2.5, -2.5, cfg).reverse == 240);
  Config field;  // measured map: 450 = 0.5 m/s, linear, ending at 0.6 m/s
  field.forward = SpeedMap{{0, .6}, {0, 540}};
  field.reverse = SpeedMap{{0, .6}, {0, 540}};
  CHECK(measured_linear_map(field.forward) && measured_linear_map(field.reverse));
  CHECK(map_tracks(.5, .5, field).forward == 450);
  CHECK(map_tracks(.8, .8, field).forward == 540 && map_tracks(-.8, -.8, field).reverse == 540);
  CHECK(!measured_linear_map(SpeedMap{{0, 2.5}, {0, 1000}}));  // example map, wrong ratio
  CHECK(!measured_linear_map(SpeedMap{{0, .8}, {0, 720}}));    // right ratio, above 0.6 m/s
  CHECK(!measured_linear_map(SpeedMap{{0, .2, .6}, {0, 180, 540}}));
  SpeedMap fixed{{0, .6}, {0, 540}};
  fixed.fixed_request = true;
  CHECK(!measured_linear_map(fixed));
  CHECK(!map_tracks(-1, 1, cfg).valid);
  CHECK(!map_tracks(0, 1, cfg).valid);
  CHECK(!map_tracks(std::numeric_limits<double>::quiet_NaN(), 0, cfg).valid);
  CHECK(!map_tracks(std::numeric_limits<double>::infinity(), 0, cfg).valid);
  CHECK(!map_tracks(-1e308, 1e308, cfg).valid);
  CHECK(map_tracks(.005, .005, cfg).forward == 0);
  SpeedMap measured{{0, .2, .8}, {0, 100, 900}};
  measured.validate();
  CHECK(measured.lookup(.5) == 500);
  CHECK(measured.lookup(2) == 900);
  bool rejected = false;
  try {SpeedMap{{0, 0}, {0, 10}}.validate();} catch (const std::invalid_argument &) {rejected = true;}
  CHECK(rejected);
  rejected = false;
  try {Config invalid; invalid.gauge = 0; invalid.validate();}
  catch (const std::invalid_argument &) {rejected = true;}
  CHECK(rejected);

  // Before any takeover C8 is left on its lever: 00, never the chaofei_58-reserved 01.
  auto session = Session(Config{});
  refresh(session, 0, 20, false);
  frames = session.tick(0);
  CHECK(frames[0].data[4] == MODE_MANUAL && u16(frames[0].data, 0) == 0 && frames[1].data[7] == 0);

  // Header hold, heartbeat rollover, and repeated command write must not refresh its lease.
  session = ready();
  session.command(.5, .5, 2, .11);
  frames = session.tick(.11);
  CHECK(frames[0].data[4] == 2 && frames[0].data[5] == 63 && u16(frames[0].data, 0) == 200);
  CHECK(frames[0].data[6] == 0 && frames[0].data[7] == 0 && frames[1].data[7] == STEER_REMOTE);
  session.command(.5, .5, 2, .36);
  frames = session.tick(.37);
  CHECK(!session.armed && session.reason == "command_timeout");
  // Stopped after C8 acknowledged automatic: keep it automatic at zero with a changing heartbeat.
  CHECK(session.hold && frames[0].data[4] == 3 && u16(frames[0].data, 0) == 0 && frames[1].data[0] == 0);
  CHECK(session.tick(.38)[0].data[4] == 4);
  session.command(.5, .5, 3, .38);
  CHECK(!session.armed);  // Fresh traffic must not silently re-arm.
  CHECK(u16(session.tick(.385)[0].data, 0) == 0);
  CHECK(!session.enable(.38));  // Cannot enable with nonzero command.
  session.command(0, 0, 4, .39);
  CHECK(session.enable(.39));
  session.release("deactivated");
  frames = session.tick(.4);
  CHECK(!session.hold && frames[0].data[4] == MODE_MANUAL && frames[1].data[7] == 0);

  session = ready();
  session.command(.5, .5, 2, .11);
  session.tick(.11);
  session.command(0, 0, 3, .12);
  session.tick(.12);
  session.command(-.5, -.5, 4, .13);
  frames = session.tick(.13);
  CHECK(session.hold && frames[0].data[4] >= 2 && u16(frames[0].data, 0) == 0 && u16(frames[0].data, 2) == 0);
  CHECK(session.reason == "direction_change_requires_stop_and_reenable");
  session.command(0, 0, 5, .14);
  CHECK(session.enable(.14));  // Re-enable at standstill resumes within the held automatic session.
  session.command(-.5, -.5, 6, .15);
  frames = session.tick(.15);
  CHECK(session.armed && u16(frames[0].data, 2) == 200 && frames[0].data[4] >= 2);

  // chaofei_58 stop latch (e.g. a 01 or a lost heartbeat): stop, then only a neutral 00 clears it.
  session = ready();
  session.command(.5, .5, 2, .11);
  session.tick(.11);
  refresh(session, .12, 22, false, 0xc4);  // selected + stop latch, run state 4
  session.command(.5, .5, 3, .12);
  frames = session.tick(.12);
  CHECK(!session.armed && session.hold && session.reason == "c8_remote_stop_latched");
  CHECK(frames[0].data[4] >= 2 && u16(frames[0].data, 0) == 0);
  session.command(0, 0, 4, .13);
  CHECK(!session.enable(.13) && !session.hold);
  CHECK(session.reason == "c8_stop_latch_released_to_manual_enable_again");
  CHECK(session.tick(.13)[0].data[4] == MODE_MANUAL);
  refresh(session, .2, 23, false, 0x80);  // released: manual, latch cleared
  session.command(0, 0, 5, .2);
  CHECK(session.enable(.2) && session.tick(.2)[0].data[4] >= 2);
  Frame diag{REMOTE_RX_DIAG, {0x58, 7, 1, 0, 8, 0x21, 0x0f, 3}};
  session.feedback.accept(diag, .21);
  CHECK(session.feedback.rx_count == 7 && session.feedback.rx_mode == 0x21);
  Frame old{CONTROL_STATUS, {}};  // chaofei_54 Byte5 = 0: no remote status
  old.data[1] = 24;
  session.feedback.accept(old, .22);
  CHECK(!session.feedback.remote_selected() && !session.feedback.stop_latched());

  session = ready();
  session.command(.5, .5, 0, .11);
  CHECK(!session.armed);
  session = ready();
  session.command(-1, 1, 2, .11);
  CHECK(!session.armed && session.reason == "unsupported_track_command");
  session = ready();
  session.feedback.estop = true;
  CHECK(session.tick(.11)[0].data[4] == MODE_MANUAL && !session.armed);  // automatic never acknowledged
  session = ready();
  session.feedback.fault = 8;
  CHECK(session.tick(.11)[0].data[4] == MODE_MANUAL);  // Invalid header position must not auto-track.
  session = ready();
  session.feedback.output_flags = 3;
  session.tick(.11);
  CHECK(!session.armed);
  session = ready();
  session.command(0, 0, 2, .7);
  session.tick(.7);
  CHECK(session.reason == "feedback_timeout");

  session = Session(Config{});
  refresh(session, 0, 20, false);
  refresh(session, .1, 21, false);
  session.command(0, 0, 1, .1);
  CHECK(session.enable(.1));
  session.command(.5, .5, 2, .11);
  CHECK(u16(session.tick(.11)[0].data, 0) == 0);  // Wait for auto acknowledgement.
  refresh(session, .2, 22, true);
  CHECK(u16(session.tick(.2)[0].data, 0) == 200);
  refresh(session, .3, 23, false);
  session.tick(.3);
  CHECK(!session.armed && session.reason == "auto_mode_not_acknowledged");

  session = Session(Config{});
  refresh(session, 0, 20, false); refresh(session, .1, 21, false);
  session.command(0, 0, 1, .1); CHECK(session.enable(.1));
  for (int i = 2; i <= 13; ++i) {
    const double time = i * .1;
    refresh(session, time, uint8_t(i + 20), false);
    session.command(0, 0, i, time); session.tick(time);
  }
  CHECK(!session.armed && session.reason == "auto_mode_not_acknowledged");

  session = ready();
  for (int i = 0; i < 260; ++i) {
    double time = .11 + .05 * i;
    refresh(session, time, uint8_t(i + 22));
    session.command(.5, .5, i + 2, time);
    CHECK(session.tick(time)[0].data[4] == static_cast<uint8_t>(2 + i % 254));
  }
  session = ready();
  for (int i = 1; i <= 8; ++i) {
    refresh(session, .1 + i * .1, 21);  // Same C8 heartbeat forever, despite new receipt times.
  }
  session.command(0, 0, 2, .9); session.tick(.9);
  CHECK(!session.armed && session.reason == "feedback_timeout");
  Frame invalid{WALK_STATUS, {}}; invalid.data[5] = 255;
  const double last = session.feedback.walk_time;
  session.feedback.accept(invalid, 2);
  CHECK(session.feedback.walk_time == last);

  // Keyboard ramp: a new travel request rises to 450 within 1.0 s; release stops at once.
  {
    Config keyboard;
    keyboard.forward = SpeedMap{{0, .2}, {0, 450}};
    keyboard.reverse = SpeedMap{{0, .15}, {0, 450}};
    keyboard.forward.fixed_request = keyboard.reverse.fixed_request = true;
    keyboard.request_ramp_per_s = 450;
    Session ramped(keyboard);
    refresh(ramped, 0, 20); refresh(ramped, .1, 21);
    ramped.command(0, 0, 1, .1); CHECK(ramped.enable(.1));
    ramped.tick(.1);  // C8 acknowledges automatic
    int sequence = 2;
    uint16_t last = 0;
    for (int i = 0; i <= 20; ++i) {
      const double time = .15 + .05 * i;
      refresh(ramped, time, uint8_t(22 + i));
      ramped.command(.1, .1, sequence++, time);
      const uint16_t value = u16(ramped.tick(time)[0].data, 0);
      CHECK(value >= last && value <= 450);
      if (i == 0) {CHECK(value == 0);}
      if (i == 10) {CHECK(value == 225);}  // halfway after 0.5 s
      last = value;
    }
    CHECK(last == 450);  // reached after 1.0 s
    refresh(ramped, 1.2, 50);
    ramped.command(0, 0, sequence++, 1.2);
    CHECK(u16(ramped.tick(1.2)[0].data, 0) == 0);  // stop is immediate
    refresh(ramped, 1.25, 51);
    ramped.command(.1, .1, sequence++, 1.25);
    CHECK(u16(ramped.tick(1.25)[0].data, 0) == 0);  // and the next start ramps again from zero
    bool rejected_ramp = false;
    try {Config bad; bad.request_ramp_per_s = -1; bad.validate();} catch (const std::invalid_argument &) {rejected_ramp = true;}
    CHECK(rejected_ramp);
  }

  CHECK(fresh_source_stamp(1000000000, 1100000000, 0, 0, .25));
  CHECK(!fresh_source_stamp(1000000000, 1300000000, 0, 0, .25));
  CHECK(!fresh_source_stamp(1000000000, 1100000000, 1000000000, 0, .25));
  CHECK(!fresh_source_stamp(1000000000, 1100000000, 0, 1000000000, .25));
  CHECK(!fresh_source_stamp(1000000000, 900000000, 0, 0, .25));
  CHECK(!fresh_source_stamp(0, 1, 0, 0, .25));
  std::cout << checks << " checks passed\n";
}
