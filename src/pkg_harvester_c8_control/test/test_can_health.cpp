#include <iostream>
#include <stdexcept>
#include "pkg_harvester_c8_control/can_health.hpp"
using autohar_c8::CanHealth;
void check(bool condition, const char * message)
{if (!condition) {throw std::runtime_error(message);}}
can_frame error(uint32_t mask, uint8_t ctrl = 0, uint8_t protocol = 0)
{
  can_frame frame{}; frame.can_id = CAN_ERR_FLAG | mask; frame.can_dlc = CAN_ERR_DLC;
  frame.data[1] = ctrl; frame.data[2] = protocol;
  return frame;
}
int main()
{
  try {
    CanHealth health;
    // Real 2026-11-12 log sequence: protocol errors -> warning -> passive -> bus-off.
    health.observe_error(error(0x88, 0, CAN_ERR_PROT_BIT1));
    health.observe_error(error(0x88, 0, CAN_ERR_PROT_FORM));
    health.observe_error(error(CAN_ERR_CRTL, CAN_ERR_CRTL_TX_WARNING));
    check(health.fault.empty() && health.errors == 3, "ordinary protocol/warning frames are counted, not a takeover fault");
    health.observe_error(error(CAN_ERR_CRTL, CAN_ERR_CRTL_TX_PASSIVE));
    check(health.fault == "CAN_error_passive" && !health.tx_blocked, "passive must disarm while permitting zero fallback");
    health.observe_error(error(CAN_ERR_BUSOFF));
    check(health.fault == "CAN_bus_off" && health.tx_blocked && health.bus_off_events == 1, "bus-off must block transmission");
    health.observe_error(error(CAN_ERR_RESTARTED));
    health.observe_error(error(CAN_ERR_CRTL, CAN_ERR_CRTL_ACTIVE));
    check(health.fault == "CAN_bus_off" && health.tx_blocked, "restart/active must not clear fault or rearm");
    CanHealth enobufs;
    enobufs.record_write(0x18ff0160, false, ENOBUFS);
    check(enobufs.fault == "CAN_transmit_failed" && !enobufs.tx_blocked && enobufs.last_tx_errno == ENOBUFS,
      "queue saturation must retain errno and allow bounded zero fallback");
    enobufs.record_write(0x18ff0360, true, 0);
    check(enobufs.tx_attempts == 2 && enobufs.tx_failures == 1 && enobufs.tx_enqueued == 1 &&
      enobufs.last_failed_id == 0x18ff0160 && !enobufs.fault.empty(), "later enqueue is not fault recovery or bus ACK");
    for (int code : {ENETDOWN, ENODEV, ENXIO, EBADF}) {
      CanHealth broken; broken.record_write(0x18ff0360, false, code);
      check(broken.tx_blocked && broken.tx_failures == 1, "unavailable interface must block repeated writes");
    }
    CanHealth malformed;
    auto short_frame = error(CAN_ERR_BUSOFF); short_frame.can_dlc = 0;
    malformed.observe_error(short_frame);
    short_frame.can_dlc = 8; short_frame.can_id = 0x40;
    malformed.observe_error(short_frame);
    check(malformed.errors == 0 && malformed.fault.empty(), "data/short frames must not become bus-off errors");
    CanHealth overflow; overflow.observe_error(error(CAN_ERR_CRTL, CAN_ERR_CRTL_RX_OVERFLOW));
    check(overflow.fault == "CAN_controller_overflow", "receive overflow must disarm");
    CanHealth timeout; timeout.observe_error(error(CAN_ERR_TX_TIMEOUT));
    check(timeout.fault == "CAN_tx_timeout", "controller timeout must disarm");
    std::cout << "CAN health: error replay, enqueue failures, recovery latch and malformed frames passed\n";
  } catch (const std::exception & ex) {std::cerr << ex.what() << '\n'; return 1;}
  return 0;
}
