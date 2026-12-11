#pragma once
#include <cstdint>

namespace autohar_nav {

// Repeated status packets keep the existing rolling pose/quality history and
// input-silence diagnostics alive. They must not delay a newly committed pose.
class PosePublicationSchedule {
 public:
  bool advanced(std::int64_t frontier) const { return frontier > published_frontier_; }

  bool due(std::int64_t now_ns, std::int64_t frontier) const {
    return last_send_ns_ < 0 || now_ns - last_send_ns_ >= heartbeat_ns ||
           (advanced(frontier) &&
            (last_advance_ns_ < 0 || now_ns - last_advance_ns_ >= min_advance_interval_ns));
  }

  void sent(std::int64_t now_ns, std::int64_t frontier) {
    last_send_ns_ = now_ns;
    if (advanced(frontier)) {
      published_frontier_ = frontier;
      last_advance_ns_ = now_ns;
    }
  }

 private:
  static constexpr std::int64_t heartbeat_ns = 100'000'000;
  static constexpr std::int64_t min_advance_interval_ns = 50'000'000;
  std::int64_t last_send_ns_ = -1;
  std::int64_t last_advance_ns_ = -1;
  std::int64_t published_frontier_ = -1;
};

}  // namespace autohar_nav
