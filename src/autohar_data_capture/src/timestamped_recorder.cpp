// Timestamp raw CDR at DDS ingress. Storage I/O never runs on a sensor executor.
#include <rclcpp/rclcpp.hpp>
#include <rmw/qos_string_conversions.h>
#include <rclcpp/generic_subscription.hpp>
#include <rclcpp/typesupport_helpers.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_transport/qos.hpp>
#include <yaml-cpp/yaml.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using Blob = std::shared_ptr<rclcpp::SerializedMessage>;
using Steady = std::chrono::steady_clock;
using namespace std::chrono_literals;
using Topics = std::map<std::string, std::string>;

int64_t steady_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    Steady::now().time_since_epoch()).count();
}

// Humble's generic callback drops MessageInfo. Use its serialized take path and retain it.
class StampedSubscription : public rclcpp::GenericSubscription {
public:
  using Callback = std::function<void(const Blob &, const rmw_message_info_t &)>;
  StampedSubscription(rclcpp::Node & node, const std::string & topic,
      const std::string & type, const rclcpp::QoS & qos,
      const rclcpp::SubscriptionOptions & options, Callback fn)
    : GenericSubscription(node.get_node_base_interface().get(),
        rclcpp::get_typesupport_library(type, "rosidl_typesupport_cpp"),
        topic, type, qos, [](Blob) {}, options), receive_(std::move(fn)) {}
  void handle_serialized_message(const Blob & payload, const rclcpp::MessageInfo & info) override {
    receive_(payload, info.get_rmw_message_info());
  }
private:
  Callback receive_;
};

struct Settings {
  std::string output, qos_file;
  uint64_t split_bytes = 0, queue_bytes = 0;
  Topics topics;
};

uint64_t bytes(const std::string & value) {
  if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("Invalid byte count: " + value);
  return std::stoull(value);
}

Settings parse(int argc, char ** argv) {
  Settings cfg;
  for (int i = 1; i < argc; ++i) {
    std::string key(argv[i]);
    if (i + 1 == argc) throw std::runtime_error("Missing value for " + key);
    std::string value(argv[++i]);
    if (key == "--output") cfg.output = value;
    else if (key == "--qos-profile-overrides-path") cfg.qos_file = value;
    else if (key == "--max-bag-size") cfg.split_bytes = bytes(value);
    else if (key == "--max-cache-size") cfg.queue_bytes = bytes(value);
    else if (key == "--topic") {
      auto pos = value.find('=');
      if (pos == std::string::npos || pos == 0 || pos + 1 == value.size() ||
          !cfg.topics.emplace(value.substr(0, pos), value.substr(pos + 1)).second)
        throw std::runtime_error("Invalid or duplicate topic: " + value);
    } else throw std::runtime_error("Unknown option: " + key);
  }
  if (cfg.output.empty() || cfg.qos_file.empty() || cfg.topics.empty() || !cfg.queue_bytes)
    throw std::runtime_error("Output, QoS, positive queue budget and typed topics are required");
  return cfg;
}

// The CLI accepts names (e.g. keep_last). Humble's rosbag metadata codec expects enum values.
rclcpp::QoS capture_qos(const YAML::Node & settings) {
  YAML::Node resolved = YAML::convert<rosbag2_transport::Rosbag2QoS>::encode(
    rosbag2_transport::Rosbag2QoS());
  for (const auto & entry : settings) {
    const auto key = entry.first.as<std::string>();
    const auto value = entry.second;
    if (!resolved[key]) throw std::runtime_error("Unknown capture QoS field: " + key);
    if (key == "history" || key == "reliability" || key == "durability" || key == "liveliness") {
      const auto text = value.as<std::string>();
      int policy;
      bool invalid;
      if (key == "history") {
        const auto p = rmw_qos_history_policy_from_str(text.c_str());
        policy = p; invalid = p == RMW_QOS_POLICY_HISTORY_UNKNOWN;
      } else if (key == "reliability") {
        const auto p = rmw_qos_reliability_policy_from_str(text.c_str());
        policy = p; invalid = p == RMW_QOS_POLICY_RELIABILITY_UNKNOWN;
      } else if (key == "durability") {
        const auto p = rmw_qos_durability_policy_from_str(text.c_str());
        policy = p; invalid = p == RMW_QOS_POLICY_DURABILITY_UNKNOWN;
      } else {
        const auto p = rmw_qos_liveliness_policy_from_str(text.c_str());
        policy = p; invalid = p == RMW_QOS_POLICY_LIVELINESS_UNKNOWN;
      }
      if (invalid) throw std::runtime_error("Invalid capture QoS " + key + ": " + text);
      resolved[key] = policy;
    } else {
      resolved[key] = value;
    }
  }
  return resolved.as<rosbag2_transport::Rosbag2QoS>();
}

size_t lane(const std::string & topic) {
  if (topic == "/camera/image_raw" || topic == "/camera/unassociated_image_raw") return 0;
  if (topic == "/iv_points") return 1;
  if (topic == "/imu/data" || topic.rfind("/gnss/", 0) == 0) return 2;
  return 3;
}

struct Sample {
  const Topics::value_type * topic;
  Blob payload;
  rmw_message_info_t info;
  int64_t callback_ns, enqueue_ns;
};

// Capacity includes the item in service. Never block a receive lane on a storage write.
class Storage {
public:
  explicit Storage(const Settings & cfg) : limit_(cfg.queue_bytes), output_(cfg.output) {
    rosbag2_storage::StorageOptions options{};
    options.uri = cfg.output;
    options.storage_id = "sqlite3";
    options.storage_preset_profile = "resilient";
    options.max_bagfile_size = cfg.split_bytes;
    options.max_cache_size = 0;  // This queue is the sole user-space write buffer.
    writer_.open(options);
    ledger_.exceptions(std::ios::badbit | std::ios::failbit);
    ledger_.open(std::filesystem::path(output_) / "timestamp_lineage.csv");
    ledger_ << "topic,bag_ns,rmw_published_ns,rmw_received_ns,callback_steady_ns,"
               "write_start_steady_ns,write_return_steady_ns,bytes,publisher_gid,publication_sequence\n";
  }
  void declare_topic(const Topics::value_type & topic, const std::string & profiles) {
    writer_.create_topic({topic.first, topic.second, "cdr", profiles});
  }
  void start() { worker_ = std::thread([this] { drain(); }); }
  void receive(Sample sample) {
    const auto size = sample.payload->size();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (finished_ || failed_) return;
      if (size > limit_ - used_) {
        error_ = "Raw recording queue capacity exceeded on " + sample.topic->first;
        failed_ = true;
        return;
      }
      queue_.push_back(std::move(sample));
      used_ += size;
      high_water_ = std::max(high_water_, used_);
      ++accepted_;
    }
    changed_.notify_one();
  }
  bool failed() const { return failed_.load(); }
  void finish(bool executors_ok) {
    if (!executors_ok) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = "Receive executor failed";
      failed_ = true;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      finished_ = true;
    }
    changed_.notify_one();
    if (worker_.joinable()) worker_.join();
    writer_.close();
    ledger_.close();
    std::ofstream summary;
    summary.exceptions(std::ios::badbit | std::ios::failbit);
    summary.open(std::filesystem::path(output_) / "capture_result.yaml");
    summary << "schema_version: 1\ncomplete: " << (failed_ ? "false" : "true")
            << "\naccepted: " << accepted_ << "\nwritten: " << written_
            << "\npeak_payload_bytes: " << high_water_ << "\ncapacity_bytes: " << limit_
            << "\nerror: " << YAML::Dump(YAML::Node(error_)) << "\n";
    summary.close();
    if (failed_) throw std::runtime_error(error_);
  }
  ~Storage() {
    if (worker_.joinable()) {
      { std::lock_guard<std::mutex> lock(mutex_); finished_ = true; }
      changed_.notify_one();
      worker_.join();
    }
  }
private:
  void drain() {
    try {
      for (;;) {
        Sample s;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          changed_.wait(lock, [this] { return finished_ || !queue_.empty(); });
          if (queue_.empty()) break;
          s = std::move(queue_.front());
          queue_.pop_front();
        }
        auto size = s.payload->size();
        auto start = steady_ns();
        writer_.write(s.payload, s.topic->first, s.topic->second, rclcpp::Time(s.callback_ns));
        const auto end = steady_ns();
        std::ostringstream gid;
        gid << std::hex << std::setfill('0');
        for (const auto b : s.info.publisher_gid.data) gid << std::setw(2) << static_cast<unsigned>(b);
        ledger_ << s.topic->first << ',' << s.callback_ns << ',' << s.info.source_timestamp << ','
                << s.info.received_timestamp << ',' << s.enqueue_ns << ',' << start << ',' << end
                << ',' << size << ',' << gid.str() << ',' << s.info.publication_sequence_number << '\n';
        std::lock_guard<std::mutex> lock(mutex_);
        used_ -= size;
        ++written_;
      }
    } catch (const std::exception & e) {
      std::lock_guard<std::mutex> lock(mutex_);
      error_ = e.what();
      failed_ = true;
    }
  }
  const uint64_t limit_;
  std::string output_, error_;
  rosbag2_cpp::Writer writer_;
  std::ofstream ledger_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<Sample> queue_;
  uint64_t used_ = 0, high_water_ = 0, accepted_ = 0, written_ = 0;
  bool finished_ = false;
  std::atomic<bool> failed_{false};
  std::thread worker_;
};

void record(const Settings & cfg) {
  auto node = std::make_shared<rclcpp::Node>("rosbag2_recorder");
  const auto profiles = YAML::LoadFile(cfg.qos_file);
  std::map<std::string, std::vector<rosbag2_transport::Rosbag2QoS>> offered;
  const auto deadline = Steady::now() + 15s;
  for (const auto & topic : cfg.topics) {
    while (rclcpp::ok() && offered[topic.first].empty()) {
      for (const auto & p : node->get_publishers_info_by_topic(topic.first))
        if (p.topic_type() == topic.second) offered[topic.first].emplace_back(p.qos_profile());
      if (!offered[topic.first].empty()) break;
      if (Steady::now() >= deadline) throw std::runtime_error("Publisher discovery timed out: " + topic.first);
      std::this_thread::sleep_for(20ms);
    }
    if (!rclcpp::ok()) throw std::runtime_error("Capture interrupted during discovery");
  }
  Storage storage(cfg);
  using Executor = rclcpp::executors::SingleThreadedExecutor;
  std::array<std::shared_ptr<Executor>, 4> executors;
  std::array<rclcpp::CallbackGroup::SharedPtr, 4> groups;
  for (size_t i = 0; i < groups.size(); ++i) {
    groups[i] = node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
    executors[i] = std::make_shared<Executor>();
    executors[i]->add_callback_group(groups[i], node->get_node_base_interface());
  }
  std::vector<rclcpp::SubscriptionBase::SharedPtr> subs;
  for (const auto & topic : cfg.topics) {
    if (!profiles[topic.first]) throw std::runtime_error("Missing capture QoS for " + topic.first);
    const auto qos = capture_qos(profiles[topic.first]);
    storage.declare_topic(topic, YAML::Dump(YAML::Node(offered.at(topic.first))));
    rclcpp::SubscriptionOptions options;
    options.callback_group = groups[lane(topic.first)];
    const auto * binding = &topic;
    auto sub = std::make_shared<StampedSubscription>(*node, topic.first, topic.second, qos, options,
      [&storage, binding, &node](const Blob & message, const rmw_message_info_t & info) {
        auto entered = steady_ns();
        storage.receive({binding, message, info, node->now().nanoseconds(), entered});
      });
    node->get_node_topics_interface()->add_subscription(sub, options.callback_group);
    subs.push_back(sub);
  }
  storage.start();
  std::vector<std::thread> threads;
  std::mutex error_mutex;
  std::exception_ptr executor_error;
  std::atomic<bool> stop{false};
  try {
    for (const auto & exec : executors) threads.emplace_back([&, exec] {
      try {
        // A bounded wait also lets shutdown work when cancellation races the first spin.
        while (rclcpp::ok() && !stop.load()) exec->spin_once(50ms);
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        executor_error = std::current_exception();
        stop = true;
      }
    });
    while (rclcpp::ok() && !storage.failed() && !stop.load()) std::this_thread::sleep_for(10ms);
  } catch (...) {
    std::lock_guard<std::mutex> lock(error_mutex);
    executor_error = std::current_exception();
  }
  stop = true;
  for (auto & thread : threads) thread.join();
  storage.finish(!executor_error);
  if (executor_error) std::rethrow_exception(executor_error);
}
}  // namespace

int main(int argc, char ** argv) {
  try {
    const auto cfg = parse(argc, argv);
    rclcpp::init(argc, argv);
    record(cfg);
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "timestamped_recorder: " << e.what() << '\n';
    if (rclcpp::ok()) rclcpp::shutdown();
    return 1;
  }
}
