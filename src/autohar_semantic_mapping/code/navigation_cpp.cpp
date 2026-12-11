#include "navigation_core.hpp"
#include "pose_publication_schedule.hpp"
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int64_multi_array.hpp>
#include <autohar_data_capture_interfaces/msg/gnss_nav.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <iostream>
using namespace autohar_nav;
namespace fs=std::filesystem;
static std::atomic<bool> stopped{false};
static I64 mono(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static J read_json(const fs::path& p){std::ifstream f(p);if(!f)throw std::runtime_error("Cannot read "+p.string());J j;f>>j;return j;}
static void write_json(const fs::path& p,const J& j){std::ofstream f(p);if(!f)throw std::runtime_error("Cannot write "+p.string());f<<j.dump(2);}
template<class Time>static I64 stamp(const Time& t){return I64(t.sec)*1000000000LL+t.nanosec;}
class NavigationNode final:public rclcpp::Node {
 public:
 NavigationNode(const J& config,const fs::path& output):Node("semantic_navigation",rclcpp::NodeOptions().parameter_overrides(
    {rclcpp::Parameter("use_sim_time",config.value("use_sim_time",false))})),cfg(config),out(output),core(cfg["navigation"],out/"navigation"){
  replay=cfg.value("source_mode",std::string(""))=="original_bag_replay";
  if(replay){
   std::ifstream f(cfg.at("cpp_receipt_index").get<std::string>());std::string line;
   while(std::getline(f,line)){auto a=J::parse(line);receipts[{a[0].get<int>(),a[1].get<I64>()}].push_back(a[2].get<I64>());}
   if(receipts.empty())throw std::runtime_error("Empty replay receipt index");
  }
  poses_pub=create_publisher<std_msgs::msg::String>("/semantic_navigation/poses",rclcpp::QoS(1).best_effort());
  receipt_pub=create_publisher<std_msgs::msg::UInt64MultiArray>("/semantic_navigation/receipt",rclcpp::QoS(1).best_effort());
  auto imu_qos=rclcpp::QoS(10000);if(!replay)imu_qos.best_effort();
  imu_sub=create_subscription<sensor_msgs::msg::Imu>("/imu/data",imu_qos,[this](sensor_msgs::msg::Imu::ConstSharedPtr m){
   guarded([&]{
    Event e;e.kind=0;e.raw=stamp(m->header.stamp);e.t=e.raw+ns(cfg["navigation"]["imu_clock_shift_s"]);
    e.q={m->orientation.w,m->orientation.x,m->orientation.y,m->orientation.z};
    e.x<<m->angular_velocity.x,m->angular_velocity.y,m->angular_velocity.z,m->linear_acceleration.x,m->linear_acceleration.y,m->linear_acceleration.z;
    e.orientation_valid=m->orientation_covariance[0]!=-1;accept(e);
   });
  });
  gnss_sub=create_subscription<autohar_data_capture_interfaces::msg::GnssNav>("/gnss/nav",rclcpp::QoS(1000),
   [this](autohar_data_capture_interfaces::msg::GnssNav::ConstSharedPtr m){
    guarded([&]{
     Event e;e.kind=1;e.raw=e.t=stamp(m->header.stamp);
     double heading=std::fmod(double(m->heading_deg)-cfg["navigation"].value("gnss_heading_offset_deg",0.),360.);if(heading<0)heading+=360;
     e.nav={{"source_time_valid",m->source_time_valid},{"position_type",int(m->position_type)},{"heading_flag_raw",int(m->heading_flag_raw)},
      {"satellites_used",int(m->satellites_used)},{"heading_deg",heading},{"latitude_deg",m->latitude_deg},{"longitude_deg",m->longitude_deg},
      {"ellipsoid_height_m",m->ellipsoid_height_m},{"velocity_enu_mps",J::array({m->velocity_east_mps,m->velocity_north_mps,m->velocity_up_mps})},
      {"velocity_std_mps",J::array({m->velocity_east_std_mps,m->velocity_north_std_mps,m->velocity_up_std_mps})},
      {"ecef_std_m",J::array({m->ecef_x_std_m,m->ecef_y_std_m,m->ecef_z_std_m})},{"hdop",m->hdop},{"pdop",m->pdop},{"raw_heading_deg",m->heading_deg}};
     accept(e);
    });
   });
  eof_sub=create_subscription<std_msgs::msg::String>("/semantic_replay/eof",10,[this](std_msgs::msg::String::ConstSharedPtr m){
   guarded([&]{expected=J::parse(m->data);maybe_drain();});
  });
  timer=create_wall_timer(std::chrono::milliseconds(20),[this]{guarded([&]{publish_receipt();publish();maybe_drain();});});
  last_input=mono();
  write_json(out/"pose_reference_contract.json",{{"reference_schema","autohar.rigid_reference.v1"},{"position_reference","imu_origin"},
    {"rotation_from","imu"},{"rotation_to","enu"},{"frame_id",core.cfg["frame_id"]},{"imu_to_left_antenna_m",core.cfg["imu_to_left_antenna_m"]},
    {"lidar_in_imu_m",core.cfg["lidar_in_imu_m"]},{"lever_coordinates","imu local; transformed by full fused attitude every time"},
    {"vehicle_center_defined",core.cfg.contains("vehicle_geometry")},{"imu_to_track_contact_midpoint_m",core.cfg.value("imu_to_track_contact_midpoint_m",J())},
    {"vehicle_measurement_sha256",cfg.value("vehicle_measurement_sha256",J())}});
  write_json(out/"nav_ready.json",{{"ready",true},{"source_mode",cfg["source_mode"]},{"backend","cpp"}});
 }
 std::string failure;
 void close(){
  guarded([&]{core.finish();publish(true);publish_receipt();});
  write_json(out/"navigation/result.json",core.result());
  write_json(out/"navigation_timing.json",timing);
  write_json(out/"navigation_summary.json",{{"received",{{"imu",received[0]},{"gnss",received[1]}}},
    {"counts",core.counts},{"queue_peak",0},{"failure",failure.empty()?J():J(failure)},
    {"poses_published_through_ns",core.last_output},{"performance",performance},{"backend","cpp"},
    {"source_receipts_complete",replay?J(receipts.empty()):J()}});
 }
 private:
 J cfg,expected=J::object(),timing=J::array(),performance=J::object();
 fs::path out;Core core;bool replay=false,drained=false;I64 last_input=0,unpublished_since=0;
 PosePublicationSchedule publication;
 uint64_t received[2]={0,0};
 std::map<std::pair<int,I64>,std::deque<I64>>receipts;
 rclcpp::Publisher<std_msgs::msg::String>::SharedPtr poses_pub;
 rclcpp::Publisher<std_msgs::msg::UInt64MultiArray>::SharedPtr receipt_pub;
 rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub;
 rclcpp::Subscription<autohar_data_capture_interfaces::msg::GnssNav>::SharedPtr gnss_sub;
 rclcpp::Subscription<std_msgs::msg::String>::SharedPtr eof_sub;
 rclcpp::TimerBase::SharedPtr timer;
 template<class F>void guarded(F fn){if(!failure.empty())return;try{fn();}catch(const std::exception& e){failure=e.what();RCLCPP_ERROR(get_logger(),"%s",failure.c_str());}}
 void add(const std::string& k,I64 value){performance[k]=performance.value(k,I64(0))+value;}
 void accept(Event e){
  I64 began=mono();last_input=began;
  if(replay){
   auto it=receipts.find({e.kind,e.raw});
   if(it==receipts.end()||it->second.empty())throw std::runtime_error("Navigation input outside original bag index");
   e.arrival=it->second.front();it->second.pop_front();if(it->second.empty())receipts.erase(it);
  }else e.arrival=get_clock()->now().nanoseconds();
  received[e.kind]++;
  double age_limit=cfg["navigation"].value("live_max_imu_age_s",0.);
  if(!replay&&e.kind==0&&age_limit>0&&e.arrival-e.raw>ns(age_limit)){core.inc("stale_imu_skipped");return;}
  core.push(e);I64 processed=mono();
  if(!unpublished_since && publication.advanced(core.last_output))unpublished_since=processed;
  add("core_push_count",1);add("core_push_wall_ns",processed-began);
  if(e.kind==1)timing.push_back({{"stamp_ns",e.raw},{"record_ns",e.arrival},{"received_mono_ns",began},
    {"processed_mono_ns",processed},{"pose_front_ns",core.last_output},{"queue_size",0}});
  publish();
 }
 void publish_receipt(){
  std_msgs::msg::UInt64MultiArray msg;msg.data={received[0],received[1]};receipt_pub->publish(msg);
 }
 void maybe_drain(){
  if(!drained&&expected.contains("imu")&&received[0]==expected["imu"].get<uint64_t>()&&received[1]==expected["gnss"].get<uint64_t>()){
   core.finish();publish(true);publish_receipt();drained=true;
   write_json(out/"navigation_drained.json",{{"received",{{"imu",received[0]},{"gnss",received[1]}}},
     {"counts",core.counts},{"all_expected_received",true},{"backend","cpp"}});
  }
 }
 void publish(bool force=false){
  I64 began=mono();if(core.last_event<0||(!force&&!publication.due(began,core.last_output)))return;
  J rows=J::array();for(const auto& p:core.poses)if(p.t>=core.last_event-1000000000LL)rows.push_back(J::array({p.t,p.chain,arr(p.p),quat(p.q)}));
  J status=core.status();if(began-last_input>750000000LL){status["map_eligible"]=false;status["reason"]="input_silent";}
  J payload={{"poses",rows},{"counts",core.counts},{"received_counts",{{"imu",received[0]},{"gnss",received[1]}}},
    {"publish_mono_ns",began},{"reference_points",rows.empty()?J():reference_state(core.poses.back(),core.cfg)},
    {"navigation_status",status},{"reference_schema","autohar.rigid_reference.v1"},{"position_reference","imu_origin"},
    {"rotation_from","imu"},{"rotation_to","enu"},{"frame_id",core.cfg["frame_id"]},{"geodetic_origin",core.origin_ready ? core.cfg["geodetic_origin"] : J()},
    {"pose_quality_schema","autohar.pose_quality.v1"},
    {"pose_quality",core.quality_window(core.last_event-1000000000LL)},{"unsupported_intervals",core.gap_window(core.last_event-10000000000LL)}};
  std_msgs::msg::String msg;msg.data=payload.dump();I64 packed=mono();poses_pub->publish(msg);I64 sent=mono();
  add("pose_publications",1);add("pose_bytes",msg.data.size());add("pose_pack_wall_ns",packed-began);add("pose_send_wall_ns",sent-packed);if(publication.advanced(core.last_output)){
   add("pose_front_publications",1);
   if(unpublished_since){
    const I64 wait_ns=began-unpublished_since;
    add("pose_front_wait_count",1);
    add("pose_front_wait_total_ns",wait_ns);
    performance["pose_front_wait_max_ns"]=std::max(performance.value("pose_front_wait_max_ns",I64(0)),wait_ns);
   }
  }
  unpublished_since=0;publication.sent(sent,core.last_output);
 }
};
int main(int argc,char**argv){
 try{
  fs::path config,output,input;std::vector<char*>ros_args{argv[0]};
  for(int i=1;i<argc;i++){
   std::string a=argv[i];
   if(a=="--config"&&i+1<argc)config=argv[++i];
   else if(a=="--output"&&i+1<argc)output=argv[++i];
   else if(a=="--events"&&i+1<argc)input=argv[++i];
   else ros_args.push_back(argv[i]);
  }
  if(config.empty()||output.empty())throw std::runtime_error("--config and --output required");
  fs::create_directories(output);J cfg=read_json(config);
  if(!input.empty()){
   Core core(cfg["navigation"],output/"navigation");std::ifstream f(input);std::string line;
   while(std::getline(f,line)){
    auto j=J::parse(line);Event e;e.kind=j["kind"];e.raw=j["raw"];e.t=j["t"];e.arrival=j["arrival"];
    if(e.kind==0){auto q=j["q"];e.q={q[3],q[0],q[1],q[2]};for(int i=0;i<6;i++)e.x[i]=j["x"][i];e.orientation_valid=j.value("orientation_valid",true);}
    else e.nav=j["nav"];
    core.push(e);
   }
   core.finish();write_json(output/"navigation/result.json",core.result());return 0;
  }
  rclcpp::init(int(ros_args.size()),ros_args.data(),rclcpp::InitOptions(),rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT,[](int){stopped=true;});std::signal(SIGTERM,[](int){stopped=true;});
  auto node=std::make_shared<NavigationNode>(cfg,output);
  rclcpp::executors::SingleThreadedExecutor executor;executor.add_node(node);
  while(rclcpp::ok()&&!stopped&&node->failure.empty())executor.spin_once(std::chrono::milliseconds(50));
  node->close();bool failed=!node->failure.empty();executor.remove_node(node);node.reset();rclcpp::shutdown();return failed?1:0;
 }catch(const std::exception&e){std::cerr<<"navigation_cpp: "<<e.what()<<std::endl;return 1;}
}
