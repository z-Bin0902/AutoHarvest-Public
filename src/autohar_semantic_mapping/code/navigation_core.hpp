// Causal navigation state machine, matching navigation_v4.py.
// Kept independent of ROS so recorded and fault-injection tests exercise the real core.
#pragma once
#include "navigation_math.hpp"
#include <filesystem>
#include <functional>
namespace autohar_nav {
class Core {
 public:
 J cfg,protocol,policy,counts=J::object();
 I64 now=-1,committed=-1,imu_front=-1,gnss_front=-1,last_event=-1,last_output=-1;
 I64 last_imu=-1,first_imu=-1,state_time=-1,chain=0,max_dependency=-1;
 bool finished=false,origin_ready=false,gnss_priority=false,join_ok=true;
 std::deque<Pose> poses;std::deque<Gap> gaps;
 std::map<I64,J> qualities;
 std::unique_ptr<Filter> filter;
 std::function<void(const Pose&)> on_pose;
 std::ofstream trajectory,events,quality_log;
 Core(const J& config,const std::filesystem::path& out):cfg(config),protocol(cfg["fusion"]),policy(cfg["pose_quality"]){
  std::filesystem::create_directories(out);std::ofstream(out/"COLCON_IGNORE");
  trajectory.open(out/"trajectory.csv");trajectory<<std::setprecision(17);
  trajectory<<"stamp_ns,chain_id,emit_receipt_ns,max_used_arrival_ns,imu_e_m,imu_n_m,imu_u_m,ve_mps,vn_mps,vu_mps,qx,qy,qz,qw,bax,bay,baz,bgx,bgy,bgz\n";
  events.open(out/"navigation_events.jsonl");quality_log.open(out/"pose_quality.jsonl");std::ofstream(out/"scans.jsonl");
  for(auto k:{"imu_processed","gnss_processed","invalid_imu","invalid_gnss","late_gnss","late_imu","imu_gaps",
      "initializations","updates_used","updates_rejected","selected_scans","accepted_scans","rejected_scans",
      "pose_outputs","heading_used","heading_rejected","heading_invalid","short_imu_gaps","long_imu_gaps",
      "short_gap_predictions","recovery_events","rejoin_checks","rejoin_refused","map_eligible_poses","map_blocked_poses",
      "large_correction_blocks","gnss_only_poses","gnss_only_intervals","late_imu_dropped","imu_stalled_advances","gnss_stalled_advances"})counts[k]=0;
  hold=ns(cfg.value("reorder_buffer_s",.2));gap=ns(protocol["max_imu_gap_s"]);
  if(hold<=0||ns(policy["short_imu_gap_max_s"])<gap||policy["short_imu_gap_max_s"].get<double>()>.020)
   throw std::runtime_error("Invalid bounded reorder/IMU gap configuration");
  std::string continuity=policy["continuity"];if(continuity!="strict"&&continuity!="gnss_priority")throw std::runtime_error("Invalid continuity policy");
  gnss_priority=continuity=="gnss_priority";required=policy["initial_good_fixes"];
  if(gnss_priority&&(policy["gnss_only_output_s"].get<double>()<=0||policy["gnss_only_output_s"].get<double>()>.1||
     policy["gnss_only_bridge_max_s"].get<double>()<policy["gnss_only_output_s"].get<double>()||policy["imu_stall_s"].get<double>()<=0))
    throw std::runtime_error("Invalid GNSS-only continuity parameters");
  mount=mat3(cfg["cpp_mount_rotation"]);lever=vec(cfg["imu_to_left_antenna_m"]);forward=mount.transpose()*V3(1,0,0);
  if(cfg.contains("imu_to_track_contact_midpoint_m"))center_lever=vec(cfg["imu_to_track_contact_midpoint_m"]);
  protocol["lever_arm_imu_to_left_antenna_m"]=arr(lever);protocol["vehicle_forward_in_imu"]=arr(forward);
  origin_ready=cfg.value("origin_mode",std::string("configured"))=="configured";
  if(origin_ready)set_origin(vec(cfg["geodetic_origin"]));
  for(const auto& row:protocol["imu_filter"]["sos"])for(double v:row)sos.push_back(v);
  for(const auto& row:cfg["cpp_sos_zi"])for(double v:row)zi_base.push_back(v);
  zi.resize(sos.size()*2);
 }
 void inc(const std::string& key,int n=1){counts[key]=counts.value(key,0)+n;}
 void log(const std::string& type,J data){data["event"]=type;events<<data.dump()<<"\n";}
 void push(Event e){
  if(finished)throw std::runtime_error("Stream already finished");
  if(gnss_priority&&e.kind==0&&e.t<=committed){inc("late_imu_dropped");now=std::max(now,e.arrival);advance(now);return;}
  now=std::max(now,e.arrival);e.arrival=now;
  if(e.kind==0&&(!e.x.allFinite()||!e.q.coeffs().allFinite()||e.q.norm()<.5||!e.orientation_valid)){inc("invalid_imu");return;}
  if(e.t<=committed){
   auto key=e.kind==0?"late_imu":"late_gnss";inc(key);log(key,{{"stamp_ns",e.t},{"committed_ns",committed}});
   if(e.kind==0)throw std::runtime_error("IMU arrived beyond reorder buffer");return;
  }
  if(e.kind==0)imu_front=std::max(imu_front,e.t);else gnss_front=std::max(gnss_front,e.t);
  e.sequence=sequence++;heap.push(e);
  if(heap.size()>20000)throw std::runtime_error("Navigation reorder buffer exceeded limit");
  advance(now);
 }
 void advance(I64 time,bool final=false){
  now=std::max(now,time);I64 fi=imu_front,fg=gnss_front,h=hold;
  if(gnss_priority&&!final&&fi<now-ns(policy["imu_stall_s"])){fi=INT64_MAX;inc("imu_stalled_advances");}
  else if(gnss_priority&&!final&&policy["imu_bridge_max_s"].get<double>()>0&&fg<now-ns(policy["gnss_stall_s"])){
   fg=INT64_MAX;h=std::max(h,ns(policy["gnss_stall_s"]));inc("gnss_stalled_advances");
  }
  I64 watermark=(final?now:std::min({now,fi,fg}))-h;
  while(!heap.empty()&&heap.top().t<=watermark){
   I64 t=heap.top().t;std::vector<Event> group;
   while(!heap.empty()&&heap.top().t==t){group.push_back(heap.top());heap.pop();}
   process(t,group);committed=t;
  }
  while(poses.size()>2&&poses[1].t<committed-10000000000LL)poses.pop_front();
 }
 void finish(){
  if(finished)return;
  if(!heap.empty()){
   auto copy=heap;I64 latest=copy.top().t;while(!copy.empty()){latest=std::max(latest,copy.top().t);copy.pop();}
   advance(latest+hold,true);
  }
  if(filter&&last_output!=state_time)emit();
  finished=true;trajectory.flush();quality_log.flush();events.flush();
 }
 J status()const{
  J q;
  if(gnss_only&&qualities.count(gnss_pose.t)){
   q=qualities.at(gnss_pose.t);
   if(now-gnss_pose.t>1000000000LL)q.update({{"map_eligible",false},{"drive_eligible",false},{"reason","navigation_source_frontier_stalled"}});
   return q;
  }
  if(!filter)return {{"schema","autohar.pose_quality.v1"},{"stamp_ns",last_event<0?J():J(last_event)},{"chain",chain},
    {"map_eligible",false},{"drive_eligible",false},{"reason","no_initialized_pose"}};
  q=quality();
  if(now-state_time>1000000000LL)q.update({{"map_eligible",false},{"drive_eligible",false},{"reason","navigation_source_frontier_stalled"}});
  return q;
 }
 J quality_window(I64 start)const{
  J a=J::array();for(const auto& [t,q]:qualities)if(t>=start)a.push_back(q);return a;
 }
 J gap_window(I64 start)const{
  J a=J::array();for(const auto& g:gaps)if(g.end<0||g.end>=start)a.push_back({{"start_ns",g.start},{"end_ns",g.end<0?J():J(g.end)}});return a;
 }
 J result()const{return {{"scans",0},{"method","fused"},{"counts",counts},{"origin",origin_ready?arr(origin):J()},
  {"origin_mode",cfg.value("origin_mode",std::string("configured"))},{"finished",finished},
  {"pose_quality_schema","autohar.pose_quality.v1"},{"pose_quality_policy",policy},{"short_gap_prediction_not_mapping_support",true},
  {"geometric_alignment",false},{"backend","cpp"},{"unsupported_intervals_tail",gap_window(0)}};}
 private:
 I64 hold=0,gap=0,sequence=0,last_position=-1,last_heading=-1,last_gap_end=-1,inflated_until=-1;
 bool filter_warm=false,active_gap=false,long_gap=false,gnss_only=false;
 int good=0,required=0;
 std::string recovery="initializing";
 M3 mount;V3 lever,forward,origin,origin_ecef;M3 ecef_to_enu;
 std::vector<double>sos,zi,zi_base;V6 filtered=V6::Zero();Event latest;
 std::priority_queue<Event,std::vector<Event>,EventLater>heap;
 std::optional<Snapshot>trusted,rejoin;
 std::optional<V3>last_tilt;
 Pose gnss_pose;
 std::optional<Snapshot> raw_anchor;
 std::optional<V3> differenced_velocity;
 std::optional<Pose> last_admitted;
 V3 center_lever=V3::Zero();
 // Check the endpoint before interpolation can turn a jump into small steps.
 bool check_output_join(I64 t,const V3& p,const Eigen::Quaterniond& q,bool wait_for_fix=false){
  if(!gnss_priority||!last_admitted)return join_ok;
  if(!join_ok)return false;
  const auto& old=*last_admitted;
  const double dt=(t-old.t)*1e-9;
  const V3 displacement=p+q*center_lever-old.p-old.q*center_lever;
  const V3 a=old.q*forward,b=q*forward;
  const double yaw=std::abs(wrap(std::atan2(b.y(),b.x())-std::atan2(a.y(),a.x())))/RAD;
  const double max_move=policy["max_single_position_correction_m"].get<double>()+
                        policy["gnss_fallback_speed_bound_mps"].get<double>()*dt;
  const double max_turn=policy["rejoin_yaw_base_deg"].get<double>()+
                        policy["rejoin_yaw_rate_limit_deg_s"].get<double>()*dt;
  if(dt>=0&&dt<=policy["max_rejoin_elapsed_s"].get<double>()&&
     displacement.norm()<=max_move&&yaw<=max_turn)return true;
  // A marginal RTK correction is quarantined until a later independent fix fits the
  // original trusted anchor. No candidate in quarantine is an interpolation endpoint.
  if(wait_for_fix&&dt>=0&&dt<=policy["gnss_max_age_s"].get<double>()&&yaw<=max_turn&&
     displacement.norm()<=max_move+policy["max_single_position_correction_m"].get<double>()){
   inc("handover_waiting_for_fix");return false;
  }
  join_ok=false;inc("rejoin_refused");
  log("output_discontinuity",{{"stamp_ns",t},{"last_trusted_ns",old.t},{"elapsed_s",dt},
      {"center_displacement_m",displacement.norm()},{"max_displacement_m",max_move},
      {"yaw_change_deg",yaw},{"max_yaw_change_deg",max_turn}});
  return false;
 }
 int raw_good=0;
 bool fallback_ok=false;
 void set_origin(const V3& v){origin=v;origin_ecef=ecef(v);ecef_to_enu=enu_rotation(v);origin_ready=true;cfg["geodetic_origin"]=arr(v);}
 void warm_reset(){filter_warm=false;last_imu=first_imu=-1;filtered.setZero();}
 void reset_gap(I64 t){
  if(filter&&last_output!=state_time)emit();
  inc("imu_gaps");log("imu_gap",{{"previous_ns",last_imu<0?J():J(last_imu)},{"next_ns",t},{"chain",chain}});
  if(!gnss_priority)chain++;
  filter.reset();warm_reset();state_time=last_output=-1;
 }
 void degrade(const std::string& reason){
  if(good>=required)inc("recovery_events");good=0;required=policy["recovery_good_fixes"];recovery=reason;
 }
 void begin_gap(){
  gaps.push_back({last_imu,-1});active_gap=true;inflated_until=last_imu;degrade("recovering_after_imu_loss");
 }
 void long_reset(I64 t){
  if(long_gap)return;rejoin=trusted;reset_gap(t);long_gap=true;good=0;
  required=policy["initial_good_fixes"];last_position=last_heading=-1;recovery="recovering_after_long_gap";
 }
 void predict_to(I64 t){
  if(!filter)return;double elapsed=(t-state_time)*1e-9;if(elapsed<=0)return;
  if(last_imu<0||t-last_imu>ns(policy["short_imu_gap_max_s"]))throw std::runtime_error("Attempt to propagate across unbounded IMU gap");
  int steps=std::max(1,int(std::ceil(elapsed/(gap/1e9))));
  for(int i=0;i<steps;i++)filter->predict(filtered.tail<3>(),filtered.head<3>(),elapsed/steps);
  if(active_gap){
   double old=std::max(0.,(inflated_until-gaps.back().start)*1e-9),next=(t-gaps.back().start)*1e-9;
   double av=std::pow(policy["missing_acceleration_std_mps2"].get<double>(),2),gv=std::pow(policy["missing_angular_rate_std_radps"].get<double>(),2);
   filter->P.block<3,3>(0,0)+=M3::Identity()*.25*av*(std::pow(next,4)-std::pow(old,4));
   filter->P.block<3,3>(3,3)+=M3::Identity()*av*(next*next-old*old);
   filter->P.block<3,3>(6,6)+=M3::Identity()*gv*(next*next-old*old);
   inflated_until=t;inc("short_gap_predictions");
  }
  state_time=t;
 }
 Snapshot snapshot(I64 t)const{
  auto z=filter->observation(filtered.head<3>()).first;
  return {t,z.head<3>(),z.tail<3>(),angles_zyx(filter->r*mount.transpose()),filter->heading().first};
 }
 void check_rejoin(I64 t){
  if(!rejoin)return;
  auto old=*rejoin,next=snapshot(t);double dt=(t-old.t)*1e-9;
  V3 residual=next.antenna-old.antenna-.5*(next.velocity+old.velocity)*dt;
  double position=residual.head<2>().norm(),bound=policy["rejoin_position_base_m"].get<double>()+.5*policy["rejoin_acceleration_bound_mps2"].get<double>()*dt*dt;
  double tilt=(next.tilt.tail<2>()-old.tilt.tail<2>()).norm()/RAD,yaw=std::abs(wrap(next.yaw-old.yaw))/RAD;
  double yaw_bound=policy["rejoin_yaw_base_deg"].get<double>()+policy["rejoin_yaw_rate_limit_deg_s"].get<double>()*dt;
  bool continuous=dt>0&&dt<=policy["max_rejoin_elapsed_s"].get<double>()&&position<=bound&&tilt<=policy["rejoin_tilt_limit_deg"].get<double>()&&yaw<=yaw_bound;
  bool ok=gnss_priority||continuous;join_ok=join_ok&&ok;inc("rejoin_checks");if(!ok)inc("rejoin_refused");
  log("map_rejoin_check",{{"stamp_ns",t},{"previous_trusted_ns",old.t},{"elapsed_s",dt},{"horizontal_motion_consistency_m",position},
   {"allowed_motion_consistency_m",bound},{"tilt_change_deg",tilt},{"yaw_change_deg",yaw},{"allowed_yaw_change_deg",yaw_bound},
   {"accepted",ok},{"continuity_ok",continuous}});
  rejoin.reset();
 }
 void record(Pose pose,const V3& ba,const V3& bg){
  if(!pose.p.allFinite()||!pose.v.allFinite()||!pose.q.coeffs().allFinite()||!ba.allFinite()||!bg.allFinite())
    throw std::runtime_error("Nonfinite fused state");
  if(gnss_priority&&pose.quality["map_eligible"].get<bool>()&&join_ok)last_admitted=pose;
  poses.push_back(pose);last_output=pose.t;qualities[pose.t]=pose.quality;
  inc("pose_outputs");inc(pose.quality["map_eligible"].get<bool>()?"map_eligible_poses":"map_blocked_poses");
  trajectory<<pose.t<<","<<pose.chain<<","<<now<<","<<max_dependency;
  for(const auto& v:{pose.p,pose.v})for(int i=0;i<3;i++)trajectory<<","<<v[i];
  trajectory<<","<<pose.q.x()<<","<<pose.q.y()<<","<<pose.q.z()<<","<<pose.q.w();
  for(const auto& v:{ba,bg})for(int i=0;i<3;i++)trajectory<<","<<v[i];trajectory<<"\n";
  quality_log<<pose.quality.dump()<<"\n";
  I64 cutoff=pose.t-11000000000LL;while(!qualities.empty()&&qualities.begin()->first<cutoff)qualities.erase(qualities.begin());
  if(on_pose)on_pose(pose);
 }
 void emit_gnss(I64 t,const V3& p,const V3& v,const Eigen::Quaterniond& q,const J& info){
  bool support=!policy["gnss_fallback_on_rejection"].get<bool>()||fallback_ok;
  support=support&&join_ok&&info["continuous"].get<bool>();
  bool eligible=policy["gnss_only_map_eligible"].get<bool>()&&support;
  J quality={{"schema","autohar.pose_quality.v1"},{"stamp_ns",t},{"chain",chain},{"map_eligible",eligible},
   {"reason",!join_ok?"rejoin_refused_new_map_required":!info["continuous"].get<bool>()?"waiting_for_consistent_handover":eligible?"ready_gnss_only":"gnss_only_mapping_disabled"},{"position_std_m",info["position_std_m"]},
   {"rotation_std_deg",nullptr},{"yaw_std_deg",info["yaw_std_deg"]},{"gnss_age_s",0.},{"heading_age_s",0.},
   {"consecutive_good_fixes",good},{"required_good_fixes",required},{"join_ok",join_ok},{"mode","gnss_only"},{"tilt",info["tilt"]},
   {"drive_eligible",support&&info["velocity_valid"].get<bool>()},{"velocity_valid",info["velocity_valid"]},{"velocity_source",info["velocity_source"]},{"covariance_kind","GNSS only (no IMU in filter): RTK position, dual-antenna heading"}};
  record({t,chain,p,v,q,quality},V3::Zero(),V3::Zero());inc("gnss_only_poses");
 }
 void gnss_pose_update(I64 t,const J& n){
  double yaw=PI-n["heading_deg"].get<double>()*RAD,pitch=last_tilt?(*last_tilt)[1]:0,roll=last_tilt?(*last_tilt)[2]:0;
  M3 r=rot(V3(0,0,yaw))*rot(V3(0,pitch,0))*rot(V3(roll,0,0))*mount;
  const bool velocity_valid=n["velocity_valid"];
  if(!velocity_valid&&!differenced_velocity)return;
  const V3 p=vec(n["position_enu_m"])-r*lever;
  const V3 v=velocity_valid?vec(n["velocity_enu_mps"]):*differenced_velocity;
  Eigen::Quaterniond q(r);
  const bool supported=!policy["gnss_fallback_on_rejection"].get<bool>()||fallback_ok;
  const bool continuous=!supported||check_output_join(t,p,q,true);
  J info={{"position_std_m",n["ecef_std_m"]},{"yaw_std_deg",protocol["heading"]["std_deg"]},
   {"tilt",last_tilt?"held_from_last_fused_pose":"level"}};
  info["continuous"]=continuous;
  info["velocity_valid"]=velocity_valid;info["velocity_source"]=velocity_valid?"receiver":"position_difference";
  if(!gnss_only){
   if(active_gap){
    gaps.back().end=t;log("imu_loss_interval",{{"start_ns",gaps.back().start},{"end_ns",t},
     {"duration_s",(t-gaps.back().start)*1e-9},{"treatment","gnss_only_after_reset"},{"state_preserved",false}});
    inc("long_imu_gaps");last_gap_end=t;active_gap=long_gap=false;
   }
   inc("gnss_only_intervals");J data=info;data.update({{"stamp_ns",t},{"chain",chain}});log("gnss_only_start",data);
  }else if(join_ok&&continuous&&supported&&gnss_pose.quality.value("supported",false)&&t>gnss_pose.t&&t-gnss_pose.t<=ns(policy["gnss_only_bridge_max_s"])){
   I64 step=ns(policy["gnss_only_output_s"]);
   for(I64 ti=gnss_pose.t+step;ti<t;ti+=step){
    double w=double(ti-gnss_pose.t)/(t-gnss_pose.t);
    J between=info;between["velocity_valid"]=velocity_valid&&gnss_pose.quality.value("velocity_valid",false);
    emit_gnss(ti,(1-w)*gnss_pose.p+w*p,(1-w)*gnss_pose.v+w*v,gnss_pose.q.slerp(w,q),between);
   }
  }
  emit_gnss(t,p,v,q,info);gnss_pose={t,chain,p,v,q,{{"supported",supported&&continuous&&join_ok},{"velocity_valid",velocity_valid}}};gnss_only=true;
 }

 void check_gnss_fallback(I64 t,const J& n,bool valid){
  fallback_ok=false;differenced_velocity.reset();
  if(!valid){raw_good=0;return;}
  Snapshot current;current.t=t;current.antenna=vec(n["position_enu_m"]);current.yaw=PI-n["heading_deg"].get<double>()*RAD;
  const V3 reported=vec(n["ecef_std_m"]);
  bool precise=reported.allFinite()&&reported.minCoeff()>0&&reported.maxCoeff()<=policy["max_horizontal_std_m"].get<double>();
  bool continuous=false;
  if(raw_anchor){
   double dt=(t-raw_anchor->t)*1e-9;
   continuous=dt>0&&dt<=policy["gnss_max_age_s"].get<double>()&&
    (current.antenna-raw_anchor->antenna).norm()<=policy["gnss_fallback_position_slack_m"].get<double>()+policy["gnss_fallback_speed_bound_mps"].get<double>()*dt&&
    std::abs(wrap(current.yaw-raw_anchor->yaw))/RAD<=policy["rejoin_yaw_base_deg"].get<double>()+policy["rejoin_yaw_rate_limit_deg_s"].get<double>()*dt;
   if(continuous)differenced_velocity=(current.antenna-raw_anchor->antenna)/dt;
  }
  raw_good=precise?(continuous?raw_good+1:1):0;raw_anchor=current;
  fallback_ok=raw_good>=policy["initial_good_fixes"].get<int>();
 }
 void process(I64 t,const std::vector<Event>& group){
  last_event=t;bool observed=false;
  for(const auto& e:group)max_dependency=std::max(max_dependency,e.arrival);
  if(last_imu>=0&&t-last_imu>gap){
   if(gnss_priority&&(!filter||gnss_only)){if(filter)reset_gap(t);else warm_reset();}
   else{if(!active_gap)begin_gap();if(t-last_imu>ns(policy["short_imu_gap_max_s"]))long_reset(t);}
  }
  predict_to(t);
  for(const auto& e:group){
   if(e.kind==0){
    if(active_gap){
     gaps.back().end=t;inc(long_gap?"long_imu_gaps":"short_imu_gaps");
     log("imu_loss_interval",{{"start_ns",gaps.back().start},{"end_ns",t},{"duration_s",(t-gaps.back().start)*1e-9},
       {"treatment",long_gap?"reset_and_rejoin_gate":"bounded_prediction_map_forbidden"},{"state_preserved",!long_gap}});
     last_gap_end=t;active_gap=long_gap=false;
    }
    inc("imu_processed");if(last_imu<0)first_imu=t;
    if(!filter_warm){
     for(size_t s=0;s<sos.size()/6;s++)for(int z=0;z<2;z++)for(int c=0;c<6;c++)zi[s*12+z*6+c]=zi_base[s*2+z]*e.x[c];
     filter_warm=true;
    }
    sos_one(sos.data(),int(sos.size()/6),zi.data(),e.x.data(),filtered.data());
    latest=e;last_imu=t;continue;
   }
   inc("gnss_processed");J n=e.nav;
   V3 geo(n["latitude_deg"],n["longitude_deg"],n["ellipsoid_height_m"]);
   bool good_position=n["source_time_valid"].get<bool>()&&n["position_type"].get<int>()==4&&n["satellites_used"].get<int>()>0&&geo.allFinite();
   bool good_heading=n["source_time_valid"].get<bool>()&&n["heading_flag_raw"].get<int>()==4&&n["satellites_used"].get<int>()>0&&std::isfinite(n["heading_deg"].get<double>());
   V3 vel=vec(n["velocity_enu_mps"]),std=vec(n["velocity_std_mps"]);
   bool good_velocity=vel.allFinite()&&std.allFinite()&&std.minCoeff()>=0&&std.maxCoeff()<=.5;
   if(good_position){if(!origin_ready)set_origin(geo);n["position_enu_m"]=arr(ecef_to_enu*(ecef(geo)-origin_ecef));}
   else inc("invalid_gnss");
   bool accepted=good_position&&good_velocity;
   n["velocity_valid"]=good_velocity;
   check_gnss_fallback(t,n,good_position&&good_heading);
   if(!filter){
    bool eligible=first_imu>=0&&t-first_imu>=500000000LL&&last_imu>=0&&t-last_imu<=gap&&accepted&&good_heading;
    if(eligible){
     M3 r=latest.q.normalized().toRotationMatrix();V3 f=r*forward;
     double target=PI-n["heading_deg"].get<double>()*RAD;
     r=(rot(V3(0,0,wrap(target-std::atan2(f.y(),f.x()))))*r).eval();
     V3 p=vec(n["position_enu_m"])-r*lever,v=vel-r*latest.x.head<3>().cross(lever);
     filter=std::make_unique<Filter>(p,v,r,protocol);state_time=t;last_output=t-100000000LL;
     inc("initializations");observed=true;last_position=last_heading=t;good=1;check_rejoin(t);
     log("quality_initialization",{{"stamp_ns",t},{"chain",chain},{"join_ok",join_ok}});
     if(gnss_only)gnss_pose_update(t,n);
    }else if(gnss_priority&&good_position&&good_heading)gnss_pose_update(t,n);
    continue;
   }
   Snapshot before=snapshot(t);bool position_used=false,heading_used=false;
   bool split=policy["independent_observations"];
   if(accepted||(split&&(good_position||good_velocity))){
    J safe=n;if(!good_velocity)safe["velocity_std_mps"]=arr(V3::Constant(.5));
    J cov=filter->covariance(safe);V6 measurement=filter->observation(filtered.head<3>()).first;
    if(good_position)measurement.head<3>()=vec(n["position_enu_m"]);if(good_velocity)measurement.tail<3>()=vel;
    J result=split?filter->update_split(measurement,filtered.head<3>(),good_position,good_velocity):filter->update(measurement,filtered.head<3>());
    position_used=result["used"];
    observed=true;inc(position_used?"updates_used":"updates_rejected");
    result.update({{"stamp_ns",t},{"quality",cov},{"measurement",J::array()}});
    for(double v:measurement)result["measurement"].push_back(v);log("gnss_position_velocity",result);
    if(position_used)last_position=t;
   }
   if(good_heading){
    double hdop=n["hdop"],factor=std::isfinite(hdop)&&hdop>0?std::clamp(hdop/1.5,1.,5.):1.;
    J result=filter->update_heading(n["heading_deg"],protocol["heading"]["std_deg"].get<double>()*factor);
    heading_used=result["used"];inc(heading_used?"heading_used":"heading_rejected");
    result.update({{"stamp_ns",t},{"corrected_heading_deg",n["heading_deg"]}});log("gnss_heading",result);observed=true;
    if(heading_used)last_heading=t;
   }else inc("heading_invalid");
   Snapshot after=snapshot(t);double correction=(after.antenna-before.antenna).head<2>().norm(),hc=std::abs(wrap(after.yaw-before.yaw))/RAD;
   if(correction>policy["max_single_position_correction_m"].get<double>()||hc>policy["max_single_heading_correction_deg"].get<double>()){
    if(trusted){
     inc("large_correction_blocks");if(gnss_priority)degrade("large_gnss_correction");else join_ok=false;
     log("map_join_blocked",{{"stamp_ns",t},{"position_correction_m",correction},{"heading_correction_deg",hc},{"permanent",!gnss_priority}});
    }
   }
   if(position_used&&heading_used&&!active_gap)good++;
   else if(!gnss_priority||!policy["independent_observations"].get<bool>()||good<required)degrade("gnss_or_heading_rejected");
   // An observation can be rejected while the predicted state still meets its age/covariance budget.
   Eigen::SelfAdjointEigenSolver<M15> eigen(filter->P,Eigen::EigenvaluesOnly);
   if(eigen.info()!=Eigen::Success||eigen.eigenvalues()[0]<-1e-8)throw std::runtime_error("Invalid navigation covariance");
   if(gnss_priority&&policy["gnss_fallback_on_rejection"].get<bool>()&&fallback_ok&&!quality()["map_eligible"].get<bool>()&&!gnss_only)
    log("gnss_fallback_on_filter_quality",{{"stamp_ns",t},{"reason",quality()["reason"]},{"consistent_fixes",raw_good}});
   bool takeover=gnss_priority&&policy["gnss_fallback_on_rejection"].get<bool>()&&fallback_ok&&!quality()["map_eligible"].get<bool>();
   if((gnss_only||takeover)&&good_position&&good_heading){
    gnss_pose_update(t,n);
    const V3 fused_center=filter->p+filter->r*center_lever;
    const V3 gnss_center=gnss_pose.p+gnss_pose.q*center_lever;
    if(gnss_only&&gnss_pose.quality.value("supported",false)&&quality()["map_eligible"].get<bool>()&&good>=policy["gnss_rejoin_good_fixes"].get<int>()&&
       (fused_center-gnss_center).norm()<=policy["max_single_position_correction_m"].get<double>()&&
       std::abs(wrap(filter->heading().first-(PI-n["heading_deg"].get<double>()*RAD)))/RAD<=policy["max_single_heading_correction_deg"].get<double>()){
     log("gnss_only_end",{{"stamp_ns",t},{"chain",chain}});gnss_only=false;
    }
   }
  }
  I64 period=ns(1./cfg.value("pose_output_hz",50.));
  if(filter&&!gnss_only&&last_output!=t&&(t-last_output>=period||observed))emit();
 }
 J quality()const{
  Eigen::Matrix<double,15,1> std=filter->P.diagonal().cwiseMax(0.).cwiseSqrt();
  auto h=filter->heading().second;double yaw_std=std::sqrt(std::max(0.,(h*filter->P*h.transpose())(0,0)))/RAD;
  double pa=last_position<0?INFINITY:(state_time-last_position)*1e-9,ha=last_heading<0?INFINITY:(state_time-last_heading)*1e-9;
  std::string reason;
  if(!join_ok)reason="rejoin_refused_new_map_required";
  else if(active_gap)reason="unsupported_imu_interval";
  else if(good<required)reason=recovery;
  else if(last_gap_end>=0&&state_time-last_gap_end<ns(policy["recovery_continuous_imu_s"]))reason="waiting_continuous_imu";
  else if(pa>policy["gnss_max_age_s"].get<double>())reason="stale_gnss";
  else if(ha>policy["heading_max_age_s"].get<double>())reason="stale_heading";
  else if(std.head<2>().maxCoeff()>policy["max_horizontal_std_m"].get<double>()||std[2]>policy["max_vertical_std_m"].get<double>()||
    std.segment<3>(6).maxCoeff()/RAD>policy["max_attitude_std_deg"].get<double>()||yaw_std>policy["max_yaw_std_deg"].get<double>())reason="covariance_exceeds_limit";
  else reason="ready";
  double bridge=policy["imu_bridge_max_s"];
  bool bridging=gnss_priority&&bridge>0&&(reason=="stale_gnss"||reason=="stale_heading")&&std::max(pa,ha)<=bridge;
  I64 fix=last_position>=0&&last_heading>=0?std::min(last_position,last_heading):0;
  return {{"schema","autohar.pose_quality.v1"},{"stamp_ns",state_time},{"chain",chain},{"map_eligible",reason=="ready"},{"reason",reason},
   {"drive_eligible",reason=="ready"||bridging},{"mode",bridging?"imu_bridge":"fused"},{"gnss_fix_stamp_ns",fix},
   {"imu_bridge_until_ns",bridging?fix+ns(bridge):0},{"position_std_m",arr(std.head<3>())},{"rotation_std_deg",arr(std.segment<3>(6)/RAD)},
   {"yaw_std_deg",yaw_std},{"gnss_age_s",last_position<0?J():J(pa)},{"heading_age_s",last_heading<0?J():J(ha)},
   {"consecutive_good_fixes",good},{"required_good_fixes",required},{"join_ok",join_ok},{"covariance_kind","ESKF estimate, not independent accuracy"}};
 }
 void emit(){
  if(gnss_only)return;
  Eigen::Quaterniond q(filter->r);q.normalize();
  J quality_value=quality();
  if(gnss_priority&&quality_value["map_eligible"].get<bool>()){
   check_output_join(state_time,filter->p,q);
   if(!join_ok)quality_value=quality();
  }
  record({state_time,chain,filter->p,filter->v,q,quality_value},filter->ba,filter->bg);
  if(quality_value["map_eligible"].get<bool>())trusted=snapshot(state_time);
  if(gnss_priority&&quality_value["map_eligible"].get<bool>())last_tilt=angles_zyx(filter->r*mount.transpose());
  I64 cutoff=state_time-11000000000LL;while(!gaps.empty()&&gaps.front().end>=0&&gaps.front().end<cutoff)gaps.pop_front();
 }
};
inline J reference_state(const Pose& pose,const J& cfg){
 M3 r=pose.q.toRotationMatrix(),mount=mat3(cfg["cpp_mount_rotation"]);V3 p=pose.p,ant=p+r*vec(cfg["imu_to_left_antenna_m"]);
 J points={{"imu",arr(p)},{"lidar",arr(p+r*vec(cfg["lidar_in_imu_m"]))},{"antenna",arr(ant)}};
 J labels={{"imu","IMU 原点"},{"lidar","雷达原点"},{"antenna","左天线（融合推算）"}},geometry=nullptr;
 if(cfg.contains("vehicle_geometry")){
  auto vehicle=cfg["vehicle_geometry"];V3 center=p+r*vec(vehicle["imu_to_track_contact_midpoint_m"]);
  M3 rc=r*mat3(vehicle["rotation_C_from_IMU"]).transpose();J polygons=J::object();
  for(auto it=vehicle["polygons_C_m"].begin();it!=vehicle["polygons_C_m"].end();++it){
   polygons[it.key()]=J::array();for(const auto& v:it.value())polygons[it.key()].push_back(arr(center+rc*vec(v)));
  }
  geometry={{"reference_frame","track_contact_midpoint_ground_flu"},{"center_enu_m",arr(center)},{"rotation_world_from_C",matrix3(rc)},
    {"polygons_enu_m",polygons},{"source_measurement_sha256",vehicle["input_sha256"]},
    {"geometry_kind","measured ground footprint and cutting line; not collision costmap"}};
  points["vehicle"]=arr(center);points["cutter"]=arr(p+r*vec(cfg["imu_to_cutter_m"]));
  labels["vehicle"]="车辆接地中心 C";labels["cutter"]="刀刃中心";
 }
 J offsets=J::object();for(auto it=points.begin();it!=points.end();++it)offsets[it.key()]=arr(vec(it.value())-ant);
 V3 forward=r*mount.transpose()*V3(1,0,0);
 return {{"stamp_ns",pose.t},{"stamp_ns_text",std::to_string(pose.t)},{"chain",pose.chain},{"frame_id",cfg["frame_id"]},
  {"yaw_rad",std::atan2(forward.y(),forward.x())},{"points",points},{"offset_from_antenna_enu",offsets},{"labels",labels},
  {"vehicle_geometry",geometry},{"reference_schema","autohar.rigid_reference.v1"},
  {"antenna_kind","estimated from the fused IMU pose; not an independent GNSS measurement"}};
}
} // namespace autohar_nav
