// Numerical and message-independent part of the measured GNSS/IMU navigation.
// Port of heading_filter.py / inertial_filter.py; no parameter tuning.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <nlohmann/json.hpp>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <queue>
#include <stdexcept>
#include <vector>
namespace autohar_nav {
using J=nlohmann::json;
using V3=Eigen::Vector3d;
using V6=Eigen::Matrix<double,6,1>;
using M3=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using M15=Eigen::Matrix<double,15,15,Eigen::RowMajor>;
using M6=Eigen::Matrix<double,6,6>;
using H6=Eigen::Matrix<double,6,15>;
using H1=Eigen::Matrix<double,1,15>;
using I64=int64_t;
constexpr double PI=3.14159265358979323846, RAD=PI/180.;
extern "C" void eskf_predict(double*,double*,double*,double*,const double*,const double*,const double*,const double*,const double*,double);
extern "C" void sos_one(const double*,int,double*,const double*,double*);
inline I64 ns(double s){return std::llround(s*1e9);}
inline double wrap(double v){return std::atan2(std::sin(v),std::cos(v));}
inline V3 vec(const J& a){return {a.at(0).get<double>(),a.at(1).get<double>(),a.at(2).get<double>()};}
inline J arr(const V3& v){return J::array({v.x(),v.y(),v.z()});}
inline J quat(const Eigen::Quaterniond& q){return J::array({q.x(),q.y(),q.z(),q.w()});}
inline M3 skew3(const V3& v){M3 r;r<<0,-v.z(),v.y(),v.z(),0,-v.x(),-v.y(),v.x(),0;return r;}
inline M3 rot(const V3& v){double n=v.norm();return n>0?M3(Eigen::AngleAxisd(n,v/n).toRotationMatrix()):M3::Identity();}
inline M3 mat3(const J& a){M3 r;for(int i=0;i<3;i++)for(int j=0;j<3;j++)r(i,j)=a.at(i).at(j).get<double>();return r;}
inline J matrix3(const M3& m){J a=J::array();for(int i=0;i<3;i++)a.push_back(J::array({m(i,0),m(i,1),m(i,2)}));return a;}
inline V3 ecef(const V3& lla){
 double lat=lla.x()*RAD,lon=lla.y()*RAD,h=lla.z(),e2=6.6943799901413165e-3;
 double r=6378137./std::sqrt(1-e2*std::pow(std::sin(lat),2));
 return {(r+h)*std::cos(lat)*std::cos(lon),(r+h)*std::cos(lat)*std::sin(lon),(r*(1-e2)+h)*std::sin(lat)};
}
inline M3 enu_rotation(const V3& lla){
 double a=lla.x()*RAD,b=lla.y()*RAD;M3 r;
 r<<-std::sin(b),std::cos(b),0,-std::sin(a)*std::cos(b),-std::sin(a)*std::sin(b),std::cos(a),
     std::cos(a)*std::cos(b),std::cos(a)*std::sin(b),std::sin(a);return r;
}
inline V3 angles_zyx(const M3& r){
 // Same principal ZYX branch as scipy Rotation.as_euler, including held tilt.
 double pitch=std::asin(std::clamp(-r(2,0),-1.,1.));
 if(std::abs(std::cos(pitch))<1e-10)return {std::atan2(-r(0,1),r(1,1)),pitch,0.};
 return {std::atan2(r(1,0),r(0,0)),pitch,std::atan2(r(2,1),r(2,2))};
}
struct Event {
 I64 t=0,raw=0,arrival=0,sequence=0;
 int kind=0;
 Eigen::Quaterniond q=Eigen::Quaterniond::Identity();
 V6 x=V6::Zero();
 bool orientation_valid=true;
 J nav;
};
struct EventLater {
 bool operator()(const Event& a,const Event& b)const {
  if(a.t!=b.t)return a.t>b.t;if(a.kind!=b.kind)return a.kind>b.kind;return a.sequence>b.sequence;
 }
};
struct Filter {
 V3 p,v,ba=V3::Zero(),bg=V3::Zero(),lever,forward;
 M3 r;M15 P=M15::Zero(),Q=M15::Zero();M6 Rm=M6::Zero();
 J protocol;
 Filter(const V3& pos,const V3& vel,const M3& rotation,const J& pr):p(pos),v(vel),r(rotation),protocol(pr){
  lever=vec(pr["lever_arm_imu_to_left_antenna_m"]);forward=vec(pr["vehicle_forward_in_imu"]);
  auto s=pr["initial_std"];int offset=0;
  for(auto key:{"position_m","velocity_mps","rotation_deg","acc_bias_mps2","gyro_bias_radps"}){
   V3 v=vec(s[key]);if(std::string(key)=="rotation_deg")v*=RAD;
   for(int j=0;j<3;j++)P(offset+j,offset+j)=v[j]*v[j];offset+=3;
  }
  auto noise=pr["process_noise_density"];offset=3;
  for(auto key:{"acc","gyro","acc_bias_rw","gyro_bias_rw"}){
   double v=noise[key];for(int j=0;j<3;j++)Q(offset+j,offset+j)=v*v;offset+=3;
  }
 }
 void predict(const V3& acc,const V3& gyro,double dt){
  if(dt<=0)return;
  if(dt>protocol["max_imu_gap_s"].get<double>()+1e-10)throw std::runtime_error("Unbounded IMU prediction");
  eskf_predict(p.data(),v.data(),r.data(),P.data(),ba.data(),bg.data(),acc.data(),gyro.data(),Q.data(),dt);
 }
 std::pair<V6,H6> observation(const V3& gyro)const {
  V3 w=gyro-bg,d=w.cross(lever);V6 z;z<<p+r*lever,v+r*d;
  H6 h=H6::Zero();h.block<3,3>(0,0)=M3::Identity();h.block<3,3>(3,3)=M3::Identity();
  h.block<3,3>(0,6)=-r*skew3(lever);h.block<3,3>(3,6)=-r*skew3(d);h.block<3,3>(3,12)=r*skew3(lever);
  return {z,h};
 }
 std::pair<double,H1> heading()const {
  V3 f=r*forward;double d=f.x()*f.x()+f.y()*f.y();
  if(d<1e-8)throw std::runtime_error("Vehicle forward axis has no horizontal support");
  H1 h=H1::Zero();h.block<1,3>(0,6)=V3(-f.y(),f.x(),0).transpose()*(-r*skew3(forward))/d;
  return {std::atan2(f.y(),f.x()),h};
 }
 void inject(const Eigen::Matrix<double,15,1>& dx){
  p+=dx.segment<3>(0);v+=dx.segment<3>(3);r=(r*rot(dx.segment<3>(6))).eval();ba+=dx.segment<3>(9);bg+=dx.segment<3>(12);
 }
 void reset_covariance(const Eigen::Matrix<double,15,1>& dx){
  M15 reset=M15::Identity();reset.block<3,3>(6,6)-=.5*skew3(dx.segment<3>(6));
  P=(reset*P*reset.transpose()).eval();P=((P+P.transpose())*.5).eval();
 }
 J update(const V6& measurement,const V3& gyro){
  auto [predicted,h]=observation(gyro);V6 residual=measurement-predicted;M6 s=h*P*h.transpose()+Rm;
  auto lu=s.partialPivLu();double nis=residual.dot(lu.solve(residual));
  bool used=nis<=protocol["nis_gate_dof6"].get<double>();
  if(used){
   Eigen::Matrix<double,15,6> k=lu.solve(h*P).transpose();
   Eigen::Matrix<double,15,1> dx=k*residual;inject(dx);M15 a=M15::Identity()-k*h;
   P=(a*P*a.transpose()+k*Rm*k.transpose()).eval();reset_covariance(dx);
  }
  J pred=J::array();for(double v:predicted)pred.push_back(v);
  return {{"nis",nis},{"used",used},{"predicted",pred}};
 }

 J update_split(const V6& measurement,const V3& gyro,bool position_ok,bool velocity_ok){
  auto [predicted,h0]=observation(gyro);J blocks=J::array();bool accepted[2]{false,false};
  // Test both blocks against the same prior, so a bad velocity cannot veto position.
  for(int b=0;b<2;b++){
   Eigen::Matrix<double,3,15> h=h0.block<3,15>(3*b,0);
   V3 residual=measurement.segment<3>(3*b)-predicted.segment<3>(3*b);
   M3 s=h*P*h.transpose()+Rm.block<3,3>(3*b,3*b);
   double nis=residual.dot(s.ldlt().solve(residual));
   accepted[b]=(b==0?position_ok:velocity_ok)&&std::isfinite(nis)&&nis<=protocol.value("nis_gate_dof3",16.26623619623813);
   blocks.push_back({{"nis",std::isfinite(nis)?J(nis):J()},{"used",accepted[b]},{"residual",arr(residual)},{"innovation_std",arr(s.diagonal().cwiseSqrt())}});
  }
  for(int b=0;b<2;b++)if(accepted[b]){
   auto [pred,hfull]=observation(gyro);Eigen::Matrix<double,3,15> h=hfull.block<3,15>(3*b,0);
   M3 rm=Rm.block<3,3>(3*b,3*b),s=h*P*h.transpose()+rm;
   Eigen::Matrix<double,15,3> k=s.ldlt().solve(h*P).transpose();
   Eigen::Matrix<double,15,1> dx=k*(measurement.segment<3>(3*b)-pred.segment<3>(3*b));inject(dx);
   M15 a=M15::Identity()-k*h;P=(a*P*a.transpose()+k*rm*k.transpose()).eval();reset_covariance(dx);
  }
  J pred=J::array();for(double x:predicted)pred.push_back(x);
  return {{"used",accepted[0]},{"position_used",accepted[0]},{"velocity_used",accepted[1]},
          {"blocks",blocks},{"predicted",pred},{"gate","independent_position_velocity"}};
 }
 J update_heading(double degrees,double std){
  auto [pred,h]=heading();double residual=wrap(PI-degrees*RAD-pred),variance=std*std*RAD*RAD;
  double s=(h*P*h.transpose())(0,0)+variance,nis=residual*residual/s;
  bool used=std::isfinite(nis)&&nis<=protocol["heading"]["nis_gate_dof1"].get<double>();
  if(used){
   Eigen::Matrix<double,15,1> k=P*h.transpose()/s,dx=k*residual;inject(dx);
   M15 a=M15::Identity()-k*h;P=(a*P*a.transpose()+k*k.transpose()*variance).eval();reset_covariance(dx);
  }
  return {{"residual_deg",residual/RAD},{"nis",nis},{"used",used},{"std_deg",std},{"predicted_yaw_deg",pred/RAD}};
 }
 J covariance(const J& n){
  auto c=protocol["gnss_priority"];V3 floor=vec(c["position_std_floor_m"]),reported=vec(n["ecef_std_m"]);
  bool valid=reported.allFinite()&&(reported.array()>0).all()&&reported.maxCoeff()<100;
  M3 e=enu_rotation({n["latitude_deg"],n["longitude_deg"],0}),cov;
  if(valid)cov=e*reported.array().square().matrix().asDiagonal()*e.transpose();
  else cov=vec(c["position_std_fallback_m"]).array().square().matrix().asDiagonal();
  for(int i=0;i<3;i++)cov(i,i)+=std::max(0.,floor[i]*floor[i]-cov(i,i));
  double hdop=n["hdop"],factor=std::isfinite(hdop)&&hdop>0?std::clamp(hdop/c["hdop_reference"].get<double>(),1.,10.):1.;
  V3 vs=vec(n["velocity_std_mps"]).cwiseMax(vec(c["velocity_std_floor_mps"]));
  Rm.setZero();Rm.block<3,3>(0,0)=cov*factor*factor;
  for(int i=0;i<3;i++)Rm(i+3,i+3)=vs[i]*vs[i]*factor*factor;
  J stds=J::array();for(int i=0;i<6;i++)stds.push_back(std::sqrt(Rm(i,i)));
  return {{"reported_ecef_std_used",valid},{"hdop_factor",factor},{"std",stds}};
 }
};
struct Snapshot {
 I64 t=0;V3 antenna=V3::Zero(),velocity=V3::Zero(),tilt=V3::Zero();double yaw=0;
};
struct Pose {I64 t=0,chain=0;V3 p,v;Eigen::Quaterniond q;J quality;};
struct Gap {I64 start=-1,end=-1;};
} // namespace autohar_nav
