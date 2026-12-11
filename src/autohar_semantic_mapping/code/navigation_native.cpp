// Same midpoint integration and second-order covariance discretization as inertial_filter.py.
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <algorithm>
using M3=Eigen::Matrix<double,3,3,Eigen::RowMajor>;
using M15=Eigen::Matrix<double,15,15,Eigen::RowMajor>;
using V3=Eigen::Vector3d;
M3 skew(const V3& v){M3 s;s<<0,-v[2],v[1],v[2],0,-v[0],-v[1],v[0],0;return s;}
M3 rotation(const V3& v){double a=v.norm();return a>0?Eigen::AngleAxisd(a,v/a).toRotationMatrix():M3::Identity();}
extern "C" {
int transform_points(const int64_t* ts,const int64_t* chain,const double* pos,const double* quat,int64_t np,
 const float* points,const int64_t* times,int64_t n,const double* lever,const double* ril,float* world,double* origins){
 if(np<2)return 1;
 for(int64_t i=0;i<n;i++){
  int64_t t=times[i];if(t<ts[0]||t>ts[np-1])return 1;
  int64_t right=std::lower_bound(ts,ts+np,t)-ts,left=ts[right]==t?right:std::max<int64_t>(0,right-1),dt=ts[right]-ts[left];
  if(chain[left]!=chain[right]||dt>110000000)return 2;
  double w=dt?double(t-ts[left])/dt:0,sign=0;for(int c=0;c<4;c++)sign+=quat[4*left+c]*quat[4*right+c];sign=sign>=0?1:-1;
  double q[4],norm=0;for(int c=0;c<4;c++){q[c]=(1-w)*quat[4*left+c]+w*quat[4*right+c]*sign;norm+=q[c]*q[c];}
  norm=std::sqrt(norm);for(double& v:q)v/=norm;
  Eigen::Quaterniond rot(q[3],q[0],q[1],q[2]);V3 p;for(int c=0;c<3;c++)p[c]=(1-w)*pos[3*left+c]+w*pos[3*right+c];
  V3 lv=Eigen::Map<const V3>(lever),local=Eigen::Map<const M3>(ril)*Eigen::Map<const Eigen::Vector3f>(points+4*i).cast<double>();
  V3 o=p+rot*lv,v=p+rot*(local+lv);
  for(int c=0;c<3;c++){origins[3*i+c]=o[c];world[4*i+c]=float(v[c]);}world[4*i+3]=points[4*i+3];
 }return 0;
}
void eskf_predict(double* p0,double* v0,double* r0,double* P0,const double* ba,const double* bg,const double* acc,const double* gyro,const double* Q0,double dt){
 Eigen::Map<V3> p(p0),v(v0);Eigen::Map<M3> r(r0);Eigen::Map<M15> P(P0);Eigen::Map<const M15> Q(Q0);
 V3 f=Eigen::Map<const V3>(acc)-Eigen::Map<const V3>(ba),w=Eigen::Map<const V3>(gyro)-Eigen::Map<const V3>(bg);
 M3 rm=r*rotation(w*dt*.5);V3 aw=rm*f+V3(0,0,-9.81);p+=v*dt+.5*aw*dt*dt;v+=aw*dt;
 M15 F=M15::Zero();F.block<3,3>(0,3)=M3::Identity();F.block<3,3>(3,6)=-rm*skew(f);F.block<3,3>(3,9)=-rm;
 F.block<3,3>(6,6)=-skew(w);F.block<3,3>(6,12)=-M3::Identity();
 M15 phi=M15::Identity()+F*dt+.5*(F*F)*dt*dt,fq=F*Q;
 M15 qd=Q*dt+.5*(fq+fq.transpose())*dt*dt+(fq*F.transpose())*dt*dt*dt/3;
 M15 result=phi*P*phi.transpose()+qd;P=(result+result.transpose())*.5;r=(r*rotation(w*dt)).eval();
}
void sos_one(const double* sos,int sections,double* zi,const double* x,double* y){
 for(int c=0;c<6;c++){double value=x[c];for(int s=0;s<sections;s++){
  const double* b=sos+6*s;double* z=zi+12*s;double out=b[0]*value+z[c];
  z[c]=b[1]*value-b[4]*out+z[6+c];z[6+c]=b[2]*value-b[5]*out;value=out;
 }y[c]=value;}
}
}
