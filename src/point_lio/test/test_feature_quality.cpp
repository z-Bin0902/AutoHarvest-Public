#include "feature_quality.hpp"
#include <iostream>
#include <limits>
using namespace pointlio_quality;
void require(bool value, const char *message) { if (!value) throw std::runtime_error(message); }
int main() {
    Options o; o.selection_enabled = true; o.diagnostics_enabled = true; o.min_matches = 6;
    const Eigen::Vector3d p(.1,.1,.1), n(0,0,1);
    Eigen::Matrix3d plane = Eigen::Matrix3d::Identity()-n*n.transpose();
    FeatureQuality q(o);
    q.beginFrame(3);
    require(q.select(0,p,n,0,plane)==1,"initial reliable plane");
    require(q.select(1,p,n,0,Eigen::Matrix3d::Identity())==0,"reject volumetric neighborhood");
    require(q.select(2,p,n,.2,plane)==0,"reject residual outlier");
    auto r=q.endFrame(); require(r.accepted==1 && r.rejected_shape==1 && r.rejected_residual==1,"rejection accounting");
    q.beginFrame(2);
    require(q.select(0,p,-n,.1,plane)>0,"normal sign invariant temporal support");
    const double w=q.select(1,p,n,.1,plane);
    require(std::abs(w*w-.5)<1e-12,"Huber information weight");q.endFrame();
    q.beginFrame(1);
    Eigen::Vector3d side(1,0,0);
    require(q.select(0,p,side,0,Eigen::Matrix3d::Identity()-side*side.transpose())==0,"changed surface normal rejected");
    require(q.endFrame().rejected_temporal==1,"temporal rejection count");
    Options three=o;three.min_frames=3;FeatureQuality count(three);
    count.beginFrame(100);
    for(int i=0;i<100;++i) count.select(i,p,n,0,plane);
    count.endFrame();count.beginFrame(0);count.endFrame();count.beginFrame(1);
    require(count.select(0,p,n,0,plane)==0,"one scan cannot count as many frames");count.endFrame();
    FeatureQuality expired(o);expired.beginFrame(1);expired.select(0,p,n,0,plane);expired.endFrame();
    for(int i=0;i<6;++i){expired.beginFrame(0);expired.endFrame();}
    expired.beginFrame(1);require(expired.select(0,p,n,0,plane)==0,"expired support rejected");expired.endFrame();
    // Pure planar geometry has three unobservable pose directions.
    FeatureQuality flat(o);flat.beginFrame(25);int i=0;
    for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y){
        Eigen::Vector3d v(x*5.,y*5.,-2.);double weight=flat.select(i,v,n,0,plane);
        flat.recordConstraint(i++,n,v,weight);
    }
    r=flat.endFrame();require(r.sufficient && r.weak_directions==3,"plane degeneracy rank");
    require(r.weak_axis_scores[0]>.99 && r.weak_axis_scores[1]>.99 && r.weak_axis_scores[5]>.99,"plane weak X/Y/yaw");
    // Three planes with distributed lever arms constrain all six pose axes.
    FeatureQuality full(o);full.beginFrame(75);i=0;
    for(int axis=0;axis<3;++axis)for(int x=-2;x<=2;++x)for(int y=-2;y<=2;++y){
        Eigen::Vector3d normal=Eigen::Vector3d::Unit(axis),v=normal*2.;
        v[(axis+1)%3]=x*5.;v[(axis+2)%3]=y*5.;
        auto cov=Eigen::Matrix3d::Identity()-normal*normal.transpose();
        double weight=full.select(i,v,normal,0,cov);full.recordConstraint(i++,normal,v,weight);
    }
    r=full.endFrame();require(r.sufficient && r.weak_directions==0,"multi-plane nondegenerate");
    FeatureQuality empty(o);empty.beginFrame(0);r=empty.endFrame();require(!r.sufficient,"empty is insufficient, not healthy");
    Options off=o;off.selection_enabled=false;FeatureQuality original(off);original.beginFrame(1);
    require(original.select(0,p,n,.5,Eigen::Matrix3d::Identity())==1,"disabled selection preserves baseline");
    Options invalid=o;invalid.rotation_scale_m=0;bool caught=false;
    try{FeatureQuality bad(invalid);}catch(const std::invalid_argument&){caught=true;}
    require(caught,"invalid normalization rejected");
    std::cout << "feature quality tests passed: shape, residual weights, temporal support, normal sign, expiry, degeneracy and disabled path\n";
}
