// CPU-only incremental map. Scalar equations match semantic_v3.py and HarvestMap.
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <array>
#include <string>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <cstring>
using Key=uint64_t;
constexpr int U=65535,UF=1,UNC=2,CON=4,PEND=8,AGE=16,CLEAR=64;
constexpr int64_t B=1<<20,M=(1<<21)-1;
Key key(int64_t x,int64_t y,int64_t z){if(x<-B||x>=B||y<-B||y>=B||z<-B||z>=B)throw std::runtime_error("voxel range");return (uint64_t(x+B)<<42)|(uint64_t(y+B)<<21)|uint64_t(z+B);}
std::array<int32_t,3> unpack(Key k){return {int32_t(int64_t(k>>42)-B),int32_t(int64_t((k>>21)&M)-B),int32_t(int64_t(k&M)-B)};}
struct Source{int64_t frame=-1,point=-1,time=-1,u=-1,v=-1;};
struct S {double p[4]={},latest[4]={},mass=0,point[3]={};int semantic=U,stable=U,flags=UF;
 int64_t first=-1,last=-1,valid=-1,stable_time=-1,clear=-1,pending=-1,chain=0;uint32_t count=0,switches=0;bool active=true;Source first_src,last_src,stable_src;};
struct G {float first[4]={},point[4]={};uint32_t rgb=0x737d8b;int64_t first_ns=-1,last_ns=-1,clear_ns=-1;int votes=0;bool active=true;};
struct Sum {double xyz[4]={};int n=0;};
struct Input {const float* geom;const double* origins;int64_t ng;
 const int64_t* keys;const double* prob;const double* xyz;const int64_t* sources;int64_t ns;
 const int64_t* xykeys;const double* xyprob;const double* xyxyz;const int64_t* xysources;int64_t nxy;
 const float* visible;const uint8_t* rgb;int64_t nv;
 int64_t stamp,chain,frame;};
#pragma pack(push,1)
struct Delta {float x,y,z;uint16_t semantic;float confidence;uint16_t flags;uint8_t active,layer;int32_t kx,ky,kz;uint32_t rgb;float observed_s;};
struct Export {int32_t kx,ky,kz;uint8_t layer,active;uint16_t semantic,stable,flags;float point[4];uint32_t rgb;
 float confidence;double p[4],latest[4],mass,semantic_point[3];int64_t first,last,valid,stable_time,clear,pending,chain;
 uint32_t count,switches;Source first_src,last_src,stable_src;};
#pragma pack(pop)
struct Map {
 double voxel=.25,cell=.5,range=50,conf=.5,margin=.1,mass_cap=2,half=1,reset=5,pending_limit=.75,min_weight=.05;
 int rays=512,confirm=3,max_voxels=2000000;int64_t start=0,last=-1;
 std::unordered_map<Key,G> geometry;std::unordered_map<Key,S> semantics,planar;
 std::vector<Delta> deltas;std::vector<Export> exported;std::string error;
 uint64_t frames=0,observations=0,switches=0,clears=0,resets=0,reactivations=0;
 std::unordered_set<Key> changed,xychanged;std::vector<Key> removed;
 Key xyzkey(const double* p){return key(std::floor(p[0]/voxel),std::floor(p[1]/voxel),std::floor(p[2]/voxel));}
 void geometry_step(const Input& in){
  std::unordered_map<Key,Sum> hits;hits.reserve(in.ng);
  for(int64_t i=0;i<in.ng;i++){const float* p=in.geom+4*i;Key k=key(std::floor(p[0]/voxel),std::floor(p[1]/voxel),std::floor(p[2]/voxel));auto& v=hits[k];for(int c=0;c<4;c++)v.xyz[c]+=p[c];v.n++;}
  std::unordered_set<Key> free;free.reserve(rays*200);int n=std::min<int64_t>(in.ng,rays);double step=voxel*.5;
  for(int j=0;j<n;j++){
   int64_t i=n==1?0:int64_t(double(j)*double(in.ng-1)/double(n-1));const float* p=in.geom+4*i;const double* o=in.origins+3*i;
   double v[3]={p[0]-o[0],p[1]-o[1],p[2]-o[2]};double length=std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);double stop=std::min(length-2*voxel,range);
   for(double d=step;d<stop;d+=step){double pos[3];for(int c=0;c<3;c++)pos[c]=o[c]+v[c]/std::max(length,1e-12)*d;free.insert(xyzkey(pos));}
  }
  for(Key k:free){auto it=geometry.find(k);if(it!=geometry.end()&&it->second.active&&!hits.count(k)){
   G& g=it->second;if(++g.votes>=confirm){g.active=false;g.votes=0;g.clear_ns=in.stamp;removed.push_back(k);changed.insert(k);clears++;
    auto s=semantics.find(k);if(s!=semantics.end())s->second.active=false,s->second.clear=in.stamp;}
  }}
  for(auto& pair:hits){Key k=pair.first;auto found=geometry.find(k);bool fresh=found==geometry.end();if(fresh&&geometry.size()>=size_t(max_voxels))throw std::runtime_error("map voxel bound");
   G& g=geometry[k];Sum& h=pair.second;for(int c=0;c<4;c++){g.point[c]=float(h.xyz[c]/h.n);if(fresh)g.first[c]=g.point[c];}
   if(fresh)g.first_ns=in.stamp;g.last_ns=in.stamp;g.active=true;g.votes=0;changed.insert(k);
  }
  for(int64_t i=0;i<in.nv;i++){const float* p=in.visible+4*i;Key k=key(std::floor(p[0]/voxel),std::floor(p[1]/voxel),std::floor(p[2]/voxel));auto it=geometry.find(k);
   if(it!=geometry.end()){const uint8_t* c=in.rgb+3*i;it->second.rgb=(uint32_t(c[0])<<16)|(uint32_t(c[1])<<8)|c[2];}
  }
 }
 void semantic_step(std::unordered_map<Key,S>& map,const int64_t* keys,const double* prob,const double* xyz,const int64_t* sources,int64_t n,const Input& in,bool xy){
  for(int64_t i=0;i<n;i++){
   Key k=key(keys[3*i],keys[3*i+1],keys[3*i+2]);auto pair=map.emplace(k,S{});S& r=pair.first->second;bool fresh=pair.second;
   if(r.last==in.stamp)continue;
   const double* p=prob+4*i;Source src{in.frame,sources[5*i],sources[5*i+1],sources[5*i+2],sources[5*i+3]};
   if(fresh){r.first=in.stamp;r.chain=in.chain;r.first_src=src;}
   double dt=r.last<0?0:double(in.stamp-r.last)/1e9;bool reset=r.chain!=in.chain||dt>this->reset||!r.active;
   double oldmass=reset?0:std::min(mass_cap,r.mass)*std::exp2(-dt/half);double maxp=*std::max_element(p,p+4);double weight=std::max(min_weight,(maxp-.25)/.75);
   double post[4];for(int c=0;c<4;c++)post[c]=(r.p[c]*oldmass+p[c]*weight)/(oldmass+weight);
   int latest=int(std::max_element(p,p+4)-p),winner=int(std::max_element(post,post+4)-post);
   double second=-1,ps=-1;for(int c=0;c<4;c++){if(c!=winner)second=std::max(second,post[c]);if(c!=latest)ps=std::max(ps,p[c]);}
   bool strong=post[winner]>=conf&&post[winner]-second>=margin;bool latest_strong=p[latest]>=conf&&p[latest]-ps>=margin;
   if(reset){resets++;r.pending=-1;}int flags=latest_strong?0:UNC;bool disagreement=latest_strong&&latest!=winner;
   if(disagreement){flags|=CON|PEND;if(r.pending<0)r.pending=in.stamp;}else if(latest_strong)r.pending=-1;
   bool timeout=r.pending>=0&&double(in.stamp-r.pending)/1e9>pending_limit;int label=strong&&!timeout?winner:U;
   if(label==U)flags|=UF|UNC;if(!r.active)reactivations++;
   if(label!=r.semantic&&label!=U&&r.semantic!=U)r.switches++,switches++;
   r.semantic=label;r.mass=std::min(mass_cap,oldmass+weight);std::copy(post,post+4,r.p);std::copy(p,p+4,r.latest);
   r.flags=flags;r.last=in.stamp;r.chain=in.chain;r.active=true;r.last_src=src;r.count++;std::copy(xyz+3*i,xyz+3*i+3,r.point);
   if(latest_strong)r.valid=in.stamp;if(label!=U&&latest_strong&&!disagreement){r.stable=label;r.stable_time=in.stamp;r.stable_src=src;}
   if(xy)xychanged.insert(k);else changed.insert(k);observations++;
  }
 }
 uint32_t color(int s){const uint32_t p[5]={0x2ea043,0x377eb8,0xe6ae2d,0xdc3c46,0x737d8b};return p[s==U?4:s];}
 void append_delta(Key k,bool xy){
  auto coords=unpack(k);auto& sm=xy?planar:semantics;auto si=sm.find(k);S* s=si==sm.end()?nullptr:&si->second;G* g=nullptr;
  auto gi=geometry.find(k);if(gi!=geometry.end())g=&gi->second;
  bool active=xy?(s&&s->active):(g&&g->active);int lab=s?s->semantic:U;int flags=s?s->flags:UF;if(!active)flags|=CLEAR;
  Delta d{};d.kx=coords[0];d.ky=coords[1];d.kz=coords[2];d.layer=xy;d.active=active;d.semantic=lab;d.flags=flags;
  d.confidence=s?float(*std::max_element(s->p,s->p+4)):0;
  if(active&&s&&!s->active){d.semantic=U;d.confidence=0;d.flags|=UF|UNC;}
  if(xy){d.x=(coords[0]+.5)*voxel;d.y=(coords[1]+.5)*voxel;d.z=s?s->point[2]:0;d.rgb=color(lab);}
  else{d.x=g?g->point[0]:(coords[0]+.5)*voxel;d.y=g?g->point[1]:(coords[1]+.5)*voxel;d.z=g?g->point[2]:(coords[2]+.5)*voxel;d.rgb=g?g->rgb:color(U);}
  d.observed_s=float(double((s?s->last:last)-start)/1e9);deltas.push_back(d);
 }
 void update(const Input& in){
  if(in.stamp<=last)throw std::runtime_error("duplicate/out-of-order map timestamp");
  changed.clear();xychanged.clear();removed.clear();deltas.clear();geometry_step(in);
  semantic_step(semantics,in.keys,in.prob,in.xyz,in.sources,in.ns,in,false);
  semantic_step(planar,in.xykeys,in.xyprob,in.xyxyz,in.xysources,in.nxy,in,true);
  for(Key k:removed){auto coords=unpack(k);Key xy=key(coords[0],coords[1],0);auto it=planar.find(xy);
   if(it!=planar.end()&&!xychanged.count(xy)&&xyzkey(it->second.point)==k){it->second.active=false;it->second.clear=in.stamp;xychanged.insert(xy);}}
  last=in.stamp;frames++;deltas.reserve(changed.size()+xychanged.size());for(Key k:changed)append_delta(k,false);for(Key k:xychanged)append_delta(k,true);
 }
 void append_export(Key k,bool xy){
  Export o{};auto c=unpack(k);o.kx=c[0];o.ky=c[1];o.kz=c[2];o.layer=xy;
  auto& sm=xy?planar:semantics;auto si=sm.find(k);S* s=si==sm.end()?nullptr:&si->second;
  auto gi=geometry.find(k);G* g=gi==geometry.end()?nullptr:&gi->second;o.active=xy?(s&&s->active):(g&&g->active);
  if(xy){o.point[0]=(c[0]+.5)*voxel;o.point[1]=(c[1]+.5)*voxel;o.point[2]=s?s->point[2]:0;o.rgb=color(s?s->semantic:U);}
  else if(g){std::copy(g->point,g->point+4,o.point);o.rgb=g->rgb;}
  o.semantic=s?s->semantic:U;o.stable=s?s->stable:U;o.flags=s?s->flags:UF;
  o.first=o.last=o.valid=o.stable_time=o.clear=o.pending=-1;
  if(s){std::copy(s->p,s->p+4,o.p);std::copy(s->latest,s->latest+4,o.latest);std::copy(s->point,s->point+3,o.semantic_point);
   o.mass=s->mass;o.first=s->first;o.last=s->last;o.valid=s->valid;o.stable_time=s->stable_time;o.clear=s->clear;o.pending=s->pending;o.chain=s->chain;
   o.count=s->count;o.switches=s->switches;o.first_src=s->first_src;o.last_src=s->last_src;o.stable_src=s->stable_src;
   o.confidence=float(*std::max_element(s->p,s->p+4));if(double(last-(s->valid>=0?s->valid:s->first))/1e9>30)o.flags|=AGE;}
  if(!o.active)o.flags|=CLEAR;
  if(o.active&&s&&!s->active){o.semantic=U;o.confidence=0;o.flags|=UF|UNC;}
  exported.push_back(o);
 }
};
extern "C" {
// Same lexicographic voxel/pixel order and first input representative as NumPy unique.
// Keep sum order unchanged so duplicates cannot gain weight or change provenance.
int64_t map_aggregate(int64_t n, const int64_t* keys, const int64_t* pixels, const double* probability,
                      int64_t* out_keys, double* mean, int64_t* count, int64_t* representative) {
 try {
  std::vector<int64_t> order(n);
  for(int64_t i=0;i<n;++i)order[i]=i;
  auto same_key=[&](int64_t a,int64_t b){
   for(int c=0;c<3;++c)if(keys[3*a+c]!=keys[3*b+c])return false;
   return true;
  };
  std::sort(order.begin(),order.end(),[&](int64_t a,int64_t b){
   for(int c=0;c<3;++c)if(keys[3*a+c]!=keys[3*b+c])return keys[3*a+c]<keys[3*b+c];
   for(int c=0;c<2;++c)if(pixels[2*a+c]!=pixels[2*b+c])return pixels[2*a+c]<pixels[2*b+c];
   return a<b;
  });
  int64_t groups=0,previous=-1;
  for(int64_t i:order){
   bool same=previous>=0&&same_key(i,previous);
   if(same&&pixels[2*i]==pixels[2*previous]&&pixels[2*i+1]==pixels[2*previous+1])continue;
   if(!same){
    std::copy(keys+3*i,keys+3*i+3,out_keys+3*groups);
    representative[groups]=i;count[groups]=0;
    std::fill(mean+4*groups,mean+4*groups+4,0.);
    ++groups;
   }
   for(int c=0;c<4;++c)mean[4*(groups-1)+c]+=probability[4*i+c];
   ++count[groups-1];previous=i;
  }
  for(int64_t g=0;g<groups;++g)for(int c=0;c<4;++c)mean[4*g+c]/=count[g];
  return groups;
 }catch(...){return -1;}
}
void* map_create(const double* p,int64_t start){try{auto* m=new Map;m->voxel=p[0];m->cell=p[1];m->rays=int(p[2]);m->confirm=int(p[3]);m->range=p[4];m->max_voxels=int(p[5]);m->conf=p[6];m->margin=p[7];m->mass_cap=p[8];m->half=p[9];m->reset=p[10];m->pending_limit=p[11];m->min_weight=p[12];m->start=start;return m;}catch(...){return nullptr;}}
void map_destroy(void* p){delete static_cast<Map*>(p);}
int map_update(void* p,const Input* in){auto* m=static_cast<Map*>(p);try{m->update(*in);return 0;}catch(const std::exception& e){m->error=e.what();return -1;}}
const char* map_error(void* p){return static_cast<Map*>(p)->error.c_str();}
const void* map_delta(void* p,int64_t* n){auto* m=static_cast<Map*>(p);*n=m->deltas.size();return m->deltas.data();}
const void* map_export(void* p,int64_t* n){auto* m=static_cast<Map*>(p);m->exported.clear();m->exported.reserve(m->geometry.size()+m->planar.size());for(auto& x:m->geometry)m->append_export(x.first,false);for(auto& x:m->planar)m->append_export(x.first,true);*n=m->exported.size();return m->exported.data();}
void map_stats(void* p,int64_t* a){auto* m=static_cast<Map*>(p);a[0]=m->frames;a[1]=m->geometry.size();a[2]=m->semantics.size();a[3]=m->planar.size();a[4]=m->observations;a[5]=m->switches;a[6]=m->clears;a[7]=m->resets;a[8]=m->reactivations;}
int map_delta_size(){return sizeof(Delta);}int map_export_size(){return sizeof(Export);}
}
