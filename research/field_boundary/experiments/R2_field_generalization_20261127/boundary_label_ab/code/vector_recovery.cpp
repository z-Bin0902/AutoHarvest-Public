// Scan-convert continuous annotation polygons only at observed one-pixel gaps.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using Span = std::pair<double,double>;
using Intervals = std::array<std::vector<Span>,4>;
struct Polygon { int label; std::vector<Span> points; };
int boundary_bit(int a,int b) {
    if (a>b) std::swap(a,b);
    if (a==0 && b==2) return 1;
    if ((a==0 && b==1)||(a==1 && b==2)) return 2;
    if ((a==0 || a==2) && b==3) return 4;
    return 0;
}
Intervals intersect(const std::vector<Polygon>& polygons,double scan,bool horizontal) {
    Intervals classes;
    for (const auto& poly : polygons) {
        std::vector<double> hits;
        auto previous=poly.points.back();
        for (auto current : poly.points) {
            double a=horizontal?previous.second:previous.first, b=horizontal?current.second:current.first;
            if ((a>scan)!=(b>scan)) {
                double u=horizontal?previous.first:previous.second, v=horizontal?current.first:current.second;
                hits.push_back(u+(scan-a)*(v-u)/(b-a));
            }
            previous=current;
        }
        std::sort(hits.begin(),hits.end());
        for (size_t j=1;j<hits.size();j+=2) classes[poly.label].emplace_back(hits[j-1],hits[j]);
    }
    for (auto& spans : classes) {
        std::sort(spans.begin(),spans.end());
        std::vector<Span> merged;
        for (auto span : spans) {
            if (!merged.empty() && span.first<=merged.back().second) {
                merged.back().second=std::max(span.second,merged.back().second);
            } else merged.push_back(span);
        }
        spans.swap(merged);
    }
    return classes;
}
bool agrees(const Intervals& spans,int axis,int a,int b,double tolerance) {
    int nl=0,nr=0;
    double left=0,right=0;
    for (auto s:spans[a]) if (s.first<axis-1 && std::abs(s.second-axis)<2) { ++nl;left=s.second; }
    for (auto s:spans[b]) if (s.second>axis+1 && std::abs(s.first-axis)<2) { ++nr;right=s.first; }
    if (nl!=1 || nr!=1 || std::abs(right-left)>tolerance) return false;
    const double lo=std::min(left,right),hi=std::max(left,right);
    for (int k=0;k<4;++k) if (k!=a && k!=b) {
        for (auto s:spans[k]) if (s.first<=hi && s.second>=lo) return false;
    }
    return true;
}
double orient(const double* a,const double* b,const double* c) {
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
}
}

extern "C" int proper_crossings(const double* xy,int n) {
    if (n<3) return 1;
    if (xy[0]==xy[2*n-2] && xy[1]==xy[2*n-1]) --n;
    for (int i=0;i<n;++i) for (int j=i+2;j<n;++j) {
        if (i==0 && j==n-1) continue;
        auto a=xy+2*i,b=xy+2*((i+1)%n),c=xy+2*j,d=xy+2*((j+1)%n);
        if (orient(a,b,c)*orient(a,b,d)<0 && orient(c,d,a)*orient(c,d,b)<0) return 1;
    }
    return 0;
}
extern "C" void recover_interfaces(const uint8_t* semantic,const uint8_t* source,const uint8_t* excluded,
    int width,int height,int bottom,const double* xy,const int32_t* ends,const int32_t* labels,
    int count,double tolerance,uint8_t* output) {
    std::vector<Polygon> polygons;
    int start=0;
    for (int k=0;k<count;++k) {
        Polygon p{labels[k],{}};
        for (int j=start;j<ends[k];++j) p.points.emplace_back(xy[2*j],xy[2*j+1]);
        start=ends[k];polygons.push_back(std::move(p));
    }
    for (bool horizontal:{true,false}) {
        int scans=horizontal?bottom:width;
        int axes=horizontal?width:bottom;
        int jump=horizontal?1:width;
        for (int line=1;line<scans-1;++line) {
            std::vector<int> candidates;
            for (int axis=1;axis<axes-1;++axis) {
                int i=horizontal?line*width+axis:axis*width+line;
                if (semantic[i]!=255 || source[i]!=255 || excluded[i]) continue;
                int a=semantic[i-jump],b=semantic[i+jump];
                if (a>=4 || b>=4 || a==b || !boundary_bit(a,b)) continue;
                if (source[i-jump]!=a || source[i+jump]!=b || excluded[i-jump] || excluded[i+jump]) continue;
                candidates.push_back(axis);
            }
            if (candidates.empty()) continue;
            const auto first=intersect(polygons,line,horizontal),second=intersect(polygons,line+.5,horizontal);
            for (int axis:candidates) {
                int i=horizontal?line*width+axis:axis*width+line;
                int a=semantic[i-jump],b=semantic[i+jump];
                if (agrees(first,axis,a,b,tolerance) && agrees(second,axis,a,b,tolerance))
                    output[i]|=boundary_bit(a,b);
            }
        }
    }
}
