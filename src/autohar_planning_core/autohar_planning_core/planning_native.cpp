// Hot loops of planning_core.py in C++, loaded with ctypes by native.py (the semantic mapping's native modules follow
// the same pattern). Every function computes what its Python reference computes, with the same floating-point
// operations in the same order; built with -ffp-contract=off and without fast math, the results are bit-identical and
// the tests compare both. Python stays the reference: it runs whenever this library is unavailable.
//
//   pc_effective / pc_classes_at   PlanningGrid.effective / classes_at (HarvestGrid: executed passage)
//   pc_hits                        HardBoundary.hits
//   pc_cs_*                        the weighted hybrid A* of corner_search_steps (resumable for time slices)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

const double PI = 3.141592653589793;  // math.pi
const uint8_t HARVESTED = 2, BLOCKED = 3, UNKNOWN = 4, CONFLICT = 5, SWEPT = 6, TRAVERSED = 7, NEVER = 255;

// Python float a % b (b > 0): fmod, then the sign of the divisor; a zero remainder is +0.
inline double pymod(double a, double b) {
    double m = std::fmod(a, b);
    if (m != 0.0) {
        if ((b < 0) != (m < 0)) m += b;
    } else {
        m = std::copysign(0.0, b);
    }
    return m;
}

inline double wrap(double a) { return pymod(a + PI, 2 * PI) - PI; }

inline int64_t floor_index(double v, double cell) { return (int64_t)std::floor(v / cell); }

inline bool overridable(uint8_t c) { return c == 0 || c == UNKNOWN || c == CONFLICT || c == NEVER; }

}  // namespace

extern "C" {

// Counts only: Python retains candidate generation, first-maximum tie breaking and line refinement.
void pc_line_inliers(int64_t nh, int64_t np, const double* origins, const double* normals,
                     const double* points, double band, int64_t* counts) {
    for (int64_t h = 0; h < nh; ++h) {
        int64_t count = 0;
        const double x = origins[2*h], y = origins[2*h+1];
        const double nx = normals[2*h], ny = normals[2*h+1];
        for (int64_t p = 0; p < np; ++p) {
            const double d = nx*(points[2*p]-x) + ny*(points[2*p+1]-y);
            count += std::fabs(d) <= band;
        }
        counts[h] = count;
    }
}


// ------------------------------------------------------------------ planning grid class lookup
struct GridView {
    const uint8_t* cls;
    const float* t_obs;
    const float* t_sweep;
    const float* t_trav;
    const uint8_t* reg;
    const float* t_reg;
    const uint8_t* harvested;  // HarvestGrid executed passage; null for a plain PlanningGrid
    int64_t ny, nx, k0x, k0y, use_reg;
    double cell;
};

static inline uint8_t effective_at(const GridView& g, int64_t k) {
    uint8_t c = g.cls[k];
    const float obs = g.t_obs[k];
    const bool over = overridable(c);
    if (over && g.t_sweep[k] > obs) c = SWEPT;
    if (over && c != SWEPT && g.t_trav[k] > obs) c = TRAVERSED;
    if (g.harvested && g.harvested[k] && c != BLOCKED) c = HARVESTED;
    if (g.use_reg) {
        const float t = g.t_reg[k];
        bool valid = t >= g.t_obs[k] && t >= g.t_sweep[k] && t >= g.t_trav[k];
        if (g.harvested) valid = valid && (!g.harvested[k] || g.reg[k] == BLOCKED);
        if (valid) c = g.reg[k];
    }
    return c;
}

// effective(iy, ix) for valid cell indices; -1 (nothing written) if any index lies outside the grid
int pc_effective(const GridView* g, int64_t n, const int64_t* iy, const int64_t* ix, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i)
        if (iy[i] < 0 || ix[i] < 0 || iy[i] >= g->ny || ix[i] >= g->nx) return -1;
    for (int64_t i = 0; i < n; ++i) out[i] = effective_at(*g, iy[i] * g->nx + ix[i]);
    return 0;
}

void pc_classes_at(const GridView* g, int64_t n, const double* x, const double* y, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t ix = floor_index(x[i], g->cell) - g->k0x, iy = floor_index(y[i], g->cell) - g->k0y;
        out[i] = (ix >= 0 && iy >= 0 && ix < g->nx && iy < g->ny) ? effective_at(*g, iy * g->nx + ix) : NEVER;
    }
}

// ------------------------------------------------------------------ keep-out (HardBoundary)
struct HardView {
    const uint8_t* forbidden;
    const uint8_t* blocked;
    int64_t forbidden_row, blocked_row;  // row strides in bytes (the impassable window is a view into the grid)
    int64_t h, w, ix0, iy0;             // window shape and offset in grid cells
    int64_t gk0x, gk0y, gny, gnx;       // grid
    double cell;
};

// One pose (cos c, sin s of its yaw): does the footprint enter the keep-out? With the relax rule (escape: s <= relax_m)
// only more than `floor` points on impassable cells count. Outside the window counts as both. Stops at the answer.
static inline bool pose_hits(const HardView& H, double px, double py, double c, double s, const double* pts, int64_t m,
                             bool relax_rule, double floor) {
    int64_t b = 0;
    for (int64_t j = 0; j < m; ++j) {
        const double lx = pts[2 * j], ly = pts[2 * j + 1];
        const double X = px + lx * c - ly * s;
        const double Y = py + lx * s + ly * c;
        const int64_t ix = floor_index(X, H.cell) - H.gk0x, iy = floor_index(Y, H.cell) - H.gk0y;
        const bool ok = ix >= 0 && iy >= 0 && ix < H.gnx && iy < H.gny;
        const int64_t wx = ix - H.ix0, wy = iy - H.iy0;
        const bool inside = ok && wx >= 0 && wy >= 0 && wx < H.w && wy < H.h;
        if (!relax_rule) {
            if (!inside || H.forbidden[wy * H.forbidden_row + wx]) return true;
        } else if (!inside || H.blocked[wy * H.blocked_row + wx]) {
            if ((double)++b > floor) return true;
        }
    }
    return false;
}

// HardBoundary.hits: poses (n x 3), footprint points (m x 2); s may be null; use_floor = relax_m > 0, s and floor given
void pc_hits(const HardView* H, int64_t n, const double* poses, int64_t m, const double* pts, int64_t use_floor,
             double floor, const double* s, double relax, uint8_t* out) {
    for (int64_t i = 0; i < n; ++i) {
        const double th = poses[3 * i + 2];
        out[i] = pose_hits(*H, poses[3 * i], poses[3 * i + 1], std::cos(th), std::sin(th), pts, m,
                           use_floor != 0 && s[i] <= relax, floor) ? 1 : 0;
    }
}

// HardBoundary.clearance_at: minimum signed distance (float32 raster, -inf outside the window) over all footprint
// points, clipped to +-10; 10 for no points
double pc_clearance(const HardView* H, const float* sd, int64_t sd_row, int64_t n, const double* poses, int64_t m,
                    const double* pts) {
    if (n == 0 || m == 0) return 10.;
    float best = INFINITY;
    for (int64_t i = 0; i < n; ++i) {
        const double px = poses[3 * i], py = poses[3 * i + 1], c = std::cos(poses[3 * i + 2]), s = std::sin(poses[3 * i + 2]);
        for (int64_t j = 0; j < m; ++j) {
            const double X = px + pts[2 * j] * c - pts[2 * j + 1] * s;
            const double Y = py + pts[2 * j] * s + pts[2 * j + 1] * c;
            const int64_t ix = floor_index(X, H->cell) - H->gk0x, iy = floor_index(Y, H->cell) - H->gk0y;
            const bool ok = ix >= 0 && iy >= 0 && ix < H->gnx && iy < H->gny;
            const int64_t wx = ix - H->ix0, wy = iy - H->iy0;
            const float d = (ok && wx >= 0 && wy >= 0 && wx < H->w && wy < H->h) ? sd[wy * sd_row + wx] : -INFINITY;
            if (d < best) best = d;
        }
    }
    return std::min(10., std::max(-10., (double)best));
}

// sample_segments' poses: Reeds–Shepp segments (steer 0 S, 1 L, 2 R; signed length in radians or radius units)
// integrated in n[s] equal steps each from start; out holds 1 + sum(n) poses
void pc_sample_segments(int64_t n_segs, const int64_t* steer, const double* length, const int64_t* n, const double* start,
                        double radius, double* out) {
    double x = start[0], y = start[1], th = start[2];
    int64_t k = 0;
    out[k++] = x;
    out[k++] = y;
    out[k++] = th;
    for (int64_t q = 0; q < n_segs; ++q) {
        const double dl = length[q] / (double)n[q];
        for (int64_t i = 0; i < n[q]; ++i) {
            const double d = dl * radius;
            if (steer[q] == 0) {
                x += d * std::cos(th);
                y += d * std::sin(th);
            } else if (steer[q] == 1) {
                const double nth = th + dl;
                x += radius * (std::sin(nth) - std::sin(th));
                y += radius * (-std::cos(nth) + std::cos(th));
                th = nth;
            } else {
                const double nth = th - dl;
                x += radius * (-std::sin(nth) + std::sin(th));
                y += radius * (std::cos(nth) - std::cos(th));
                th = nth;
            }
            out[k++] = x;
            out[k++] = y;
            out[k++] = th;
        }
    }
}

// ------------------------------------------------------------------ swept footprint vs blocked cells
// rectangle_cells for one pose and one cell: any vehicle rectangle intersects the cell (both sets of axes)
static inline bool rect_cell(double px, double py, double c, double sn, double cxw, double cyw, const double* rects,
                             int64_t n_rects, double half, double along, double across) {
    const double dx = cxw - px, dy = cyw - py;
    const double u = dx * c + dy * sn, v = -dx * sn + dy * c;
    const double ac = std::fabs(c), as = std::fabs(sn);
    const double extra = half * (ac + as);
    for (int64_t r = 0; r < n_rects; ++r) {
        const double x0 = rects[4 * r], x1 = rects[4 * r + 1], y0 = rects[4 * r + 2], y1 = rects[4 * r + 3];
        const double cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
        const double hx = (x1 - x0) / 2 + along, hy = (y1 - y0) / 2 + across;
        if (std::fabs(u - cx) < hx + extra && std::fabs(v - cy) < hy + extra &&
            std::fabs(dx - c * cx + sn * cy) < ac * hx + as * hy + half &&
            std::fabs(dy - sn * cx - c * cy) < as * hx + ac * hy + half)
            return true;
    }
    return false;
}

// sweep_intersects: motions starts[i] -> ends[i] (x, y, unwrapped yaw) against cells (centres)
static bool sweep_intersects(const std::vector<int64_t>& cells_in, const double* cells, const double* starts,
                             const double* ends, int64_t n, const double* rects, int64_t n_rects, double half,
                             double radius) {
    for (int64_t i = 0; i < n; ++i) {
        const double* a = starts + 3 * i;
        const double* b = ends + 3 * i;
        const double m[3] = {(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2};
        const double d[3] = {(b[0] - a[0]) / 2, (b[1] - a[1]) / 2, (b[2] - a[2]) / 2};
        const double c = std::cos(m[2]), sn = std::sin(m[2]);
        const double rotation = radius * std::fabs(d[2]);
        const double along = std::fabs(d[0] * c + d[1] * sn) + rotation;
        const double across = std::fabs(-d[0] * sn + d[1] * c) + rotation;
        std::vector<int64_t> nearby;
        for (int64_t k : cells_in)
            if (rect_cell(m[0], m[1], c, sn, cells[2 * k], cells[2 * k + 1], rects, n_rects, half, along, across))
                nearby.push_back(k);
        if (nearby.empty()) continue;
        const double* ends3[3] = {a, m, b};
        for (const double* p : ends3) {
            const double pc = std::cos(p[2]), ps = std::sin(p[2]);
            for (int64_t k : nearby)
                if (rect_cell(p[0], p[1], pc, ps, cells[2 * k], cells[2 * k + 1], rects, n_rects, half, 0., 0.))
                    return true;
        }
        if (std::max(along, across) <= .0005) return true;
        const double st[6] = {a[0], a[1], a[2], m[0], m[1], m[2]};
        const double en[6] = {m[0], m[1], m[2], b[0], b[1], b[2]};
        if (sweep_intersects(nearby, cells, st, en, 2, rects, n_rects, half, radius)) return true;
    }
    return false;
}

// footprint_on_ground's motion loop: chunks of 32 motions, cells within the chunk's reach, any intersection -> 1
int pc_sweep_blocked(int64_t n_cells, const double* cells, int64_t n, const double* starts, const double* ends,
                     int64_t n_rects, const double* rects, double half, double radius, double cell) {
    for (int64_t i = 0; i < n; i += 32) {
        const int64_t e = std::min(n, i + 32);
        double lox = starts[3 * i], loy = starts[3 * i + 1], hix = lox, hiy = loy;
        for (int64_t q = i; q < e; ++q) {
            lox = std::min(lox, starts[3 * q]);
            hix = std::max(hix, starts[3 * q]);
            loy = std::min(loy, starts[3 * q + 1]);
            hiy = std::max(hiy, starts[3 * q + 1]);
        }
        lox = lox - radius - cell;
        loy = loy - radius - cell;
        hix = hix + radius + cell;
        hiy = hiy + radius + cell;
        std::vector<int64_t> nearby;
        for (int64_t k = 0; k < n_cells; ++k)
            if (cells[2 * k] >= lox && cells[2 * k + 1] >= loy && cells[2 * k] <= hix && cells[2 * k + 1] <= hiy)
                nearby.push_back(k);
        if (!nearby.empty() && sweep_intersects(nearby, cells, starts + 3 * i, ends + 3 * i, e - i, rects, n_rects, half,
                                                radius))
            return 1;
    }
    return 0;
}

// ------------------------------------------------------------------ corner search (hybrid A*)
struct CSInput {
    const double* start;       // x, y, yaw
    int64_t n_prims, n_steps;  // primitives, poses per primitive
    const int64_t* prim_g;     // gear per primitive
    const double* prim_k;      // curvature per primitive
    const double* prim_loc;    // n_prims x n_steps x 3 (local x, y, yaw)
    const double* prim_sl;     // n_prims x n_steps arc length
    const double* goal;        // go x, go y, m x, m y, h x, h y, h2, lat_lo, lat_hi, a_lo, a_hi, tol
    double radius, weight, xy_cell, step_len, w_reverse, w_gear, unknown_reject, max_s;
    int64_t bins, max_expand;
    int64_t n_ahead;
    const double* ahead;       // offsets ahead of a goal pose that must stay out of the keep-out
    HardView hard;
    int64_t use_floor;
    double floor, relax;
    int64_t n_keepout;
    const double* keepout;     // footprint points (m x 2)
    int64_t wx0, wy0, nx, ny;  // search window in grid cells
    int64_t n_checks;
    const int64_t* check_n;    // points per reverse check
    const double* check_pts;   // all reverse-check points
    const uint8_t* check_ok;   // n_checks x (ny*nx) allowed rasters
    const uint8_t* unknown;    // ny*nx
    int64_t n_body;
    const double* body;
    int64_t n_sweep;
    const double* sweep;
};

struct CSNode {
    double x, y, th;
    int64_t gear;
    double cost, length;
    int64_t parent, prim;
    int64_t sweep_off, sweep_len;  // own swept window cells (forward steps)
};

class CornerSearch {
public:
    explicit CornerSearch(const CSInput& in) : in_(in) {
        auto copy = [](const auto* p, size_t n) { return std::vector<std::remove_const_t<std::remove_pointer_t<decltype(p)>>>(p, p + n); };
        prim_g_ = copy(in.prim_g, in.n_prims);
        prim_k_ = copy(in.prim_k, in.n_prims);
        prim_loc_ = copy(in.prim_loc, in.n_prims * in.n_steps * 3);
        prim_sl_ = copy(in.prim_sl, in.n_prims * in.n_steps);
        goal_ = copy(in.goal, 12);
        ahead_ = copy(in.ahead, in.n_ahead);
        keepout_ = copy(in.keepout, in.n_keepout * 2);
        int64_t total = 0;
        for (int64_t c = 0; c < in.n_checks; ++c) total += in.check_n[c];
        check_n_ = copy(in.check_n, in.n_checks);
        check_pts_ = copy(in.check_pts, total * 2);
        check_ok_ = copy(in.check_ok, in.n_checks * in.nx * in.ny);
        unknown_ = copy(in.unknown, in.nx * in.ny);
        body_ = copy(in.body, in.n_body * 2);
        sweep_ = copy(in.sweep, in.n_sweep * 2);
        // the keep-out as it is when the search starts (later ticks resume on these copies)
        const HardView& H = in.hard;
        forbidden_.resize(H.h * H.w);
        blocked_.resize(H.h * H.w);
        for (int64_t r = 0; r < H.h; ++r) {
            std::memcpy(&forbidden_[r * H.w], H.forbidden + r * H.forbidden_row, H.w);
            std::memcpy(&blocked_[r * H.w], H.blocked + r * H.blocked_row, H.w);
        }
        hard_ = H;
        hard_.forbidden = forbidden_.data();
        hard_.blocked = blocked_.data();
        hard_.forbidden_row = hard_.blocked_row = H.w;
        const double* s = in.start;
        swept_.assign(in.nx * in.ny, 0);
        seen_.assign(in.nx * in.ny, 0);
        nodes_.push_back(CSNode{s[0], s[1], s[2], 0, 0.0, 0.0, -1, -1, 0, 0});
        heap_.push({in.weight * heuristic(s[0], s[1], s[2]), 0});
    }

    // 0: slice spent (resume later), 1: found, 2: nothing found within the budget. Like the Python generator, a resumed
    // search expands one node before it looks at the loop condition and the clock again.
    int step(double slice_s) {
        if (done_) return found_ >= 0 ? 1 : 2;
        auto t0 = Clock::now();
        auto elapsed = [&] { return std::chrono::duration<double>(Clock::now() - t0).count(); };
        bool resumed = paused_;
        paused_ = false;
        while (true) {
            if (!resumed) {
                if (heap_.empty() || found_ >= 0 || expanded_ >= in_.max_expand || spent_ + elapsed() >= in_.max_s) break;
                if (slice_s >= 0 && elapsed() >= slice_s) {
                    spent_ += elapsed();
                    paused_ = true;
                    return 0;
                }
            }
            resumed = false;
            const int64_t i = heap_.top().second;
            heap_.pop();
            const CSNode cur = nodes_[i];
            const uint64_t k0 = key(cur.x, cur.y, cur.th, cur.gear);
            if (closed_.count(k0)) continue;
            closed_.insert(k0);
            ++expanded_;
            expand(i, cur);
        }
        spent_ += elapsed();
        done_ = true;
        return found_ >= 0 ? 1 : 2;
    }

    void info(int64_t* counts, double* seconds) const {
        counts[0] = expanded_;
        counts[1] = keepout_n_;
        counts[2] = reverse_n_;
        counts[3] = unknown_n_;
        *seconds = spent_;
    }

    // steps from the start to the goal: parent pose (x, y, yaw) and primitive of each
    int64_t chain(double* parents, int64_t* prims) const {
        std::vector<int64_t> c;
        for (int64_t j = found_; j >= 0 && nodes_[j].parent >= 0; j = nodes_[j].parent) c.push_back(j);
        std::reverse(c.begin(), c.end());
        if (parents) {
            for (size_t q = 0; q < c.size(); ++q) {
                const CSNode& p = nodes_[nodes_[c[q]].parent];
                parents[3 * q] = p.x;
                parents[3 * q + 1] = p.y;
                parents[3 * q + 2] = p.th;
                prims[q] = nodes_[c[q]].prim;
            }
        }
        return (int64_t)c.size();
    }

private:
    using Clock = std::chrono::steady_clock;

    double heuristic(double x, double y, double th) const {
        const double* g = goal_.data();
        const double dx = x - g[0], dy = y - g[1];
        const double a = dx * g[4] + dy * g[5], l = dx * g[2] + dy * g[3];
        const double da = std::max({0.0, g[9] - a, a - g[10]}), dl = std::max({0.0, g[7] - l, l - g[8]});
        return std::max(std::hypot(da, dl), in_.radius * std::fabs(wrap(th - g[6])));
    }

    uint64_t key(double x, double y, double th, int64_t g) const {
        const int64_t ix = floor_index(x, in_.xy_cell), iy = floor_index(y, in_.xy_cell);
        int64_t b = (int64_t)std::nearbyint(wrap(th) * (double)in_.bins / (2 * PI)) % in_.bins;
        if (b < 0) b += in_.bins;  // Python %: non-negative
        const uint64_t off = 1ull << 20;
        return ((((uint64_t)(ix + off) << 21) | (uint64_t)(iy + off)) << 11 | (uint64_t)b) << 2 | (uint64_t)(g + 1);
    }

    int64_t window(double X, double Y) const {
        const int64_t ix = floor_index(X, hard_.cell) - hard_.gk0x - in_.wx0;
        const int64_t iy = floor_index(Y, hard_.cell) - hard_.gk0y - in_.wy0;
        return (ix >= 0 && iy >= 0 && ix < in_.nx && iy < in_.ny) ? iy * in_.nx + ix : -1;
    }

    // ground the forward steps of this plan up to `node` cut and drive over: swept_[cell] == gen_ (built once per node)
    void mark_swept(int64_t node) {
        ++gen_;
        for (int64_t j = node; j >= 0; j = nodes_[j].parent) {
            const CSNode& n = nodes_[j];
            for (int64_t q = n.sweep_off; q < n.sweep_off + n.sweep_len; ++q) swept_[pool_[q]] = gen_;
        }
    }

    void expand(int64_t i, const CSNode& cur) {
        const double cs = std::cos(cur.th), sn = std::sin(cur.th);
        const int64_t n = in_.n_steps;
        std::vector<double> qx(n), qy(n), qt(n), qc(n), qs(n);
        std::vector<int64_t> cells;
        bool marked = false;
        for (int64_t pi = 0; pi < in_.n_prims; ++pi) {
            const int64_t g = prim_g_[pi];
            const double k = prim_k_[pi];
            const double* loc = &prim_loc_[pi * n * 3];
            const double* sl = &prim_sl_[pi * n];
            for (int64_t t = 0; t < n; ++t) {
                qx[t] = cur.x + loc[3 * t] * cs - loc[3 * t + 1] * sn;
                qy[t] = cur.y + loc[3 * t] * sn + loc[3 * t + 1] * cs;
                qt[t] = cur.th + loc[3 * t + 2];
            }
            const double ex = qx[n - 1], ey = qy[n - 1], et = qt[n - 1];
            if (closed_.count(key(ex, ey, et, g))) continue;
            for (int64_t t = 0; t < n; ++t) {
                qc[t] = std::cos(qt[t]);
                qs[t] = std::sin(qt[t]);
            }
            // any pose in the keep-out (the end pose, the likeliest, first: same answer)
            bool hit = false;
            for (int64_t t = n - 1; t >= 0 && !hit; --t)
                hit = pose_hits(hard_, qx[t], qy[t], qc[t], qs[t], keepout_.data(), in_.n_keepout,
                                in_.use_floor != 0 && cur.length + sl[t] <= in_.relax, in_.floor);
            if (hit) {
                ++keepout_n_;
                continue;
            }
            int64_t sweep_off = 0, sweep_len = 0;
            if (g < 0) {
                // reverse: every check point inside the window, on allowed ground or ground this plan swept before
                if (!marked) {
                    mark_swept(i);
                    marked = true;
                }
                bool ok = true;
                const double* pts = check_pts_.data();
                for (int64_t c = 0; c < in_.n_checks && ok; ++c) {
                    const int64_t m = check_n_[c];
                    const uint8_t* allowed = &check_ok_[c * in_.nx * in_.ny];
                    for (int64_t t = n - 1; t >= 0 && ok; --t)
                        for (int64_t j = 0; j < m; ++j) {
                            const double X = qx[t] + pts[2 * j] * qc[t] - pts[2 * j + 1] * qs[t];
                            const double Y = qy[t] + pts[2 * j] * qs[t] + pts[2 * j + 1] * qc[t];
                            const int64_t idx = window(X, Y);
                            if (idx < 0 || (!allowed[idx] && swept_[idx] != gen_)) {
                                ok = false;
                                break;
                            }
                        }
                    pts += 2 * m;
                }
                if (!ok) {
                    ++reverse_n_;
                    continue;
                }
            } else {
                // forward: body inside the window and on known ground (unknown share per pose)
                bool bad = false;
                for (int64_t t = n - 1; t >= 0 && !bad; --t) {
                    int64_t unknown = 0;
                    for (int64_t j = 0; j < in_.n_body; ++j) {
                        const double X = qx[t] + body_[2 * j] * qc[t] - body_[2 * j + 1] * qs[t];
                        const double Y = qy[t] + body_[2 * j] * qs[t] + body_[2 * j + 1] * qc[t];
                        const int64_t idx = window(X, Y);
                        if (idx < 0) {
                            bad = true;
                            break;
                        }
                        unknown += unknown_[idx];
                    }
                    if (!bad && (double)unknown / (double)in_.n_body > in_.unknown_reject) bad = true;
                }
                if (bad) {
                    ++unknown_n_;
                    continue;
                }
                // the cells this forward step cuts and drives over
                ++seen_gen_;
                cells.clear();
                for (int64_t t = 0; t < n; ++t)
                    for (int64_t j = 0; j < in_.n_sweep; ++j) {
                        const double X = qx[t] + sweep_[2 * j] * qc[t] - sweep_[2 * j + 1] * qs[t];
                        const double Y = qy[t] + sweep_[2 * j] * qs[t] + sweep_[2 * j + 1] * qc[t];
                        const int64_t idx = window(X, Y);
                        if (idx >= 0 && seen_[idx] != seen_gen_) {
                            seen_[idx] = seen_gen_;
                            cells.push_back(idx);
                        }
                    }
                sweep_off = (int64_t)pool_.size();
                sweep_len = (int64_t)cells.size();
                pool_.insert(pool_.end(), cells.begin(), cells.end());
            }
            double step = g > 0 ? in_.step_len : in_.step_len * (1. + in_.w_reverse);
            if (cur.gear && cur.gear != g) step += in_.w_gear;
            if (cur.prim >= 0 && prim_k_[cur.prim] != k) step += .1;
            nodes_.push_back(CSNode{ex, ey, et, g, cur.cost + step, cur.length + in_.step_len, i, pi, sweep_off, sweep_len});
            const int64_t j = (int64_t)nodes_.size() - 1;
            const double* go = goal_.data();
            const double dx = ex - go[0], dy = ey - go[1];
            const double lat = dx * go[2] + dy * go[3], along = dx * go[4] + dy * go[5];
            if (g > 0 && std::fabs(wrap(et - go[6])) <= go[11] && go[7] <= lat && lat <= go[8] && go[9] <= along &&
                along <= go[10]) {
                const double c = std::cos(et), s = std::sin(et);
                bool blocked = false;
                for (int64_t a = 0; a < in_.n_ahead && !blocked; ++a)
                    blocked = pose_hits(hard_, ex + ahead_[a] * c, ey + ahead_[a] * s, c, s, keepout_.data(),
                                        in_.n_keepout, false, 0.0);
                if (!blocked) {
                    found_ = j;
                    return;
                }
            }
            heap_.push({cur.cost + step + in_.weight * heuristic(ex, ey, et), j});
        }
    }

    CSInput in_;
    HardView hard_;
    std::vector<int64_t> prim_g_, check_n_;
    std::vector<double> prim_k_, prim_loc_, prim_sl_, goal_, ahead_, keepout_, check_pts_, body_, sweep_;
    std::vector<uint8_t> check_ok_, unknown_, forbidden_, blocked_;
    std::vector<uint32_t> swept_, seen_;  // generation stamps over the window
    uint32_t gen_ = 0, seen_gen_ = 0;
    std::vector<CSNode> nodes_;
    std::vector<int64_t> pool_;
    std::priority_queue<std::pair<double, int64_t>, std::vector<std::pair<double, int64_t>>,
                        std::greater<std::pair<double, int64_t>>> heap_;
    std::unordered_set<uint64_t> closed_;
    int64_t expanded_ = 0, keepout_n_ = 0, reverse_n_ = 0, unknown_n_ = 0, found_ = -1;
    double spent_ = 0.;
    bool done_ = false, paused_ = false;
};

void* pc_cs_create(const CSInput* in) { return new CornerSearch(*in); }
int pc_cs_step(void* h, double slice_s) { return static_cast<CornerSearch*>(h)->step(slice_s); }
void pc_cs_info(void* h, int64_t* counts, double* seconds) { static_cast<CornerSearch*>(h)->info(counts, seconds); }
int64_t pc_cs_chain(void* h, double* parents, int64_t* prims) { return static_cast<CornerSearch*>(h)->chain(parents, prims); }
void pc_cs_destroy(void* h) { delete static_cast<CornerSearch*>(h); }

}  // extern "C"
