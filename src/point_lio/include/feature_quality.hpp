#pragma once
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace pointlio_quality {
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
struct Options {
    bool selection_enabled = false;
    bool diagnostics_enabled = false;
    double voxel_m = 0.5;
    int min_frames = 2;
    int max_age_frames = 5;
    double normal_angle_deg = 25.0;
    double max_surface_variation = 0.03;
    double min_tangent_ratio = 0.05;
    double max_residual_m = 0.15;
    double huber_delta_m = 0.05;
    double eigen_ratio = 0.01;
    double rotation_scale_m = 5.0;
    int min_matches = 30;
    void validate() const {
        if (!(std::isfinite(voxel_m) && voxel_m > 0 && min_frames >= 2 &&
              max_age_frames >= min_frames && std::isfinite(normal_angle_deg) &&
              normal_angle_deg > 0 && normal_angle_deg < 90 &&
              max_surface_variation > 0 && max_surface_variation < 1 &&
              min_tangent_ratio > 0 && min_tangent_ratio < 1 &&
              std::isfinite(max_residual_m) && max_residual_m > 0 &&
              std::isfinite(huber_delta_m) && huber_delta_m > 0 &&
              huber_delta_m <= max_residual_m && eigen_ratio > 0 && eigen_ratio < 1 &&
              std::isfinite(rotation_scale_m) && rotation_scale_m > 0 && min_matches >= 6))
            throw std::invalid_argument("Invalid feature_selection / degeneracy settings");
    }
};
struct Report {
    int points = 0, candidates = 0, rejected_shape = 0, rejected_residual = 0;
    int rejected_temporal = 0, accepted = 0, weak_directions = 6;
    bool sufficient = false;
    double residual_rms_m = 0;
    Vector6 eigenvalues = Vector6::Zero();
    Vector6 weak_axis_scores = Vector6::Ones();
};
struct Key {
    std::int64_t x, y, z;
    bool operator==(const Key &b) const { return x == b.x && y == b.y && z == b.z; }
};
struct Hash {
    size_t operator()(const Key &k) const {
        size_t h = std::hash<std::int64_t>{}(k.x);
        h ^= std::hash<std::int64_t>{}(k.y) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<std::int64_t>{}(k.z) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};
// A frame contributes at most one temporal observation per spatial cell.
// This is a geometric consistency heuristic, not semantic dynamic-object detection.
class FeatureQuality {
    struct Entry { Eigen::Vector3d normal; int last_frame = 0, hits = 0; };
    struct Row {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        int status = 0; // 0: no baseline match, 1: shape, 2: residual, 3: temporal, 4: accepted
        double residual = 0;
        Vector6 jacobian = Vector6::Zero();
    };
    Options options_;
    int frame_ = 0;
    std::unordered_map<Key, Entry, Hash> history_;
    std::unordered_map<Key, Eigen::Vector3d, Hash> pending_;
    std::vector<Row, Eigen::aligned_allocator<Row>> rows_;
    Key key(const Eigen::Vector3d &p) const {
        return {static_cast<std::int64_t>(std::floor(p.x()/options_.voxel_m)),
                static_cast<std::int64_t>(std::floor(p.y()/options_.voxel_m)),
                static_cast<std::int64_t>(std::floor(p.z()/options_.voxel_m))};
    }
    double normalCosine() const { return std::cos(options_.normal_angle_deg * 3.141592653589793 / 180.0); }
public:
    explicit FeatureQuality(const Options &options = Options()) : options_(options) { options_.validate(); }
    void configure(const Options &options) {
        options.validate(); options_ = options; frame_ = 0; history_.clear(); pending_.clear(); rows_.clear();
    }
    bool active() const { return options_.selection_enabled || options_.diagnostics_enabled; }
    void beginFrame(size_t points) {
        ++frame_; rows_.assign(points, Row()); pending_.clear();
        for (auto it = history_.begin(); it != history_.end();) {
            if (frame_ - it->second.last_frame > options_.max_age_frames) it = history_.erase(it);
            else ++it;
        }
    }
    // Return the square-root information weight used on BOTH H and residual.
    double select(size_t index, const Eigen::Vector3d &world_point,
                  const Eigen::Vector3d &normal, double residual,
                  const Eigen::Matrix3d &neighbor_covariance) {
        if (!active()) return 1.0;
        Row &row = rows_.at(index); row = Row(); row.residual = residual;
        if (!world_point.allFinite() || !normal.allFinite() || normal.norm() < 1e-12 || !std::isfinite(residual)) {
            row.status = 1; return 0.0;
        }
        if (!options_.selection_enabled) { row.status = 4; return 1.0; }
        if (!neighbor_covariance.allFinite()) { row.status = 1; return 0.0; }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(neighbor_covariance);
        if (eig.info() != Eigen::Success || !eig.eigenvalues().allFinite()) { row.status = 1; return 0.0; }
        Eigen::Vector3d values = eig.eigenvalues().cwiseMax(0.0);
        // Reject volumetric neighborhoods and nearly collinear "planes".
        if (values.sum() <= 1e-12 || values[2] <= 1e-12 ||
            values[0]/values.sum() > options_.max_surface_variation ||
            values[1]/values[2] < options_.min_tangent_ratio) { row.status = 1; return 0.0; }
        if (std::abs(residual) > options_.max_residual_m) { row.status = 2; return 0.0; }
        const Key cell = key(world_point);
        auto found = history_.find(cell);
        // Pending cells are committed only after the complete frame. Repeated
        // points from the current scan cannot make each other temporally stable.
        pending_.emplace(cell, normal.normalized());
        bool stable = found != history_.end() && found->second.hits >= options_.min_frames - 1 &&
                      frame_ - found->second.last_frame <= options_.max_age_frames &&
                      std::abs(found->second.normal.dot(normal.normalized())) >= normalCosine();
        // Bootstrap on shape/residual checks for the first min_frames-1 scans.
        if (frame_ >= options_.min_frames && !stable) { row.status = 3; return 0.0; }
        row.status = 4;
        return std::sqrt(std::min(1.0, options_.huber_delta_m / std::max(std::abs(residual), 1e-12)));
    }
    void recordConstraint(size_t index, const Eigen::Vector3d &normal,
                          const Eigen::Vector3d &world_lever_arm, double sqrt_weight) {
        if (!active()) return;
        Row &row = rows_.at(index);
        if (row.status != 4) return;
        // Common world tangent frame; rotation is scaled by a stated reference
        // length so meters and radians are not compared without normalization.
        row.jacobian.head<3>() = normal * sqrt_weight;
        row.jacobian.tail<3>() = world_lever_arm.cross(normal) * sqrt_weight / options_.rotation_scale_m;
    }
    Report endFrame() {
        Report r; r.points = static_cast<int>(rows_.size()); Matrix6 information = Matrix6::Zero();
        double residual_sum = 0;
        for (const auto &row : rows_) {
            if (row.status == 0) continue;
            ++r.candidates;
            if (row.status == 1) ++r.rejected_shape;
            else if (row.status == 2) ++r.rejected_residual;
            else if (row.status == 3) ++r.rejected_temporal;
            else { ++r.accepted; information.noalias() += row.jacobian * row.jacobian.transpose(); residual_sum += row.residual * row.residual; }
        }
        if (r.accepted) {
            information /= r.accepted; r.residual_rms_m = std::sqrt(residual_sum/r.accepted);
            Eigen::SelfAdjointEigenSolver<Matrix6> eig(information);
            if (eig.info() == Eigen::Success && eig.eigenvalues().allFinite()) {
                r.eigenvalues = eig.eigenvalues().cwiseMax(0.0);
                r.sufficient = r.accepted >= options_.min_matches && r.eigenvalues[5] > 1e-12;
                if (r.sufficient) {
                    r.weak_directions = 0; r.weak_axis_scores.setZero();
                    for (int i = 0; i < 6; ++i) if (r.eigenvalues[i] < r.eigenvalues[5]*options_.eigen_ratio) {
                        ++r.weak_directions; r.weak_axis_scores += eig.eigenvectors().col(i).array().square().matrix();
                    }
                }
            }
        }
        for (const auto &cell : pending_) {
            auto found = history_.find(cell.first);
            Entry next; next.normal = cell.second; next.last_frame = frame_; next.hits = 1;
            if (found != history_.end() && frame_-found->second.last_frame <= options_.max_age_frames &&
                std::abs(found->second.normal.dot(next.normal)) >= normalCosine()) {
                next.hits = std::min(options_.min_frames, found->second.hits+1);
                // Retain the previous reference to avoid silently following a
                // slowly rotating surface through successive small increments.
                next.normal = found->second.normal;
            }
            history_[cell.first] = next;
        }
        return r;
    }
};
}  // namespace pointlio_quality
