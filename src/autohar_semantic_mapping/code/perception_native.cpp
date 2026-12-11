// Frame-local kernels. Matrix transforms stay in their original precision and order.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

extern "C" std::int64_t scan_indices(
    const float* xyzi, const double* times, std::size_t n,
    double min_range, double max_range, const double* upright,
    const double* boxes, std::size_t box_count, std::int64_t* indices,
    std::int64_t* self_removed) {
    std::int64_t count = 0;
    *self_removed = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* p = xyzi + 4 * i;
        const float range = std::sqrt((p[0]*p[0] + p[1]*p[1]) + p[2]*p[2]);
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            !std::isfinite(p[3]) || !std::isfinite(times[i]) ||
            !(range >= min_range && range <= max_range)) continue;

        bool on_vehicle = false;
        for (std::size_t b = 0; b < box_count; ++b) {
            const double* box = boxes + 6 * b;
            const double* point = upright + 3 * i;
            if (point[0] >= box[0] && point[0] <= box[3] &&
                point[1] >= box[1] && point[1] <= box[4] &&
                point[2] >= box[2] && point[2] <= box[5]) {
                on_vehicle = true;
                break;
            }
        }
        if (on_vehicle) ++*self_removed;
        else indices[count++] = static_cast<std::int64_t>(i);
    }
    return count;
}

extern "C" std::int64_t visible_pixels(
    const double* camera, std::size_t n, const double* intrinsics,
    int width, int height, int roi_bottom, double max_depth, double* nearest,
    std::int64_t* indices, std::int32_t* pixels) {
    const std::size_t bin_width = (static_cast<std::size_t>(width) + 1) / 2;
    auto bin = [bin_width](int u, int v) {
        return static_cast<std::size_t>(v / 2) * bin_width + u / 2;
    };
    std::int64_t projected = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double* p = camera + 3 * i;
        const double depth = p[2];
        if (!std::isfinite(depth) || !(depth > 0.5 && depth <= max_depth)) continue;
        const double u = std::nearbyint(intrinsics[0] * p[0] / depth + intrinsics[2]);
        const double v = std::nearbyint(intrinsics[1] * p[1] / depth + intrinsics[3]);
        // Check in double before casting; NaNs and off-sensor coordinates are excluded.
        if (!(u >= 0 && u < width && v >= 0 && v < height)) continue;
        const int x = static_cast<int>(u), y = static_cast<int>(v);
        auto& z = nearest[bin(x, y)];
        z = std::min(z, depth);
        indices[projected] = static_cast<std::int64_t>(i);
        pixels[2*projected] = x;
        pixels[2*projected+1] = y;
        ++projected;
    }
    // All on-sensor points contribute to the depth buffer, including those below the ROI.
    std::int64_t kept = 0;
    for (std::int64_t j = 0; j < projected; ++j) {
        const int x = pixels[2*j], y = pixels[2*j+1];
        const auto index = indices[j];
        const double depth = camera[3*index+2];
        if (y >= roi_bottom || depth > (nearest[bin(x,y)] + 0.15) + 0.003*depth) continue;
        indices[kept] = index;
        pixels[2*kept] = x;
        pixels[2*kept+1] = y;
        ++kept;
    }
    return kept;
}

extern "C" void normalize_rgb_chw(const std::uint8_t* rgb, std::size_t n,
                                  const float* table, float* out) {
    for (std::size_t i = 0; i < n; ++i) {
        out[i]       = table[rgb[3*i]];
        out[n+i]     = table[256 + rgb[3*i+1]];
        out[2*n+i]   = table[512 + rgb[3*i+2]];
    }
}
