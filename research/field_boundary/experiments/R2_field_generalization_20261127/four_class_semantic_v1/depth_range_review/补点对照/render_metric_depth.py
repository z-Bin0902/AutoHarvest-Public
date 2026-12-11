"""Colour frozen depth inputs by optical depth, using one metre scale in every view."""
import json

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from count_points import DS, EXAMPLES, H, HIST, LOCAL, OUT, ROLES, W, layers, read
from render_cloud import STAGES, measured_xyz, plt, xyz_from_working_depth


DEST = OUT / "深度着色"
EDGES = np.array([5, 8, 10, 15, 20, 30, 50], dtype=np.float64)
LABELS = ("<5", "5–8", "8–10", "10–15", "15–20", "20–30", "30–50", "50（上限）")
COLORS = ("#F25547", "#FF973E", "#FAD84E", "#95D66A", "#36C4B4", "#58AFF4", "#727DEB", "#C586E7")
RGB = np.rint(255 * np.array([to_rgb(c) for c in COLORS])).astype(np.uint8)
TEXT = "#1D3543"
CAPTION = "#45616F"


def color_indices(depth):
    return np.searchsorted(EDGES, depth, side="right")


def meter_legend(fig):
    ax = fig.add_axes([.034, .832, .935, .057])
    ax.set(xlim=(0, len(LABELS)), ylim=(0, 1))
    ax.axis("off")
    for i, (label, color) in enumerate(zip(LABELS, COLORS)):
        ax.add_patch(Rectangle((i+.025, .48), .95, .31, color=color, linewidth=0))
        ax.text(i+.5, .06, label, ha="center", va="bottom", size=11, color=TEXT)


def depth_image(background, depth):
    mask = depth > 0
    image = background.copy()
    image[mask] = RGB[color_indices(depth[mask])]
    return image


def sample_readouts(measured):
    samples = []
    # One current measured pixel from each of three depth intervals, close to the centre of view.
    for low, high, target_x, target_y in ((5, 8, .45, .82), (10, 15, .60, .57), (20, 30, .52, .28)):
        y, x = np.nonzero((measured >= low) & (measured < high))
        if not len(x):
            continue
        z = measured[y, x]
        cost = ((x/W-target_x)**2 + (y/H-target_y)**2
                + .12*((z-(low+high)/2)/(high-low))**2)
        i = int(cost.argmin())
        samples.append({"x": int(x[i]), "y": int(y[i]), "metres": float(z[i])})
    return samples


def paint_camera(role, sid, rgb, depth, counts):
    measured, local, history = depth
    one = measured + local
    full = one + history
    total = np.cumsum(counts)
    # Keep scene context neutral, so every coloured pixel above the photo panels represents depth.
    grey = np.rint((rgb @ np.array([.2126, .7152, .0722])) * .29 + 10).astype(np.uint8)
    background = np.repeat(grey[:, :, None], 3, axis=2)
    maps = (measured, one, full, None, local, history)
    labels = (f"当前实测　{total[0]:,} 点", f"单帧补后　{total[1]:,} 点", f"再加历史　{total[2]:,} 点",
              "相机原图与实测深度", f"单帧新增　{counts[1]:,} 点", f"历史新增　{counts[2]:,} 点")
    probes = sample_readouts(measured)
    fig = plt.figure(figsize=(14.4, 9.6), facecolor="#F9FBFB")
    fig.text(.034, .960, f"{ROLES[role]}点云的深度分布", size=23, weight="bold", va="center")
    fig.text(.034, .907, "相机光轴深度（米）　　"+sid, size=11.5, color=CAPTION)
    meter_legend(fig)
    for i, (field, label) in enumerate(zip(maps, labels)):
        row, col = divmod(i, 3)
        ax = fig.add_axes([.033+col*.322, .456-row*.401, .306, .346])
        ax.imshow(rgb if field is None else depth_image(background, field), interpolation="nearest")
        ax.set_title(label, loc="left", fontsize=13, pad=5, color=TEXT)
        ax.set_axis_off()
        if field is None:
            for p in probes:
                x, y, z = p["x"], p["y"], p["metres"]
                color = COLORS[color_indices(z)]
                ax.scatter(x, y, s=27, facecolor=color, edgecolor="#152C39", linewidth=.8)
                align_left = x < W*.65
                offset = (10 if align_left else -10, -10 if y < H*.16 else 8)
                ax.annotate(f"{z:.1f} m", (x, y), xytext=offset, textcoords="offset points",
                            ha="left" if align_left else "right", fontsize=10, weight="bold", color="white",
                            bbox=dict(boxstyle="round,pad=.2", fc="#1C3442", alpha=.94, ec=color, lw=.9),
                            arrowprops=dict(arrowstyle="-", color=color, lw=1.1))
    fig.text(.034, .017, "灰底保留没有深度处的图像纹理。区间包含左端点，50 米为训练缓存的截顶值。",
             color=CAPTION, fontsize=10)
    fig.savefig(DEST / (ROLES[role]+"按深度着色.png"), dpi=145)
    plt.close(fig)
    histograms = []
    for field, expected in zip((measured, one, full), total):
        bins = np.bincount(color_indices(field[field > 0]), minlength=len(COLORS))
        assert bins.sum() == expected
        histograms.append(bins.tolist())
    return {"sample": sid, "stage_counts": total.tolist(), "counts_by_depth": histograms,
            "current_measured_readouts": probes}


def paint_space(folder, depth, calibration, sample):
    clouds = [measured_xyz(folder, depth[0], calibration["intrinsics"]["image_size_px"])]
    clouds.extend(xyz_from_working_depth(d, calibration) for d in depth[1:])
    values = [d[(d > .5) & (d < 20)] for d in depth]
    cam = np.array(calibration["T_camera_lidar"])
    for points, z in zip(clouds, values):
        # The current raster was quantised to float16 and the measured 3-D positions were not.
        np.testing.assert_allclose(points @ cam[2, :3] + cam[2, 3], z, atol=.008, rtol=4e-4)
    cumulative = np.cumsum([len(c) for c in clouds]).tolist()
    assert cumulative == read(OUT / "空间图计数.json")["cumulative"]
    all_points = np.vstack(clouds)
    lo, hi = np.floor(all_points.min(axis=0)), np.ceil(all_points.max(axis=0))
    lo[0] = min(lo[0], 0)
    fig = plt.figure(figsize=(14.4, 8.6), facecolor="#F9FBFB")
    fig.text(.034, .960, "近处三维点云的深度分布", size=22, weight="bold", va="center")
    fig.text(.034, .907, "相机光轴深度（米）　　"+sample+"　　显示 0.5 至 20 米之间的点", size=11, color=CAPTION)
    meter_legend(fig)
    for stage in range(3):
        left = .038 + stage*.323
        fig.text(left, .793, f"{STAGES[stage]}　{cumulative[stage]:,} 点", size=13.5, weight="bold")
        space = fig.add_axes([left, .413, .307, .372], projection="3d", proj_type="ortho")
        space.view_init(elev=26, azim=-131)
        space.set_box_aspect(hi-lo)
        space.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        space.set_xlabel("前向 (m)", labelpad=1)
        space.set_ylabel("左向 (m)", labelpad=1)
        space.set_zlabel("高 (m)", labelpad=-2)
        space.tick_params(labelsize=8, pad=0)
        top = fig.add_axes([left+.017, .095, .274, .292], facecolor="#F9FBFB")
        top.set(xlim=(hi[1],lo[1]), ylim=(lo[0],hi[0]), aspect="equal")
        top.set_xlabel("横向 (m)，左为正", fontsize=9)
        top.set_ylabel("前向 (m)", fontsize=9)
        top.tick_params(labelsize=8)
        top.spines[["top","right"]].set_visible(False)
        top.grid(color="#D7E2E4", lw=.6)
        top.set_axisbelow(True)
        x, y, z = np.vstack(clouds[:stage+1]).T
        optical = np.concatenate(values[:stage+1])
        colours = RGB[color_indices(optical)] / 255.
        kw = dict(c=colours, s=2.4, linewidths=0, marker=".")
        space.scatter(x, y, z, depthshade=False, **kw)
        top.scatter(y, x, **kw)
    fig.text(.034, .401, "俯视", size=10, weight="bold", color=CAPTION)
    fig.text(.034, .017, "三列共用同一雷达坐标系和色标。实测点使用原始三维坐标，补值按像素中心反投影。", color=CAPTION, size=10)
    fig.savefig(DEST / "南区近处三维按深度着色.png", dpi=150)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    protocol = read(DS / "training_protocol.json")
    root = (DS / protocol["data"]["sample_root"]).resolve()
    working = (DS / protocol["data"]["working_cache_root"]).resolve()
    cal = read(root / "calibration.json")
    original, history = read(LOCAL / "cache_index.json"), read(HIST / "cache_index.json")
    counts_source = {r["sample"]: r for r in read(OUT / "点数核对.json")["frames"]}
    result = {"depth": "相机光轴深度，米", "breaks_m": EDGES.tolist(), "colors_rgb": COLORS,
              "cache_cap_m": 50, "examples": {}}
    for role, sid in EXAMPLES.items():
        manifest = (DS / (role+".jsonl")).read_text().splitlines()
        row = next(r for r in map(json.loads, manifest) if r["sample_id"] == sid)
        with np.load(working / row["cache_file"], allow_pickle=False) as pack:
            rgb = pack["rgb"][1:-1]
        depth, counts = layers(sid, original[sid], history[sid])
        assert counts == [counts_source[sid][k] for k in ("measured","local","history")]
        assert rgb.shape == (H,W,3) and all(d.max() <= 50 for d in depth)
        result["examples"][role] = paint_camera(role, sid, rgb, depth, counts)
        if role == "validation":
            paint_space(root / row["frame_dir"], depth, cal, sid)
        print(role, result["examples"][role]["stage_counts"], flush=True)
    (DEST/"色标与图中读数.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
