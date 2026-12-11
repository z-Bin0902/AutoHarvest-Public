"""Same-frame, same-scale views of measured and completed training inputs."""
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from count_points import DS, OUT, HIST, LOCAL, ROLES, EXAMPLES, H, W, layers, read

COLORS = ("#44C5E1", "#F4B54C", "#F94B99")
SPACE_COLORS = ("#167F9F", "#C6851B", "#CF2875")
STAGES = ("当前实测", "单帧补后", "再加历史")
SOURCES = ("当前实测", "单帧补值", "历史新增")
font_path = subprocess.check_output(["fc-match", "-f", "%{file}", "Noto Sans CJK SC:lang=zh-cn"], text=True).strip()
plt.rcParams.update({"font.family": FontProperties(fname=font_path).get_name(),
                     "axes.unicode_minus": False, "font.size": 11, "text.color": "#183040",
                     "axes.labelcolor": "#344D5C", "xtick.color": "#456070",
                     "ytick.color": "#456070", "axes.titlecolor": "#132E3F"})


def legend(fig, colors, x=.56, y=.955):
    for i, (color, name) in enumerate(zip(colors, SOURCES)):
        pos = x + i * .142
        fig.text(pos, y, "●", color=color, size=15, va="center")
        fig.text(pos+.021, y, name, size=11.5, va="center")


def camera_figure(rgb, depths, record):
    number = [record[k] for k in ("measured", "local", "history")]
    masks = [d > 0 for d in depths]
    base = rgb.astype(np.float32) * .51 + 4
    ink = [np.array(matplotlib.colors.to_rgb(c)) * 255 for c in COLORS]
    def over(which):
        frame = base.copy()
        for k in which:
            mask = masks[k]
            frame[mask] = .92 * ink[k] + .08 * rgb[mask]
        return np.rint(frame).clip(0, 255).astype(np.uint8)
    totals = np.cumsum(number)
    fig = plt.figure(figsize=(14.4, 9.15), facecolor="#F8FAFA")
    fig.text(.032, .961, ROLES[record["role"]] + "同帧补点对照", size=23, weight="bold", va="center")
    fig.text(.032, .911, record["sample"] + f'　　当前扫描 {record["raw"]:,} 条记录，工作画面 {W} × {H} 像素',
             size=11, color="#405C6A")
    legend(fig, COLORS)
    images = [over((0,)), over((0, 1)), over((0, 1, 2)), rgb, over((1,)), over((2,))]
    captions = [f"补前　{totals[0]:,} 点", f"单帧补后　{totals[1]:,} 点",
                f"再加历史　{totals[2]:,} 点", "当前帧原图",
                f"只看单帧新增　+{number[1]:,} 点", f"只看历史新增　+{number[2]:,} 点"]
    for i, (im, label) in enumerate(zip(images, captions)):
        col, row = i % 3, i // 3
        ax = fig.add_axes([.032+col*.322, .503-row*.423, .306, .370])
        ax.imshow(im, interpolation="nearest")
        ax.axis("off")
        ax.set_title(label, loc="left", fontsize=14, pad=6)
    fig.text(.032, .029, "每个有深度的工作像素计一个点。六幅图视角和尺度相同，彩色像素按实际位置绘制。",
             fontsize=10.5, color="#405C6A")
    fig.savefig(OUT / (ROLES[record["role"]]+"同帧补点.png"), dpi=140)
    plt.close(fig)


def measured_xyz(folder, raster_depth, native):
    nw, nh = native
    with np.load(folder / "fusion.npz", allow_pickle=False) as data:
        uv = data["uv"].astype(np.float64)
        xyz, depth = data["xyz"], data["depth_m"].reshape(-1)
        source_id = data["source_index"].reshape(-1)
        refl = data["intensity"].reshape(-1)
    xy = np.floor((uv+.5) * [W/nw, H/nh]).astype(int)
    valid = ((xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
             & (depth > 0) & np.isfinite(depth) & np.isfinite(xyz[:, 2]) & np.isfinite(refl))
    ix = np.flatnonzero(valid)
    flat = xy[ix, 1] * W + xy[ix, 0]
    order = np.lexsort((source_id[ix], depth[ix], flat))
    ix = ix[order[np.r_[True, np.diff(flat[order]) != 0]]]
    cell = xy[ix, 1]*W + xy[ix, 0]
    np.testing.assert_array_equal(cell, np.flatnonzero(raster_depth))
    z = raster_depth.ravel()[cell]
    np.testing.assert_array_equal(np.clip(depth[ix]/50, 0, 1).astype(np.float16).astype(np.float32)*50, z)
    return xyz[ix[(z > .5) & (z < 20)]]


def xyz_from_working_depth(depth, calibration):
    nw, nh = calibration["intrinsics"]["image_size_px"]
    K = np.array(calibration["intrinsics"]["K"])
    to_lidar = np.array(calibration["T_lidar_camera"])
    to_camera = np.array(calibration["T_camera_lidar"])
    y, x = np.nonzero((depth > .5) & (depth < 20))
    native_uv = (np.column_stack((x, y))+.5) * [nw/W, nh/H] - .5
    rays = (native_uv-K[:2, 2]) / K.diagonal()[:2]
    camera_xyz = np.column_stack((rays, np.ones(len(y)))) * depth[y, x, None]
    lidar = camera_xyz @ to_lidar[:3, :3].T + to_lidar[:3, 3]
    back = lidar @ to_camera[:3, :3].T + to_camera[:3, 3]
    uv = back[:, :2] / back[:, 2, None] * K.diagonal()[:2] + K[:2, 2]
    np.testing.assert_array_equal(np.floor((uv+.5)*[W/nw, H/nh]), np.column_stack((x,y)))
    np.testing.assert_allclose(back[:, 2], depth[y, x], atol=1e-7)
    return lidar


def space_figure(folder, depths, calibration, record):
    clouds = [measured_xyz(folder, depths[0], calibration["intrinsics"]["image_size_px"])]
    clouds.extend(xyz_from_working_depth(d, calibration) for d in depths[1:])
    counts = [len(d) for d in clouds]
    np.testing.assert_array_equal(counts, [((d > .5) & (d < 20)).sum() for d in depths])
    union = np.vstack(clouds)
    lower, upper = np.floor(union.min(axis=0)), np.ceil(union.max(axis=0))
    lower[0] = min(0, lower[0])
    fig = plt.figure(figsize=(14.4, 8.3), facecolor="#F8FAFA")
    fig.text(.035, .954, "近处点云的空间分布", size=22, weight="bold", va="center")
    fig.text(.035, .898, "南区验证　"+record["sample"]+"　　相机光轴深度大于 0.5 米且小于 20 米。",
             color="#405C6A", fontsize=11)
    legend(fig, SPACE_COLORS)
    for stage, running in enumerate(np.cumsum(counts)):
        left = .040 + stage*.323
        fig.text(left+.011, .845, f"{STAGES[stage]}　{running:,} 点", size=14, weight="bold")
        space = fig.add_axes([left, .445, .30, .402], projection="3d", proj_type="ortho")
        space.view_init(elev=26, azim=-131)
        space.set_box_aspect(upper-lower)
        for fn, axis in ((space.set_xlim, 0), (space.set_ylim, 1), (space.set_zlim, 2)):
            fn(lower[axis], upper[axis])
        space.set_xlabel("前向 (m)", labelpad=1)
        space.set_ylabel("左向 (m)", labelpad=1)
        space.set_zlabel("高 (m)", labelpad=-2)
        space.tick_params(labelsize=8, pad=0)
        top = fig.add_axes([left+.024, .109, .254, .299], facecolor="#F8FAFA")
        top.set_aspect("equal", adjustable="box")
        top.set_xlim(upper[1],lower[1])
        top.set_ylim(lower[0],upper[0])
        top.set_xlabel("横向 (m)，左为正", fontsize=9)
        top.set_ylabel("前向 (m)", fontsize=9)
        top.tick_params(labelsize=8)
        top.spines[["top","right"]].set_visible(False)
        top.grid(color="#D7E2E4", lw=.6)
        top.set_axisbelow(True)
        for j in (1, 0, 2):
            if j > stage:
                continue
            x, y, z = clouds[j].T
            kw = dict(color=SPACE_COLORS[j], marker=".", linewidths=0, s=2, alpha=.9)
            space.scatter(x, y, z, depthshade=False, **kw)
            top.scatter(y, x, **kw)
    fig.text(.035, .445, "俯视", color="#405C6A", size=10, weight="bold")
    fig.text(.035, .026, "同一雷达坐标系、视角和轴范围。蓝色取实测回波三维坐标，橙色和玫红色按工作像素中心的深度反投影。",
             color="#405C6A", size=10)
    fig.savefig(OUT / "南区近处三维点云.png", dpi=150)
    plt.close(fig)
    return counts


def main():
    results = read(OUT / "点数核对.json")
    lookup = {r["sample"]: r for r in results["frames"]}
    protocol = read(DS / "training_protocol.json")
    root = (DS / protocol["data"]["sample_root"]).resolve()
    working = (DS / protocol["data"]["working_cache_root"]).resolve()
    calibration = read(root / "calibration.json")
    original, history = read(LOCAL/"cache_index.json"), read(HIST/"cache_index.json")
    for role, sid in EXAMPLES.items():
        row = next(r for r in map(json.loads, (DS/(role+".jsonl")).read_text().splitlines()) if r["sample_id"] == sid)
        with np.load(working / row["cache_file"], allow_pickle=False) as f:
            rgb = f["rgb"][1:-1]
        depths, counts = layers(sid, original[sid], history[sid])
        assert rgb.shape == (H, W, 3) and counts == [lookup[sid][k] for k in ("measured","local","history")]
        camera_figure(rgb, depths, lookup[sid])
        if role == "validation":
            near = space_figure(root / row["frame_dir"], depths, calibration, lookup[sid])
            (OUT/"空间图计数.json").write_text(json.dumps(dict(sample=sid, sources=near, cumulative=np.cumsum(near).tolist(),
                                                       meters_open_interval=[.5,20]), ensure_ascii=False)+"\n")
        print(role, sid, counts, flush=True)


if __name__ == "__main__":
    main()
