"""Render the southern empirical distributions and the maximum road-roughness example."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from diagnose_inputs import HERE, read, rows, targets
from terrain import ORIGIN, RELEASE, ROT, STATS_RADIUS, STEP, choose_pixels, neighborhoods

BLUE, ORANGE, INK = "#14678a", "#ad501e", "#203740"
FEATURES = {"hag_m": "离地高度（米）", "roughness_m": "去坡度粗糙度（米）",
            "reflectivity": "单点反射强度（设备值）", "reflectivity_mean": "邻域平均反射强度（设备值）",
            "reflectivity_std": "邻域反射强度标准差（设备值）"}


def style():
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(), "font.size": 10,
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.edgecolor": "#8999a0", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def draw_distributions(cohort, curves, ranges):
    fig, axes = plt.subplots(len(FEATURES), 2, figsize=(10.9, 12.1))
    fig.subplots_adjust(left=.082, right=.975, top=.875, bottom=.052, wspace=.20, hspace=.83)
    fig.text(.082, .976, "相机判为道路的点，地表数值如何分布", fontsize=19, va="top")
    scope = "南区全部验证帧" if cohort == "all" else "南区同帧有道路及不可通行区实测标注的 150 帧"
    fig.text(.082, .939, scope + "   ·   纵轴为不超过横轴读数的有效点比例", fontsize=11)
    labels = [("road_camera_road", "真道路，判对", BLUE, "-"),
              ("blocked_camera_road", "真不可通行区，误判道路", ORANGE, "--")]
    lines = [Line2D([0], [0], color=col, ls=ls, lw=2.4, label=lab) for _, lab, col, ls in labels]
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(.074, .931),
               ncol=2, frameon=False, handlelength=3.1)
    for i, (feature, name) in enumerate(FEATURES.items()):
        groups = ranges["summary"][feature]["groups"]
        for col, scale in enumerate(("full", "central")):
            ax = axes[i, col]
            plot = curves[feature][scale]
            x = np.asarray(plot["x"])
            for key, label, color, ls in labels:
                ax.plot(x, plot["cdf"][key], color=color, ls=ls, lw=2,
                        drawstyle="steps-post" if feature == "reflectivity" else "default")
            if scale == "full":
                lo = min(groups[g]["min"] for g, *_ in labels)
                hi = max(groups[g]["max"] for g, *_ in labels)
            else:
                lo, hi = x[0], x[-1]
            ax.set(xlim=(lo, hi), ylim=(-.015, 1.025), xlabel=name, yticks=[0, .5, 1])
            ax.yaxis.set_major_formatter(ticker.PercentFormatter(1, decimals=0))
            ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
            ax.grid(axis="y", color="#d8dfe1", lw=.7)
            if i == 0:
                ax.set_title(("两组的实测全范围", "放大到判对道路的第 5–95 百分位")[col], fontsize=12, pad=9)
    fig.savefig(OUT / f"feature_cdf_{cohort}.png", dpi=150)
    plt.close(fig)


def draw_class_ranges(ranges):
    fig, axes = plt.subplots(2, 2, figsize=(10.9, 5.7))
    fig.subplots_adjust(left=.11, right=.975, top=.76, bottom=.07, hspace=.55, wspace=.42)
    fig.text(.045, .958, "四类地表特征的实测范围", fontsize=18, va="top")
    legend = [Line2D([0], [0], color="#657b84", marker="|", lw=1, label="最小至最大"),
              Line2D([0], [0], color="#197591", lw=6, label="中间 90%（P5–P95）"),
              Line2D([0], [0], color=INK, marker="o", ls="none", label="中位数")]
    fig.legend(handles=legend, bbox_to_anchor=(.038, .915), loc="upper left", ncol=3, frameon=False)
    classes = ("crop", "road", "harvested", "blocked")
    names = ("未收割作物", "道路", "已收区", "不可通行区")
    for ax, (feat, title) in zip(axes.flat, list(FEATURES.items())[:4]):
        for y, group in enumerate(classes):
            s = ranges["summary"][feat]["groups"][group]
            ax.plot([s["min"], s["max"]], [y, y], color="#738a92", lw=1, marker="|", ms=8)
            ax.plot([s["p05"], s["p95"]], [y, y], color="#197591", lw=6, solid_capstyle="butt")
            ax.plot(s["p50"], y, "o", ms=5, mec="white", mew=.7, color=INK)
        ax.set(yticks=range(4), yticklabels=names, ylim=(3.6, -.6))
        ax.set_title(title, loc="left", fontsize=11)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(6))
        ax.grid(axis="x", color="#dce3e6", lw=.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.savefig(OUT / "four_class_ranges.png", dpi=145)
    plt.close(fig)


def draw_example():
    result = read(OUT / "road_neighborhood.json")["witness"]
    sid = result["sample_id"]
    i, row = next((i, r) for i, r in enumerate(rows("validation")) if r["sample_id"] == sid)
    src = RELEASE / row["frame_dir"]
    with np.load(src / "fusion.npz", allow_pickle=False) as f:
        source, uv, local, depth, refl = [f[k] for k in ("source_index", "uv", "xyz", "depth_m", "intensity")]
    flat, idx = choose_pixels(source, uv, depth, local[:, 2], refl)
    xx, yy = result["working_xy"]
    center = idx[np.flatnonzero(flat == yy*416 + xx).item()]
    xyz = local.astype("f8") @ ROT.T + ORIGIN
    cells, inv = np.unique(np.floor(xyz[:, :2]/STEP).astype("i4"), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    neigh = neighborhoods(cells, STATS_RADIUS)[0][inv[center]]
    take = np.isin(inv, neigh[neigh >= 0])
    assert take.sum() == result["native_visible_returns"]
    labels = np.full(len(xyz), -1, dtype="i2")
    labels[idx] = targets()[i].ravel()[flat]
    label_counts = [int(np.sum(take & (labels == k))) for k in (0, 1, 2, 3, 255)]
    assert label_counts == result["representative_label_counts"] and sum(label_counts) == take.sum()
    pt = uv[center]
    xy = uv[take]
    with Image.open(src / "image.png") as f:
        rgb = np.asarray(f.convert("RGB"))
    h, w = rgb.shape[:2]
    pad = 36
    left, top = np.maximum(0, np.floor(xy.min(0)).astype(int) - pad)
    right, bottom = np.minimum([w-1, h-1], np.ceil(xy.max(0)).astype(int) + pad)
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.2), gridspec_kw={"width_ratios": [1, 1, .90]})
    fig.subplots_adjust(left=.03, right=.98, top=.79, bottom=.22, wspace=.29)
    fig.text(.029, .966, "真道路粗糙度最高的位置，邻域内实际测到了什么", fontsize=17, va="top")
    axs[0].imshow(rgb)
    axs[0].add_patch(Rectangle((left, top), right-left, bottom-top, fill=False, edgecolor="white", lw=1.6))
    axs[0].set_title("原图与取景范围", loc="left")
    axs[0].axis("off")
    axs[1].imshow(rgb)
    for cls, label, color in ((1, "道路", "#4bb3fc"), (3, "不可通行区", "#e74781"), (255, "未标注", "#bbc5c9")):
        k = take & (labels == cls)
        axs[1].scatter(*uv[k].T, s=11, c=color, linewidths=.25, edgecolors="black")
        axs[2].scatter(xyz[k, 0], xyz[k, 2], s=16, c=color, alpha=.85, linewidths=.3, edgecolors="#55646a",
                       label=f"{label}  {k.sum()}")
    axs[1].scatter(*pt, s=100, fc="none", ec="black", lw=2.8)
    axs[1].scatter(*pt, s=100, fc="none", ec="white", lw=1.0)
    axs[1].set(xlim=(left, right), ylim=(bottom, top), title="同一邻域的点投影回原图")
    axs[1].axis("off")
    axs[2].scatter(xyz[center, 0], xyz[center, 2], s=90, fc="none", ec="black", lw=1.3)
    axs[2].set(xlabel="车体前向坐标（米）", ylabel="车体高度（米）", title="同一批回波的侧视图")
    axs[2].grid(axis="y", color="#d8dfe1", lw=.7)
    handles, labels_txt = axs[2].get_legend_handles_labels()
    fig.legend(handles, labels_txt, ncol=3, frameon=False, bbox_to_anchor=(.025, .073),
               loc="lower left", handlelength=.9)
    fig.text(.03, .018, f"圆环为被标作道路的中心点。颜色取自人工标注。此例按道路粗糙度最大值选取。  {sid}", fontsize=9)
    fig.savefig(OUT / "maximum_road_roughness.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    style()
    curves = read(OUT / "feature_cdf.json")
    ranges = read(OUT / "feature_ranges.json")["cohorts"]
    draw_class_ranges(ranges["all"])
    for cohort, data in curves.items():
        draw_distributions(cohort, data, ranges[cohort])
    draw_example()
