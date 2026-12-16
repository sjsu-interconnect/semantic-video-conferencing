# FINAL GRAPHS for the report: reads the run logs (v1.log ... v7.log, h264_h265.log, ssf.log)
# and draws every comparison as a PNG in --out.
#   python3 make_final_graphs.py --logs ~/workspace/final_project/final_one/results --out graphs
# (The logs hold every per-clip line, so they are enough; the *.csv files have the same numbers.)
import argparse, glob, os, re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p = argparse.ArgumentParser()
p.add_argument("--logs", default=".", help="folder with the .log files (searched recursively)")
p.add_argument("--out", default="graphs")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

ROW = re.compile(r"^\s+(\S+)\s+([\d.]+) kbps \| CLIP ([\d.]+) \| LPIPS ([\d.]+) \| PSNR\s+([\d.]+) \| SSIM ([\d.]+)")
CLIPLINE = re.compile(r"^\[(\d+)/\d+\] (\S+):")
per = defaultdict(dict)                         # per[method][clip] = (kbps, clip, lpips, psnr, ssim)
for path in sorted(glob.glob(os.path.join(os.path.expanduser(args.logs), "**", "*.log"), recursive=True)):
    clip = None
    for line in open(path, errors="ignore"):
        m = CLIPLINE.match(line)
        if m:
            clip = m.group(2); continue
        m = ROW.match(line)
        if m and clip:
            per[m.group(1)][clip] = tuple(float(x) for x in m.groups()[1:])
if not per:
    raise SystemExit("no results found in " + args.logs)
mean = {k: np.mean(np.array(list(v.values())), axis=0) for k, v in per.items()}
clips = sorted(set.intersection(*[set(v) for v in per.values()]))
print(f"{len(per)} methods, {len(clips)} clips in common:", ", ".join(sorted(per)))

# ---------------------------------------------------------------- style (validated categorical palette)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C = {"h264": "#2a78d6", "ours": "#eb6834", "v7": "#1baf7a", "ssf": "#eda100", "h265": "#6250d6"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.titlecolor": INK, "axes.titlesize": 12.5, "axes.titleweight": "bold"})
MET = [(1, "Semantic similarity - CLIP (person)", "higher = better"), (2, "LPIPS (person)", "lower = better"),
       (3, "PSNR (person, dB)", "higher = better"), (4, "SSIM (person)", "higher = better")]
OURS = [m for m in ("v1", "v2", "v3", "v4", "v5") if m in mean]


def series(prefix):
    ks = sorted((k for k in mean if k.startswith(prefix)), key=lambda k: mean[k][0])
    return ks, np.array([mean[k] for k in ks]) if ks else np.zeros((0, 5))


GROUPS = [("x264_", "H.264", C["h264"], "o"), ("x265_", "H.265", C["h265"], "s"), ("ssf_", "SSF (neural)", C["ssf"], "^"),
          ("v7_", "v7: person via H.265", C["v7"], "D")]


def style(ax, xlabel="data rate (kbps, log scale)"):
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)


def note(fig, text):
    fig.text(0.01, 0.005, text, color=INK2, fontsize=8.5, ha="left", va="bottom")


def rate_panel(ax, i, title, hint, label_ours=True):
    for prefix, name, col, mk in GROUPS:
        ks, a = series(prefix)
        if len(ks):
            ax.plot(a[:, 0], a[:, i], "-", color=col, lw=2, marker=mk, ms=7, mec=SURF, mew=1.5, label=name, zorder=3)
    a = np.array([mean[k] for k in OURS])
    ax.plot(a[:, 0], a[:, i], "-", color=C["ours"], lw=2, marker="o", ms=8, mec=SURF, mew=1.5,
            label="ours v1 to v5 (TAESD)", zorder=4)
    if label_ours:
        for k, row in zip(OURS, a):
            ax.annotate(k, (row[0], row[i]), xytext=(5, 6), textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log"); ax.set_title(f"{title}  ({hint})", loc="left"); style(ax)


FOOT = "40 VCD webcam clips (TH subset), 640x360, 15 fps, 150 frames each. Metrics measured on the person only."

# ---------------------------------------------------------------- 1. all four metrics vs kbps (one picture)
fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
for ax, (i, t, h) in zip(axes.ravel(), MET):
    rate_panel(ax, i, t, h)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.suptitle("Quality vs data rate: our codec vs H.264, H.265, SSF", y=0.955, fontsize=15, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.02, 1, 0.93)); note(fig, FOOT)
fig.savefig(os.path.join(args.out, "01_all_metrics_vs_kbps.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 2-5. one big graph per metric
for n, (i, t, h) in enumerate(MET, start=2):
    fig, ax = plt.subplots(figsize=(10, 6))
    rate_panel(ax, i, t, h)
    ax.legend(frameon=False, fontsize=9.5, loc="best")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); note(fig, FOOT)
    name = {1: "semantic_similarity", 2: "lpips", 3: "psnr", 4: "ssim"}[i]
    fig.savefig(os.path.join(args.out, f"0{n}_{name}_vs_kbps.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 6. kbps of every method (bar, log)
order = OURS + ["v7_50k", "v7_100k", "v7_200k"] + [k for k, _ in sorted(((k, mean[k][0]) for k in mean if k[:4] in ("x264", "x265", "ssf_")), key=lambda x: (x[0][:4], x[1]))]
order = [k for k in order if k in mean]
col_of = lambda k: C["ours"] if k in OURS else C["v7"] if k.startswith("v7") else C["h264"] if k.startswith("x264") else C["h265"] if k.startswith("x265") else C["ssf"]
fig, ax = plt.subplots(figsize=(11, 8))
y = np.arange(len(order))[::-1]
ax.barh(y, [mean[k][0] for k in order], color=[col_of(k) for k in order], height=0.7, edgecolor=SURF, linewidth=2)
for yy, k in zip(y, order):
    ax.text(mean[k][0] * 1.06, yy, f"{mean[k][0]:,.0f}", va="center", fontsize=9, color=INK)
ax.set_yticks(y, order); ax.set_xscale("log"); ax.set_xlim(20, 12000)
ax.set_title("Data rate of every method (mean of 40 clips, log scale)", loc="left")
style(ax, "kbps (lower = less data)"); ax.tick_params(axis="y", length=0)
ax.legend(handles=[Line2D([], [], color=c, lw=8, label=n) for n, c in
                   (("ours v1-v5", C["ours"]), ("v7", C["v7"]), ("H.264", C["h264"]), ("H.265", C["h265"]), ("SSF", C["ssf"]))],
          frameon=False, loc="lower right", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(args.out, "06_kbps_all_methods.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 7. our versions step by step (two panels, no dual axis)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2))
ks = OURS + (["v7_100k"] if "v7_100k" in mean else [])
x = np.arange(len(ks))
b = a1.bar(x, [mean[k][0] for k in ks], color=[col_of(k) for k in ks], width=0.62, edgecolor=SURF, linewidth=2)
for xx, k in zip(x, ks):
    a1.text(xx, mean[k][0] * 1.08, f"{mean[k][0]:,.0f}", ha="center", fontsize=9.5, color=INK)
a1.set_yscale("log"); a1.set_xticks(x, ks); a1.set_ylim(50, 12000)
a1.set_title("Data rate per version (kbps, log)", loc="left"); style(a1, None)
for i_, (k0, k1) in enumerate(zip(ks[:-1], ks[1:])):
    if k1 in OURS:
        a1.text(i_ + 0.5, 60, f"-{100 * (1 - mean[k1][0] / mean[k0][0]):.0f}%", ha="center", fontsize=9, color=INK2)
n_ours = len([k for k in ks if k in OURS])
a2.plot(x[:n_ours], [mean[k][1] for k in ks[:n_ours]], "-o", color=C["ours"], lw=2, ms=8, mec=SURF, mew=1.5)
for xx, k in zip(x[n_ours:], ks[n_ours:]):
    a2.plot(xx, mean[k][1], "D", color=C["v7"], ms=9, mec=SURF, mew=1.5)
for xx, k in zip(x, ks):
    a2.annotate(f"{mean[k][1]:.3f}", (xx, mean[k][1]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5)
for ref, name, col in (("x264_100k", "H.264 @100k", C["h264"]), ("x265_100k", "H.265 @100k", C["h265"])):
    if ref in mean:
        a2.axhline(mean[ref][1], color=col, lw=1.2, ls=(0, (4, 3)))
        a2.text(len(ks) - 0.6, mean[ref][1] + 0.0008, f"{name} ({mean[ref][0]:.0f} kbps)", color=INK2, fontsize=8.5, ha="right")
a2.set_xticks(x, ks); a2.set_ylim(0.935, 0.965)
a2.set_title("Person CLIP per version (higher = better)", loc="left"); style(a2, None)
fig.suptitle("Our codec, version by version", fontsize=14, fontweight="bold", color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); note(fig, FOOT)
fig.savefig(os.path.join(args.out, "07_versions_step_by_step.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 8. all four metrics per version (small multiples)
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
ks = OURS + [k for k in ("v7_50k", "v7_100k", "v7_200k") if k in mean]
for ax, (i, t, h) in zip(axes, MET):
    vals = [mean[k][i] for k in ks]
    ax.bar(range(len(ks)), vals, color=[col_of(k) for k in ks], width=0.65, edgecolor=SURF, linewidth=2)
    lo, hi = min(vals), max(vals); pad = (hi - lo) * 0.6 + 1e-3
    ax.set_ylim(lo - pad, hi + pad * 0.6)
    ax.set_xticks(range(len(ks)), [k.replace("_", "\n") for k in ks], fontsize=8.5)
    ax.set_title(f"{t.split(' (')[0]}\n({h})", loc="left", fontsize=11); style(ax, None)
fig.suptitle("Quality of each version (person), v1-v5 = TAESD, v7 = H.265 person", fontsize=13.5, fontweight="bold", color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.04, 1, 0.92)); note(fig, FOOT + " Bars start above zero to show differences.")
fig.savefig(os.path.join(args.out, "08_quality_per_version.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 9. kbps each codec needs to reach v5's CLIP
target = mean["v5"][1] if "v5" in mean else 0.945
need = []
for prefix, name, col, _ in GROUPS:
    ks_, a = series(prefix)
    if len(ks_) and a[0, 1] <= target <= a[-1, 1]:
        need.append((name, float(np.exp(np.interp(target, a[:, 1], np.log(a[:, 0])))), col))
    elif len(ks_) and target < a[0, 1]:
        need.append((name + " (lowest point)", float(a[0, 0]), col))
need.append(("ours v5", float(mean["v5"][0]), C["ours"]))
need.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.barh(range(len(need))[::-1], [r[1] for r in need], color=[r[2] for r in need], height=0.6, edgecolor=SURF, linewidth=2)
for yy, r in zip(range(len(need))[::-1], need):
    ax.text(r[1] + 3, yy, f"{r[1]:.0f} kbps", va="center", fontsize=10, color=INK)
ax.set_yticks(range(len(need))[::-1], [r[0] for r in need]); ax.tick_params(axis="y", length=0)
ax.set_title(f"Data needed for the same person CLIP as v5 ({target:.3f})", loc="left")
style(ax, "kbps (lower = better compression)"); ax.set_xlim(0, max(r[1] for r in need) * 1.25)
fig.tight_layout(rect=(0, 0.05, 1, 1)); note(fig, "Read off each codec's measured rate-quality curve (log-linear between points). 40 VCD clips.")
fig.savefig(os.path.join(args.out, "09_kbps_for_same_clip.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 10. per-clip spread of kbps (strip plot)
ks = [k for k in ("v3", "v4", "v5", "v7_100k", "x264_100k", "x265_100k", "ssf_q1") if k in per]
fig, ax = plt.subplots(figsize=(11, 5.2))
rng = np.random.default_rng(0)
for j, k in enumerate(ks):
    v = np.array([per[k][c][0] for c in clips])
    ax.scatter(j + rng.uniform(-0.18, 0.18, len(v)), v, s=28, color=col_of(k), alpha=0.75, edgecolor=SURF, linewidth=0.8)
    ax.plot([j - 0.28, j + 0.28], [np.median(v)] * 2, color=INK, lw=2)
    ax.text(j + 0.3, np.median(v), f"{np.median(v):.0f}", va="center", fontsize=8.5, color=INK2)
ax.set_xticks(range(len(ks)), ks); ax.set_title("Data rate per clip (each dot = one clip, line = median)", loc="left")
style(ax, None); ax.set_ylabel("kbps")
fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, "Ours varies with how much the person moves; H.264/H.265 are held near their target by rate control.")
fig.savefig(os.path.join(args.out, "10_kbps_per_clip.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 11. per-clip spread of CLIP
ks = [k for k in ("v1", "v3", "v4", "v5", "v7_100k", "x264_100k", "x265_100k", "ssf_q1") if k in per]
fig, ax = plt.subplots(figsize=(12, 5.2))
for j, k in enumerate(ks):
    v = np.array([per[k][c][1] for c in clips])
    ax.scatter(j + rng.uniform(-0.18, 0.18, len(v)), v, s=28, color=col_of(k), alpha=0.75, edgecolor=SURF, linewidth=0.8)
    ax.plot([j - 0.28, j + 0.28], [np.median(v)] * 2, color=INK, lw=2)
    ax.text(j + 0.3, np.median(v), f"{np.median(v):.3f}", va="center", fontsize=8.5, color=INK2)
ax.set_xticks(range(len(ks)), [f"{k}\n{mean[k][0]:.0f} kbps" for k in ks], fontsize=9)
ax.set_title("Person CLIP per clip (each dot = one clip, line = median)", loc="left"); style(ax, None)
ax.set_ylabel("CLIP similarity (higher = better)")
fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, FOOT)
fig.savefig(os.path.join(args.out, "11_clip_per_clip.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 12-13. clip by clip: ours vs H.265 (scatter, y = x line)
for n, (a_k, b_k) in ((12, ("v5", "x265_100k")), (13, ("v7_100k", "x265_100k"))):
    if a_k not in per or b_k not in per:
        continue
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
    for ax, i, t in ((axs[0], 1, "CLIP (person)"), (axs[1], 3, "PSNR (person, dB)")):
        xa = np.array([per[b_k][c][i] for c in clips]); ya = np.array([per[a_k][c][i] for c in clips])
        lo, hi = min(xa.min(), ya.min()), max(xa.max(), ya.max()); pad = (hi - lo) * 0.05
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK2, lw=1, ls=(0, (4, 3)))
        ax.scatter(xa, ya, s=40, color=col_of(a_k), edgecolor=SURF, linewidth=1, zorder=3)
        wins = int((ya > xa).sum())
        ax.set_title(f"{t}: {a_k} better on {wins} of {len(clips)} clips", loc="left", fontsize=11.5)
        ax.set_xlabel(f"{b_k} ({mean[b_k][0]:.0f} kbps)"); ax.set_ylabel(f"{a_k} ({mean[a_k][0]:.0f} kbps)")
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad); style(ax, None)
        ax.set_xlabel(f"{b_k} ({mean[b_k][0]:.0f} kbps)")
    fig.suptitle(f"Clip by clip: {a_k} vs {b_k}  (above the dashed line = {a_k} better)", fontsize=13.5,
                 fontweight="bold", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94)); note(fig, "Each dot = one VCD clip.")
    fig.savefig(os.path.join(args.out, f"{n}_clip_by_clip_{a_k}_vs_{b_k}.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 14. compression ratio vs raw video
RAW = 640 * 360 * 3 * 15 * 8 / 1000
ks = OURS + [k for k in ("v7_100k", "x264_100k", "x265_100k", "ssf_q1") if k in mean]
fig, ax = plt.subplots(figsize=(11, 5.2))
y = np.arange(len(ks))[::-1]
ax.barh(y, [RAW / mean[k][0] for k in ks], color=[col_of(k) for k in ks], height=0.65, edgecolor=SURF, linewidth=2)
for yy, k in zip(y, ks):
    ax.text(RAW / mean[k][0] * 1.06, yy, f"{RAW / mean[k][0]:,.0f}x smaller  ({mean[k][0]:,.0f} kbps)", va="center", fontsize=9, color=INK)
ax.set_yticks(y, ks); ax.set_xscale("log"); ax.set_xlim(8, 8000); ax.tick_params(axis="y", length=0)
ax.set_title(f"How many times smaller than raw video ({RAW:,.0f} kbps)", loc="left")
style(ax, "compression ratio = raw kbps / kbps (log scale, higher = smaller)")
fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, "Ratio from mean kbps. " + FOOT)
fig.savefig(os.path.join(args.out, "14_compression_ratio.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- 15. summary table as an image
rows = OURS + [k for k in order if k not in OURS]
fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 1.2)); ax.axis("off")
cell = [[k, f"{mean[k][0]:,.1f}", f"{mean[k][1]:.3f}", f"{mean[k][2]:.3f}", f"{mean[k][3]:.1f}", f"{mean[k][4]:.3f}"] for k in rows]
tb = ax.table(cellText=cell, colLabels=["method", "kbps", "CLIP", "LPIPS", "PSNR (dB)", "SSIM"], loc="center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.35)
for (r, c_), cl in tb.get_celld().items():
    cl.set_edgecolor(GRID)
    if r == 0:
        cl.set_facecolor("#1a2744"); cl.set_text_props(color="white", weight="bold")
    elif c_ == 0:
        cl.set_text_props(color=INK, weight="bold"); cl.set_facecolor(SURF)
ax.set_title("All results (mean of 40 clips, person metrics)", loc="left", fontsize=13)
fig.savefig(os.path.join(args.out, "15_results_table.png"), dpi=170, bbox_inches="tight", pad_inches=0.25); plt.close(fig)

# ---------------------------------------------------------------- 16-18. per-clip spread of LPIPS, PSNR, SSIM (like 11)
for n, (i, t, h) in ((16, MET[1]), (17, MET[2]), (18, MET[3])):
    ks = [k for k in ("v1", "v3", "v4", "v5", "v7_100k", "x264_100k", "x265_100k", "ssf_q1") if k in per]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    rng = np.random.default_rng(0)
    fmt = "{:.1f}" if i == 3 else "{:.3f}"
    for j, k in enumerate(ks):
        v = np.array([per[k][c][i] for c in clips])
        ax.scatter(j + rng.uniform(-0.18, 0.18, len(v)), v, s=28, color=col_of(k), alpha=0.75, edgecolor=SURF, linewidth=0.8)
        ax.plot([j - 0.28, j + 0.28], [np.median(v)] * 2, color=INK, lw=2)
        ax.text(j + 0.3, np.median(v), fmt.format(np.median(v)), va="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(ks)), [f"{k}\n{mean[k][0]:.0f} kbps" for k in ks], fontsize=9)
    ax.set_title(f"{t} per clip ({h}; each dot = one clip, line = median)", loc="left"); style(ax, None)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); note(fig, FOOT)
    fig.savefig(os.path.join(args.out, f"{n}_{t.split(' ')[0].lower()}_per_clip.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- one picture per clip: the 4 metrics vs kbps for that clip
clip_dir = os.path.join(args.out, "per_clip")
os.makedirs(clip_dir, exist_ok=True)
for c in clips:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    for ax, (i, t, h) in zip(axes.ravel(), MET):
        for prefix, name, col, mk in GROUPS:
            ks = sorted((k for k in per if k.startswith(prefix)), key=lambda k: per[k][c][0])
            if ks:
                ax.plot([per[k][c][0] for k in ks], [per[k][c][i] for k in ks], "-", color=col, lw=2, marker=mk,
                        ms=6.5, mec=SURF, mew=1.2, label=name, zorder=3)
        ax.plot([per[k][c][0] for k in OURS], [per[k][c][i] for k in OURS], "-", color=C["ours"], lw=2, marker="o",
                ms=7.5, mec=SURF, mew=1.2, label="ours v1 to v5 (TAESD)", zorder=4)
        for k in OURS:
            ax.annotate(k, (per[k][c][0], per[k][c][i]), xytext=(4, 5), textcoords="offset points", fontsize=8.5)
        ax.set_xscale("log"); ax.set_title(f"{t}  ({h})", loc="left", fontsize=11.5); style(ax)
    hh, ll = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.995), fontsize=9.5)
    fig.suptitle(f"Clip {c}", y=0.955, fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93)); note(fig, "One VCD clip, 150 frames at 15 fps. Person metrics.")
    fig.savefig(os.path.join(clip_dir, f"clip_{c}.png"), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- per-clip table (CSV) with every method side by side
with open(os.path.join(args.out, "per_clip_all_methods.csv"), "w") as fh:
    meths = OURS + [k for k in order if k not in OURS]
    fh.write("clip," + ",".join(f"{m}_{q}" for m in meths for q in ("kbps", "clip", "lpips", "psnr", "ssim")) + "\n")
    for c in clips:
        fh.write(c + "," + ",".join(f"{v:g}" for m in meths for v in per[m][c]) + "\n")

# ---------------------------------------------------------------- 19-23. one graph per metric: x = clip, one line per method (about 100 kbps)
CMP = [(k, lab) for k, lab in (("v5", "ours v5"), ("v7_100k", "v7 (person via H.265)"), ("x264_100k", "H.264 @100k"),
                               ("x265_100k", "H.265 @100k"), ("ssf_q1", "SSF q1")) if k in per]
MK = {"v5": "o", "v7_100k": "D", "x264_100k": "o", "x265_100k": "s", "ssf_q1": "^"}
xs = np.arange(1, len(clips) + 1)
for n, (i, t, h) in ((19, (1, "CLIP similarity (person)", "semantic, higher = better")), (20, MET[1]), (21, MET[2]),
                     (22, MET[3]), (23, (0, "Data rate (kbps)", "lower = less data"))):
    fig, ax = plt.subplots(figsize=(15, 5.6))
    for k, lab in CMP:
        ax.plot(xs, [per[k][c][i] for c in clips], "-", color=col_of(k), lw=1.6, marker=MK[k], ms=5.5,
                mec=SURF, mew=1, label=f"{lab} ({mean[k][0]:.0f} kbps, mean {mean[k][i]:.3g})", alpha=0.95)
    ax.set_xticks(xs, [f"{j}" for j in xs], fontsize=8.5); ax.set_xlim(0.3, len(clips) + 0.7)
    ax.set_title(f"{t} for each clip  ({h})", loc="left"); style(ax, "clip number (1-40, names in clip_numbers.txt)")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    note(fig, "40 VCD clips, 150 frames at 15 fps; person metrics. Methods compared at about 100 kbps.")
    name = {0: "kbps", 1: "clip", 2: "lpips", 3: "psnr", 4: "ssim"}[i]
    fig.savefig(os.path.join(args.out, f"{n}_{name}_each_clip.png"), dpi=170); plt.close(fig)
with open(os.path.join(args.out, "clip_numbers.txt"), "w") as fh:
    fh.write("".join(f"{j}\t{c}\n" for j, c in zip(xs, clips)))
print("saved graphs in", os.path.abspath(args.out))
