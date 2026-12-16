# RESULTS FOR ONE SCENARIO (table + 3 report graphs), same calculation as Scenarios 2 and 3 (make_scenarios234.py):
#   1. ROI VAE + RONI text (ours)  = person-on-black run of ours (step 8/16/32) + outline/header/JSON bits
#   2. Entire frame H.265 / H.264  = whole-frame run (eval_h264_h265.py)
#   3. ROI H.265 / H.264 + RONI text = person-on-black H.265 / H.264 + the same outline/header/JSON bits
# Every method is compared at the person CLIP of ours at step 8 (log-bitrate interpolation).
#
# Run (laptop or server, needs numpy + matplotlib):
#   python scenario_results.py --seg <seg>_per_clip.csv --full <full>_per_clip.csv --overhead overhead_per_clip.csv \
#          --title "Scenario 5: own moving person, moving camera" --tag s5 --out ~/final_eval/results/s5_graphs
# Output: <tag>_three_methods.png, <tag>_clip.png, <tag>_4metrics.png, <tag>_results.csv, and a printed table.
import argparse, collections, csv, math, os
import numpy as np, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--seg", required=True, help="eval_segmented.py per-clip CSV (person on black)")
p.add_argument("--full", required=True, help="eval_h264_h265.py per-clip CSV (whole frame)")
p.add_argument("--overhead", required=True, help="overhead_bits.py per-clip CSV")
p.add_argument("--title", default="Scenario 5")
p.add_argument("--tag", default="s5")
p.add_argument("--out", default=".")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

RAW = 82944
K = ["50k", "100k", "300k", "1000k"]
M = {"kbps": "kbps", "CLIP": "clip_person", "LPIPS": "lpips_person", "PSNR": "psnr_person", "SSIM": "ssim_person"}


def load(path):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[r["clip"]][r["method"]] = r
    return d


seg, full = load(a.seg), load(a.full)
ov = {r["clip"]: float(r["overhead_kbps"]) for r in csv.DictReader(open(a.overhead)) if r["clip"] != "MEAN"}
clips = sorted(c for c in ov if c in seg and c in full)
print(f"{len(clips)} clips in all three files" + (f"  (skipped: {sorted((set(ov) | set(seg) | set(full)) - set(clips))})"
                                                   if len(clips) < max(len(ov), len(seg), len(full)) else ""))


def curve(src, methods, add_ov):
    out = {}
    for name, col in M.items():
        out[name] = [np.mean([float(src[c][m][col]) + (ov[c] if add_ov and name == "kbps" else 0) for c in clips])
                     for m in methods]
    return out


def est(x, y, t):
    for i in range(len(x) - 1):
        if min(y[i], y[i + 1]) <= t <= max(y[i], y[i + 1]) and y[i] != y[i + 1]:
            return math.exp(math.log(x[i]) + (t - y[i]) / (y[i + 1] - y[i]) * (math.log(x[i + 1]) - math.log(x[i])))
    return None


C = {"ours": curve(seg, ["ours_sd_q8", "ours_sd_q16", "ours_sd_q32"], True),
     "full265": curve(full, ["x265_" + k for k in K], False), "full264": curve(full, ["x264_" + k for k in K], False),
     "roi265": curve(seg, ["x265_" + k for k in K], True), "roi264": curve(seg, ["x264_" + k for k in K], True)}
t, ours = C["ours"]["CLIP"][0], C["ours"]["kbps"][0]
res = {"1": ours}
for key, src in (("2 H.265", "full265"), ("2 H.264", "full264"), ("3 H.265", "roi265"), ("3 H.264", "roi264")):
    res[key] = est(C[src]["kbps"], C[src]["CLIP"], t)
labels = {"1": "1. ROI VAE\n+ RONI text (ours)", "2 H.265": "2. Entire frame\nH.265", "2 H.264": "2. Entire frame\nH.264",
          "3 H.265": "3. ROI H.265\n+ RONI text", "3 H.264": "3. ROI H.264\n+ RONI text"}
cols = {"1": "#C44E52", "2 H.265": "#55A868", "2 H.264": "#4C72B0", "3 H.265": "#8172B3", "3 H.264": "#B39BD6"}

# ---- table ----
print(f"\n{a.title} ({len(clips)} clips): same person CLIP = {t:.4f}")
print(f"  {'method':28s} {'kbps':>8s} {'CR':>6s}   ours compared with it")
with open(os.path.join(a.out, f"{a.tag}_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["method", "kbps", "CR", "ours_vs_it_percent"])
    for k, v in res.items():
        name = labels[k].replace("\n", " ")
        if v is None:
            print(f"  {name:28s} outside the measured range"); w.writerow([name, "", "", ""]); continue
        diff = (ours - v) / v * 100
        txt = "-" if k == "1" else (f"{-diff:.0f}% fewer bits" if diff < 0 else f"{diff:.0f}% more bits")
        print(f"  {name:28s} {v:8.1f} {RAW / v:6.0f}   {txt}")
        w.writerow([name, round(v, 1), round(RAW / v), round(diff, 1)])
print(f"  ours: person {np.mean([float(seg[c]['ours_sd_q8']['kbps']) for c in clips]):.1f} kbps"
      f" + outline/header/text {np.mean([ov[c] for c in clips]):.1f} kbps")

# ---- 1) bar graph ----
fig, ax = plt.subplots(figsize=(10, 5))
for i, k in enumerate(labels):
    v = res[k]
    if v is None:
        ax.text(i, 15, "outside range", ha="center", va="bottom", fontsize=10, color="#777"); continue
    ax.bar(i, v, color=cols[k], width=0.6)
    ax.text(i, v + 6, f"{v:.0f} kbps\nCR = {RAW / v:.0f}", ha="center", va="bottom", fontsize=10)
ax.set_xlim(-0.5, 4.5); ax.set_xticks(range(5), list(labels.values()), fontsize=10)
ax.set_ylabel("Bitrate needed in kbps\n(lower is better)", fontsize=11)
ax.set_xlabel(f"Method (all at the same person CLIP = {t:.3f})", fontsize=11)
ax.set_title(f"{a.title} ({len(clips)} clips)", fontsize=12)
ax.set_ylim(0, max(v for v in res.values() if v) * 1.25); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{a.tag}_three_methods.png"), dpi=180); plt.close(fig)

# ---- 2) CLIP graph with explanation ----
S = [("H.264 whole frame", "full264", "#4C72B0", "s", "-"), ("H.265 whole frame", "full265", "#55A868", "^", "-"),
     ("H.265 ROI + RONI as text", "roi265", "#8172B3", "D", "--"), ("Ours: ROI VAE + RONI as text", "ours", "#C44E52", "o", "-")]
cross_key = {"full264": "2 H.264", "full265": "2 H.265", "roi265": "3 H.265"}
fig = plt.figure(figsize=(15, 7.2)); ax = fig.add_axes([0.06, 0.12, 0.6, 0.76]); tx = fig.add_axes([0.69, 0.12, 0.3, 0.76]); tx.axis("off")
for n, src, c, mk, ls in S:
    x = [RAW / k for k in C[src]["kbps"]]
    ax.plot(x, C[src]["CLIP"], marker=mk, ms=9, lw=2.8 if src == "ours" else 1.7, ls=ls, color=c, label=n)
    labs = ["step 8", "step 16", "step 32"] if src == "ours" else K
    if src in ("ours", "full265"):
        for xi, yi, l in zip(x, C[src]["CLIP"], labs):
            ax.annotate(l, (xi, yi), textcoords="offset points", xytext=(6, -14) if src == "ours" else (5, 5), fontsize=8.5, color=c)
    if src in cross_key and res[cross_key[src]]:
        ax.plot([RAW / res[cross_key[src]]], [t], "x", ms=14, mew=3, color=c)
ax.axhline(t, color="gray", ls=":", lw=1.4)
ax.annotate(f"same quality as ours (CLIP {t:.3f})", (0.01, t), xycoords=("axes fraction", "data"), xytext=(0, 6),
            textcoords="offset points", fontsize=9.5, color="gray")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}×"))
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([100, 200, 300, 500, 1000, 2000])
ax.set_xlabel("Compression ratio = original ÷ compressed bitrate  (log scale; further RIGHT = fewer bits sent)", fontsize=11)
ax.set_ylabel("Person CLIP similarity  (higher = person looks more like the original)", fontsize=11)
ax.set_title(f"{a.title} ({len(clips)} clips), whole frame: person CLIP vs compression ratio", fontsize=12.5)
ax.grid(alpha=.3, which="both"); ax.legend(loc="lower left", fontsize=9.5)
txt = ("WHAT IS CLIP?\nCLIP is an AI model that turns a picture into a\n'meaning' vector. We compare the person in the\n"
       "received video with the original person:\n  1.00 = looks like the same person\n  lower = looks less like them\n"
       "It checks if the person is RECOGNISABLE,\nnot if every pixel is identical.\n\nHOW TO READ THIS GRAPH\n"
       "• Each point = one setting of one method\n• Further RIGHT = fewer bits sent\n• Higher UP = person looks more like the original\n"
       "• So up-and-right is better\n• The dotted line = the quality ours reaches\n   at step 8; × = where each other method\n   reaches that same quality\n\n"
       "RESULT AT THE SAME CLIP\n")
for n, src, *_ in S[:3]:
    v = res[cross_key[src]]
    if v: txt += f"• {n}: {RAW / v:.0f}×  ({v:.0f} kbps)\n"
txt += f"• Ours (step 8): {RAW / ours:.0f}×  ({ours:.0f} kbps)\n\n"
if res["2 H.265"]:
    d = (ours - res["2 H.265"]) / res["2 H.265"] * 100
    txt += f"→ ours sends {-d:.0f}% fewer bits\n   than H.265 for the same CLIP" if d < 0 else f"→ ours sends {d:.0f}% more bits\n   than H.265 for the same CLIP"
tx.text(0, 1, txt, va="top", fontsize=10, linespacing=1.35, bbox=dict(boxstyle="round,pad=0.6", fc="#F7F7F7", ec="#BBBBBB"))
fig.savefig(os.path.join(a.out, f"{a.tag}_clip.png"), dpi=200); plt.close(fig)

# ---- 3) four metrics ----
ylab = {"CLIP": "Person CLIP similarity\n(higher = better)", "LPIPS": "Person LPIPS distance\n(lower = better)",
        "PSNR": "Person PSNR in dB\n(higher = better)", "SSIM": "Person SSIM\n(higher = better)"}
fig, axs = plt.subplots(2, 2, figsize=(15, 10.5))
for ax, m in zip(axs.flat, ["CLIP", "LPIPS", "PSNR", "SSIM"]):
    for n, src, c, mk, ls in S:
        ax.plot([RAW / k for k in C[src]["kbps"]], C[src][m], marker=mk, ms=8, lw=2.6 if src == "ours" else 1.6, ls=ls, color=c, label=n)
    for x, y, l in zip([RAW / k for k in C["ours"]["kbps"]], C["ours"][m], ["step 8", "step 16", "step 32"]):
        ax.annotate(l, (x, y), textcoords="offset points", xytext=(6, -12 if m != "LPIPS" else 6), fontsize=9, color="#C44E52")
    ax.set_xscale("log"); ax.set_title(f"Person {m}", fontsize=12)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}×"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([100, 200, 300, 500, 1000, 2000])
    ax.set_xlabel("Compression ratio = original ÷ compressed bitrate\n(log scale; further right = fewer bits sent)")
    ax.set_ylabel(ylab[m]); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=9)
fig.suptitle(f"{a.title} ({len(clips)} clips), WHOLE FRAME: what each method sends vs how good the person looks", fontsize=14)
fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{a.tag}_4metrics.png"), dpi=200); plt.close(fig)
print(f"\nSaved in {a.out}: {a.tag}_three_methods.png, {a.tag}_clip.png, {a.tag}_4metrics.png, {a.tag}_results.csv")
