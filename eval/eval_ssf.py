# FINAL EVALUATION - NEURAL CODEC BASELINE: SSF (Scale-Space Flow, Agustsson et al. CVPR 2020)
# from CompressAI (pretrained, not trained by us). Full frame (person + real room), like H.264.
#
# How SSF works: first frame = compressed picture (key frame); next frames = predicted from the last
# frame with learned motion, and only the correction is sent. We start a new key frame every --gop frames.
# SSF has quality levels 1 (least data) ... 9 (most data); each level = its own trained model.
# For every clip and level: encode, count the real compressed bytes, and measure
#   kbps, CLIP, LPIPS, PSNR, SSIM on the person   (see eval_common.py)
#
# Needs:  pip install compressai     (GPU strongly recommended)
# Run on AWS, from the folder that holds eval_common.py:
#   python eval_ssf.py --clips ~/vcd_360 --out ~/final/ssf_test --max-clips 1 --frames 30 --qualities 1   (quick test)
#   python eval_ssf.py --clips ~/vcd_360 --out ~/final/ssf                                                (all 40 clips)
# Output (names start with the --out folder name): <name>_per_clip.csv, <name>_summary.csv (one row per level: ssf_q1, ssf_q2, ...)
import argparse, os, sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import H, W, Evaluator, Results, add_common_args, list_clips

p = argparse.ArgumentParser(description="CompressAI SSF baseline on the VCD clips")
add_common_args(p, "~/final/ssf")
p.add_argument("--qualities", default="1,2,3,5,7", help="SSF quality levels (1..9)")
p.add_argument("--gop", type=int, default=30, help="new key frame every N frames (same as our codec)")
p.add_argument("--random-weights", action="store_true", help=argparse.SUPPRESS)   # offline code test only
args = p.parse_args()

from compressai.zoo import ssf2020

PAD_H = (H + 63) // 64 * 64          # SSF needs sizes divisible by 64: 360 -> 384 (640 is fine)


def count_bytes(x):
    """CompressAI returns nested lists / dicts of byte strings: add up every byte."""
    if isinstance(x, (bytes, bytearray)):
        return len(x)
    if isinstance(x, dict):
        return sum(count_bytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(count_bytes(v) for v in x)
    return 0


def to_tensor(bgr, device):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().to(device) / 255.0
    return F.pad(t, (0, 0, 0, PAD_H - H), mode="replicate")


def to_bgr(t):
    img = t[0, :, :H, :W].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def run_ssf(model, frames, device):
    """Encode frame by frame; the encoder's reconstruction is what the decoder rebuilds from the bytes."""
    total, rec, ref = 0, [], None
    for i, f in enumerate(frames):
        x = to_tensor(f, device)
        if i % args.gop == 0:
            x_hat, out = model.encode_keyframe(x)
        else:
            x_hat, out = model.encode_inter(x, ref)
        total += count_bytes(out["strings"]) + 4          # + 4 bytes length per frame, like our codec
        ref = x_hat
        rec.append(to_bgr(x_hat))
    return rec, total


ev = Evaluator(args)
device = ev.device
levels = [int(q) for q in args.qualities.split(",") if q]
models = {}
for q in levels:
    m = ssf2020(q, pretrained=not args.random_weights).to(device).eval()
    m.update(force=True)                                  # prepare the entropy coder tables
    models[q] = m
print("SSF levels ready:", levels)

res = Results(args.out)
clips = list_clips(args)
for ci, path in enumerate(clips):
    name = os.path.basename(path).split("_")[0][:12]
    frames = ev.read_clip(path)
    if not frames:
        print(f"[{ci + 1}/{len(clips)}] {name}: could not read, skipped")
        continue
    seconds = len(frames) / args.fps
    masks = [ev.person_mask(f) for f in frames]
    print(f"[{ci + 1}/{len(clips)}] {name}: {len(frames)} frames", flush=True)
    for q in levels:
        rec, total = run_ssf(models[q], frames, device)
        ev.save(name, f"ssf_q{q}", frames, rec)
        res.add(name, f"ssf_q{q}", total, seconds, ev.quality(frames, rec, masks))
res.finish()
