# COMPRESS THE SEGMENTED CLIPS (person on black)  (new file; does not change any existing script)
#
# Input: the clips made by make_segmented.py (only the person, everything else black).
# The SAME clips go through every method, so the numbers can be compared fairly:
#   x264_<k>k / x265_<k>k   H.264 / H.265 (FFmpeg, preset medium) at --kbps
#   ours_sd_q<step>         our codec: full SD VAE latent -> only the changes, rounded with step --q,
#                           arithmetic coder, key frame every 30 frames (same coder as before)
# Quality (CLIP, LPIPS, PSNR, SSIM) is measured on the person: inside the area that is not black in the
# segmented clip (+ the SegFormer person mask), the same area for every method. 15 fps, first 10 s.
# Compression ratio = original (raw, uncompressed) bitrate / compressed bitrate
#   raw = 640 x 360 x 3 colours x 8 bits x 15 frames/s = 82,944 kbps
#
# Run on the server (from ~/final_eval/eval):
#   python eval_segmented.py --clips ~/vcd_360_segmented --max-clips 1 --frames 30 --out ~/final_eval/results/seg_test   (quick test)
#   python eval_segmented.py --clips ~/vcd_360_segmented --max-clips 5 --out ~/final_eval/results/seg5
# Output: seg5_per_clip.csv, seg5_summary.csv, seg5_ratio.csv (with compression ratio), videos in <out>/videos
import argparse, csv, os, subprocess, sys, tempfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import H, W, Evaluator, Results, add_common_args, list_clips

p = argparse.ArgumentParser(description="H.264 / H.265 / ours on the segmented (person on black) clips")
add_common_args(p, "~/final_eval/results/seg5")
p.add_argument("--methods", default="x264,x265,ours", help="any of: x264, x265, ours")
p.add_argument("--kbps", default="50,100,300,1000", help="H.264 / H.265 bitrates")
p.add_argument("--preset", default="medium")
p.add_argument("--q", default="8,16,32", help="our rounding steps")
p.add_argument("--dead-zone", type=float, default=1.0)
p.add_argument("--key-every", type=int, default=30)
args = p.parse_args()
methods = {m.strip() for m in args.methods.split(",") if m.strip()}
RAW_KBPS = W * H * 3 * 8 * args.fps / 1000


def run_ffmpeg(frames, codec, kbps, tmp):
    path = os.path.join(tmp, f"{codec}_{kbps}.mp4")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(args.fps), "-i", "-", "-c:v", codec, "-b:v", f"{kbps}k", "-maxrate", f"{kbps}k",
           "-bufsize", f"{2 * kbps}k", "-preset", args.preset, "-pix_fmt", "yuv420p"]
    if codec == "libx265":
        cmd += ["-x265-params", "log-level=error"]
    subprocess.run(cmd + [path], input=b"".join(f.tobytes() for f in frames), check=True)
    size = os.path.getsize(path)
    cap, out = cv2.VideoCapture(path), []
    while len(out) < len(frames):
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    while len(out) < len(frames):
        out.append(out[-1])
    return out, size


def load_vae(device):
    from diffusers import AutoencoderKL
    from semantic_common import Semantic
    s = Semantic.__new__(Semantic)
    s.device, s.vae_kind, s.vae_dtype = device, "sd", torch.float32
    s.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32).to(device).eval()
    s.black_latent = np.frombuffer(s.vae_encode(np.zeros((H, W, 3), np.uint8)), np.uint8)
    return s


def run_ours(vae, frames, masks, q):
    from v2_codec import latent_region
    from v3_codec import LatentCoderV3
    enc = LatentCoderV3(q, args.key_every, args.dead_zone, 1, black=vae.black_latent)
    dec = LatentCoderV3(q, args.key_every, args.dead_zone, 1, black=vae.black_latent)
    rec, total = [], 0
    for i, (f, m) in enumerate(zip(frames, masks)):
        lat = np.frombuffer(vae.vae_encode(f), np.uint8)
        region = latent_region(m)
        payload, enc_ref = enc.encode(lat, region, i)          # sender
        lat_rx = dec.decode(payload, region, i)                # receiver, from the bytes only
        if not np.array_equal(enc_ref, lat_rx):
            raise RuntimeError(f"ours: sender and receiver out of step at frame {i}")
        total += len(payload) + 4
        rec.append(vae.vae_decode(lat_rx.tobytes()))
    return rec, total


FILL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def person_area(ev, f):
    """Area to measure: everything that is NOT black in the segmented frame, joined with the SegFormer mask
    (so dark clothes / hair inside the person are not left out)."""
    nonblack = (f.max(axis=2) > 10).astype(np.uint8)
    nonblack = cv2.morphologyEx(nonblack, cv2.MORPH_CLOSE, FILL)
    return np.maximum(nonblack, ev.person_mask(f))


ev = Evaluator(args)
vae = load_vae(ev.device) if "ours" in methods else None
if vae is not None:
    print("Full SD VAE ready")
res = Results(args.out)
clips = list_clips(args)
rates = [int(k) for k in args.kbps.split(",") if k]
steps = [int(x) for x in args.q.split(",") if x]
for ci, path in enumerate(clips):
    name = os.path.basename(path).split("_")[0][:12]
    frames = ev.read_clip(path)
    if not frames:
        print(f"[{ci + 1}/{len(clips)}] {name}: could not read, skipped")
        continue
    seconds = len(frames) / args.fps
    masks = [person_area(ev, f) for f in frames]
    print(f"[{ci + 1}/{len(clips)}] {name}: {len(frames)} frames (segmented clip)", flush=True)

    def done(method, rec, size):
        ev.save(name, method, frames, rec)
        res.add(name, method, size, seconds, ev.quality(frames, rec, masks))

    with tempfile.TemporaryDirectory() as tmp:
        for codec, tag in (("libx264", "x264"), ("libx265", "x265")):
            if tag in methods:
                for kb in rates:
                    rec, size = run_ffmpeg(frames, codec, kb, tmp)
                    done(f"{tag}_{kb}k", rec, size)
    if vae is not None:
        for q in steps:
            rec, size = run_ours(vae, frames, masks, q)
            done(f"ours_sd_q{q}", rec, size)
res.finish()

# ---------------------------------------------------------------- compression ratio table
summ = os.path.join(args.out, f"{res.prefix}_summary.csv")
rows = list(csv.DictReader(open(summ)))
out = os.path.join(args.out, f"{res.prefix}_ratio.csv")
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["method", "clips", "kbps", "compression_ratio", "clip_person", "lpips_person", "psnr_person", "ssim_person"])
    print(f"\nCompression ratio = raw {RAW_KBPS:,.0f} kbps / compressed kbps  (person only, mean over clips)")
    print(f"{'method':14s} {'kbps':>8s} {'ratio':>8s} {'CLIP':>7s} {'LPIPS':>7s} {'PSNR':>7s} {'SSIM':>7s}")
    for r in rows:
        kb = float(r["kbps"]); ratio = RAW_KBPS / kb
        w.writerow([r["method"], r["clips"], kb, round(ratio, 1), r["clip_person"], r["lpips_person"],
                    r["psnr_person"], r["ssim_person"]])
        print(f"{r['method']:14s} {kb:8.1f} {ratio:7.0f}x {float(r['clip_person']):7.3f} {float(r['lpips_person']):7.3f}"
              f" {float(r['psnr_person']):7.1f} {float(r['ssim_person']):7.3f}")
print("Saved", out)
