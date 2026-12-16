# FINAL EVALUATION - BASELINES: H.264 and H.265 on the full frame (person + real room).
# For every clip: encode with FFmpeg at 50, 100, 300, 1000 kbps, decode, and measure
#   kbps (real, from the file size), CLIP, LPIPS, PSNR, SSIM on the person   (see eval_common.py)
# Same settings as the earlier evaluation: preset medium, 4:2:0.
#
# Run on AWS (GPU), from the folder that holds eval_common.py:
#   python eval_h264_h265.py --clips ~/vcd_360 --out ~/final/h264_h265 --max-clips 1 --frames 30   (quick test)
#   python eval_h264_h265.py --clips ~/vcd_360 --out ~/final/h264_h265                             (all 40 clips)
# Output (names start with the --out folder name): <name>_per_clip.csv, <name>_summary.csv (8 rows: x264_50k ... x265_1000k)
import argparse, os, subprocess, sys, tempfile

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import H, W, Evaluator, Results, add_common_args, list_clips

p = argparse.ArgumentParser(description="H.264 / H.265 baselines on the VCD clips")
add_common_args(p, "~/final/h264_h265")
p.add_argument("--kbps", default="50,100,300,1000", help="target bitrates")
p.add_argument("--codecs", default="libx264,libx265")
p.add_argument("--preset", default="medium")
args = p.parse_args()


def run_codec(frames, codec, kbps, tmp):
    """Encode -> file size in bytes, then decode -> frames."""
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


ev = Evaluator(args)
res = Results(args.out)
clips = list_clips(args)
targets = [int(k) for k in args.kbps.split(",") if k]
codecs = [c for c in args.codecs.split(",") if c]
for ci, path in enumerate(clips):
    name = os.path.basename(path).split("_")[0][:12]
    frames = ev.read_clip(path)
    if not frames:
        print(f"[{ci + 1}/{len(clips)}] {name}: could not read, skipped")
        continue
    seconds = len(frames) / args.fps
    masks = [ev.person_mask(f) for f in frames]
    print(f"[{ci + 1}/{len(clips)}] {name}: {len(frames)} frames", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        for codec in codecs:
            for kb in targets:
                rec, size = run_codec(frames, codec, kb, tmp)
                ev.save(name, f"{codec.replace('lib', '')}_{kb}k", frames, rec)
                res.add(name, f"{codec.replace('lib', '')}_{kb}k", size, seconds, ev.quality(frames, rec, masks))
res.finish()
