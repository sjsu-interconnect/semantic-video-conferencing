# SHARED PARTS of the final evaluation scripts (eval_h264_h265.py, eval_ssf.py, later eval_v1.py ... eval_v7.py).
# Every script uses exactly the same: clips, frames, person mask and metrics -> the results can be compared.
#
#   frames   VCD clip, 640x360, every 2nd frame (15 fps), first 150 frames (10 s)
#   mask     SegFormer-b0 person mask of the ORIGINAL frame, grown 25 px (same as the earlier evaluations)
#   metrics  (all on the person, original vs received)
#     kbps           data per second  = total bytes x 8 / seconds / 1000
#     clip_person    CLIP similarity of the person cut-out      (1 = same meaning,  higher = better)
#     lpips_person   LPIPS distance of the person cut-out       (0 = looks the same, lower = better)
#     psnr_person    PSNR inside the person mask, dB            (higher = better)
#     ssim_person    SSIM inside the person mask                (1 = same, higher = better)
#   CLIP and LPIPS on every 5th frame, PSNR and SSIM on every frame.
import shutil
import subprocess
import csv, glob, math, os, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

W, H = 640, 360
RAW_BYTES = W * H * 3                      # one raw frame = 691,200 bytes
METRICS = ["kbps", "clip_person", "lpips_person", "psnr_person", "ssim_person",
           "clip_bg", "lpips_bg", "psnr_bg", "ssim_bg"]


def add_common_args(p, out_default):
    p.add_argument("--clips", default=os.path.expanduser("~/vcd_360"), help="folder with the 640x360 .mp4 clips")
    p.add_argument("--out", default=os.path.expanduser(out_default))
    p.add_argument("--max-clips", type=int, default=0, help="only the first N clips (0 = all)")
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--frames", type=int, default=150, help="max frames per clip (150 = 10 s at 15 fps)")
    p.add_argument("--dilate", type=int, default=25)
    p.add_argument("--metric-every", type=int, default=5, help="CLIP/LPIPS on every Nth frame")
    p.add_argument("--save-videos", type=int, default=-1,
                   help="save source + output videos for the first N clips (-1 = all, 0 = none) in <out>/videos")


class Evaluator:
    """Loads SegFormer, CLIP and LPIPS once; gives person masks and the 4 quality numbers."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Running on", torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU (slow)")
        from transformers import CLIPModel, CLIPProcessor, SegformerForSemanticSegmentation
        import lpips
        d = self.device
        self.seg = SegformerForSemanticSegmentation.from_pretrained("s3nh/SegFormer-b0-person-segmentation").to(d).eval()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(d).eval()
        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.lp = lpips.LPIPS(net="alex", verbose=False).to(d).eval()
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
        self.small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        print("Metric models ready")

    # ---------------------------------------------------------------- input
    def read_clip(self, path):
        cap = cv2.VideoCapture(path)
        step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) / self.args.fps))
        frames, i = [], 0
        while len(frames) < self.args.frames:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                frames.append(cv2.resize(f, (W, H)) if f.shape[:2] != (H, W) else f)
            i += 1
        cap.release()
        return frames

    @torch.no_grad()
    def person_mask(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = (cv2.resize(rgb, (512, 512)).astype(np.float32) / 255.0 - self.mean) / self.std
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        logits = F.interpolate(self.seg(pixel_values=t).logits.float(), size=(H, W), mode="bilinear", align_corners=False)
        m = (logits.argmax(1)[0] == 1).cpu().numpy().astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, self.small), cv2.MORPH_CLOSE, self.small)
        return cv2.dilate(m, self.kernel) if self.args.dilate > 0 else m

    # ---------------------------------------------------------------- metrics
    @staticmethod
    def _psnr(a, b, where):
        mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2)[where].mean()
        return 99.0 if mse <= 1e-10 else 10 * math.log10(255 ** 2 / mse)

    @staticmethod
    def _ssim_map(a, b):
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
        b = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
        ma, mb = blur(a), blur(b)
        va, vb, cab = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
        return ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))

    @torch.no_grad()
    def _clip(self, imgs_bgr):
        pil = [Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)) for i in imgs_bgr]
        x = self.clip_proc(images=pil, return_tensors="pt").to(self.device)
        f = self.clip.visual_projection(self.clip.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def _lpips(self, a, b):
        t = lambda i: torch.from_numpy(cv2.cvtColor(i, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().to(self.device) / 127.5 - 1
        return float(self.lp(t(a), t(b)).item())

    def save(self, clip, method, orig, recon):
        """Saves <out>/videos/<clip>_source.mp4, <clip>_<method>.mp4 and <clip>_<method>_side.mp4 (source | output).
        Written with H.264 at CRF 18 (visually lossless) only so the files are small; this is NOT what is measured."""
        n = self.args.save_videos
        self._saved = getattr(self, "_saved", [])
        if n == 0 or (n > 0 and clip not in self._saved and len(self._saved) >= n):
            return
        if clip not in self._saved:
            self._saved.append(clip)
        folder = os.path.join(self.args.out, "videos"); os.makedirs(folder, exist_ok=True)
        src = os.path.join(folder, f"{clip}_source.mp4")
        if not os.path.exists(src):
            write_video(src, orig, self.args.fps)
        write_video(os.path.join(folder, f"{clip}_{method}.mp4"), recon, self.args.fps)
        write_video(os.path.join(folder, f"{clip}_{method}_side.mp4"),
                    [np.hstack([o, r]) for o, r in zip(orig, recon)], self.args.fps)

    def quality(self, orig, recon, masks):
        """orig / recon: lists of BGR frames, masks: person masks of the original.
        Returns 8 numbers: CLIP / LPIPS / PSNR / SSIM on the PERSON (inside the mask) and on the BACKGROUND (outside)."""
        ps, ss, pb, sb = [], [], [], []
        for o, x, m in zip(orig, recon, masks):
            ssim = self._ssim_map(o, x)
            if m.any():
                ps.append(self._psnr(o, x, m > 0)); ss.append(float(ssim[m > 0].mean()))
            if (m == 0).any():
                pb.append(self._psnr(o, x, m == 0)); sb.append(float(ssim[m == 0].mean()))
        co, cx, lp, bo, bx, lb = [], [], [], [], [], []
        for i in range(0, len(orig), self.args.metric_every):
            m = masks[i]
            # background: the whole frame with the person blacked out (same area in both images)
            if (m == 0).sum() >= 50:
                keep = (m == 0)[..., None]
                a, b = orig[i] * keep, recon[i] * keep
                bo.append(a); bx.append(b); lb.append(self._lpips(a, b))
            ys, xs = np.nonzero(m)
            if len(xs) < 50:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            m3 = m[y0:y1, x0:x1, None]
            a, b = orig[i][y0:y1, x0:x1] * m3, recon[i][y0:y1, x0:x1] * m3
            co.append(a); cx.append(b)
            if min(a.shape[:2]) >= 32:
                lp.append(self._lpips(a, b))
        nan = float("nan")
        clip = lambda A, B: float((self._clip(A) * self._clip(B)).sum(-1).mean()) if A else nan
        mean = lambda v: float(np.mean(v)) if v else nan
        return {"clip_person": clip(co, cx), "lpips_person": mean(lp), "psnr_person": mean(ps), "ssim_person": mean(ss),
                "clip_bg": clip(bo, bx), "lpips_bg": mean(lb), "psnr_bg": mean(pb), "ssim_bg": mean(sb)}


def write_video(path, frames, fps):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)


def list_clips(args):
    clips = sorted(glob.glob(os.path.join(os.path.expanduser(args.clips), "*.mp4")))
    if args.max_clips:
        clips = clips[:args.max_clips]
    if not clips:
        raise SystemExit(f"no .mp4 clips found in {args.clips}")
    return clips


class Results:
    """<folder>_per_clip.csv (one row per clip and method) + <folder>_summary.csv (mean over clips) + a printed table.
    The file names start with the --out folder name, e.g. --out ~/final_eval/results/ssf -> ssf_summary.csv"""

    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.out, self.rows, self.t0 = out, [], time.time()
        self.prefix = os.path.basename(os.path.normpath(out))        # e.g. "ssf" -> ssf_per_clip.csv
        self.fh = open(os.path.join(out, f"{self.prefix}_per_clip.csv"), "w", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=["clip", "method"] + METRICS)
        self.w.writeheader()

    def add(self, clip, method, total_bytes, seconds, q):
        row = {"clip": clip, "method": method, "kbps": round(total_bytes * 8 / seconds / 1000, 2)}
        row.update({k: round(v, 4) for k, v in q.items()})
        self.w.writerow(row); self.fh.flush(); self.rows.append(row)
        print(f"      {method:12s} {row['kbps']:9.1f} kbps | PERSON CLIP {row['clip_person']:.3f} LPIPS {row['lpips_person']:.3f}"
              f" PSNR {row['psnr_person']:5.1f} SSIM {row['ssim_person']:.3f} | BACKGROUND CLIP {row['clip_bg']:.3f}"
              f" LPIPS {row['lpips_bg']:.3f} PSNR {row['psnr_bg']:5.1f} SSIM {row['ssim_bg']:.3f}", flush=True)

    def finish(self):
        self.fh.close()
        methods = list(dict.fromkeys(r["method"] for r in self.rows))
        summary = []
        for m in methods:
            rs = [r for r in self.rows if r["method"] == m]
            s = {"method": m, "clips": len(rs)}
            for k in METRICS:
                v = np.array([r[k] for r in rs], np.float64)
                s[k] = round(float(np.nanmean(v)), 4) if np.isfinite(v).any() else float("nan")
            summary.append(s)
        with open(os.path.join(self.out, f"{self.prefix}_summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["method", "clips"] + METRICS)
            w.writeheader(); w.writerows(summary)
        print(f"\nDone in {(time.time() - self.t0) / 60:.1f} min. Mean over all clips:")
        print(f"{'':22s}{'---------- person ----------':>30s}  {'-------- background --------':>30s}")
        print(f"{'method':12s} {'kbps':>9s} {'CLIP':>7s} {'LPIPS':>7s} {'PSNR':>7s} {'SSIM':>7s}  "
              f"{'CLIP':>7s} {'LPIPS':>7s} {'PSNR':>7s} {'SSIM':>7s}")
        for s in summary:
            print(f"{s['method']:12s} {s['kbps']:9.1f} {s['clip_person']:7.3f} {s['lpips_person']:7.3f} "
                  f"{s['psnr_person']:7.1f} {s['ssim_person']:7.3f}  {s['clip_bg']:7.3f} {s['lpips_bg']:7.3f} "
                  f"{s['psnr_bg']:7.1f} {s['ssim_bg']:7.3f}")
        print(f"Saved {self.prefix}_per_clip.csv and {self.prefix}_summary.csv in", os.path.abspath(self.out))
        self._copy_best(methods)

    def _copy_best(self, methods):
        """For each method: the clip with the highest person CLIP -> videos/best_<method>/ (source, output, side by side)."""
        vids = os.path.join(self.out, "videos")
        if not os.path.isdir(vids):
            return
        print("\nBest clip per method (highest person CLIP):")
        for m in methods:
            rs = [r for r in self.rows if r["method"] == m and np.isfinite(r["clip_person"])]
            if not rs:
                continue
            b = max(rs, key=lambda r: r["clip_person"])
            dst = os.path.join(vids, f"best_{m}"); os.makedirs(dst, exist_ok=True)
            for name in (f"{b['clip']}_source.mp4", f"{b['clip']}_{m}.mp4", f"{b['clip']}_{m}_side.mp4"):
                if os.path.exists(os.path.join(vids, name)):
                    shutil.copy(os.path.join(vids, name), dst)
            print(f"  {m:12s} {b['clip']}  (CLIP {b['clip_person']:.3f}, {b['kbps']:.1f} kbps) -> videos/best_{m}/")
