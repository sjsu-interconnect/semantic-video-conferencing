# MAKE SEGMENTED CLIPS  (new file; does not change any existing script)
#
# For every .mp4 in --clips: keep ONLY the person, everything else black.
#   - same person mask as the evaluation: SegFormer-B0 person model, small clean-up, grown by 25 px
#   - only the MAIN person (speaker) is kept; other people in the background are removed (main_person.py)
#   - all frames are kept (30 fps, 640 x 360), so the output is the same length as the input
# Output per clip (in --out):
#   <clip>_person_640x360_30.mp4   person on black
#   <clip>_mask_640x360_30.mp4     the mask itself (white = person)        (skip with --no-mask)
#
# Run (laptop or AWS, from the eval folder; GPU is used if there is one):
#   python make_segmented.py --clips ~/workspace/final_project/vcd_360 --out ~/workspace/final_project/vcd_360_segmented
#   options: --dilate 0 (exact mask, no 25 px border)   --all-people (keep everyone)   --no-mask
import argparse, glob, os, subprocess, sys, time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from main_person import select_main

p = argparse.ArgumentParser(description="Person-only (segmented) versions of every clip")
p.add_argument("--clips", required=True, help="folder with the .mp4 clips")
p.add_argument("--out", required=True, help="folder for the segmented clips")
p.add_argument("--dilate", type=int, default=25, help="grow the mask by N px (25 = same as the evaluation)")
p.add_argument("--all-people", action="store_true", help="keep every person, not only the speaker")
p.add_argument("--no-mask", action="store_true", help="do not save the mask videos")
args = p.parse_args()

W, H = 640, 360
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from transformers import SegformerForSemanticSegmentation
seg = SegformerForSemanticSegmentation.from_pretrained("s3nh/SegFormer-b0-person-segmentation").to(device).eval()
mean = np.array([0.485, 0.456, 0.406], np.float32)
std = np.array([0.229, 0.224, 0.225], np.float32)
small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2) if args.dilate > 0 else None
print("SegFormer ready on", device)


@torch.no_grad()
def raw_mask(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = (cv2.resize(rgb, (512, 512)).astype(np.float32) / 255.0 - mean) / std
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
    logits = F.interpolate(seg(pixel_values=t).logits.float(), size=(H, W), mode="bilinear", align_corners=False)
    m = (logits.argmax(1)[0] == 1).cpu().numpy().astype(np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, small), cv2.MORPH_CLOSE, small)


def writer(path):
    return subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "slow", "-pix_fmt", "yuv420p", path],
                            stdin=subprocess.PIPE)


os.makedirs(args.out, exist_ok=True)
clips = sorted(glob.glob(os.path.join(os.path.expanduser(args.clips), "*.mp4")))
print(len(clips), "clips")
t0 = time.time()
for ci, path in enumerate(clips):
    name = os.path.splitext(os.path.basename(path))[0].replace("_640x360_30", "")
    cap = cv2.VideoCapture(path)
    wp = writer(os.path.join(args.out, f"{name}_person_640x360_30.mp4"))
    wm = None if args.no_mask else writer(os.path.join(args.out, f"{name}_mask_640x360_30.mp4"))
    prev, n = None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[:2] != (H, W):
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        m = raw_mask(f)
        if not args.all_people:
            m = select_main(m, prev)
            prev = m
        if grow is not None:
            m = cv2.dilate(m, grow)
        wp.stdin.write((f * m[..., None]).tobytes())
        if wm:
            wm.stdin.write(cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR).tobytes())
        n += 1
    cap.release()
    for w in (wp, wm):
        if w:
            w.stdin.close(); w.wait()
    print(f"[{ci + 1}/{len(clips)}] {name}: {n} frames  ({(time.time() - t0) / 60:.1f} min so far)", flush=True)
print("Done. Saved in", args.out)
