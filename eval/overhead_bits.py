# EXTRA BITS OF OUR FULL METHOD, on top of the person  (new file; does not change any existing script)
#
# eval_segmented.py measures only the PERSON (person on black). A real call with our method also sends:
#   1. mask outline   the person's outline (a few points), not resent if it barely moved   + 4 length bytes / frame
#   2. headers        5 bytes per frame (1 type byte + 4 length bytes)
#   3. room JSON      Florence-2 description of the background, ONCE per call, zipped     + 5 header bytes
# This script measures these three on the ORIGINAL VCD clips (same frames, same mask as all tests),
# so:   ours full-frame kbps  =  ours person kbps (eval_segmented.py)  +  overhead kbps (this script)
# Fast: no VAE, no GLIGEN (only SegFormer + Florence-2), about 10-20 s per clip.
#
# Run on the server (from ~/final_eval/eval):
#   python overhead_bits.py --clips ~/vcd_360 --out ~/final_eval/results/overhead
#   python overhead_bits.py --clips ~/vcd_360 --no-json --out ~/final_eval/results/overhead_nojson   (skip Florence-2)
# Output: overhead_per_clip.csv (+ mean row), the JSON of every clip in overhead_json/
import argparse, csv, os, sys, zlib

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_common import Evaluator, add_common_args, list_clips
from semantic_common import MSG_HEADER, PALETTE, Semantic
from v2_codec import MaskEncoder

p = argparse.ArgumentParser(description="Bits our method sends besides the person: mask outline, headers, room JSON")
add_common_args(p, "~/final_eval/results/overhead")
p.add_argument("--max-objects", type=int, default=10, help="room objects in the JSON (same as the tests)")
p.add_argument("--no-json", action="store_true", help="skip Florence-2 (JSON = 0)")
args = p.parse_args()

ev = Evaluator(args)
flo = None
if not args.no_json:
    import cv2
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    flo = Semantic.__new__(Semantic)                      # only the Florence-2 part of our codec
    flo.args, flo.device = args, ev.device
    flo.dtype = torch.float16 if ev.device.type == "cuda" else torch.float32
    name = "florence-community/Florence-2-base"
    flo.flo = Florence2ForConditionalGeneration.from_pretrained(name, torch_dtype=flo.dtype).to(ev.device).eval()
    flo.flo_proc = AutoProcessor.from_pretrained(name)
    flo._pal_names = list(PALETTE)
    flo._pal_lab = cv2.cvtColor(np.uint8([[PALETTE[n] for n in flo._pal_names]]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    print("Florence-2 ready")

os.makedirs(os.path.join(args.out, "overhead_json"), exist_ok=True)
fields = ["clip", "seconds", "mask_bits", "header_bits", "json_bits", "mask_kbps", "header_kbps", "json_kbps", "overhead_kbps"]
rows = []
for ci, path in enumerate(list_clips(args)):
    name = os.path.basename(path).split("_")[0][:12]
    frames = ev.read_clip(path)
    if not frames:
        continue
    n, seconds = len(frames), len(frames) / args.fps
    masks = [ev.person_mask(f) for f in frames]
    menc = MaskEncoder()
    mask_bytes = sum(len(menc.encode(m)[0]) + 4 for m in masks)
    header_bytes = n * MSG_HEADER
    json_bytes = 0
    if flo is not None:
        js = flo.room_json(frames[0], masks[0])
        json_bytes = len(zlib.compress(js, 9)) + MSG_HEADER
        open(os.path.join(args.out, "overhead_json", f"{name}.json"), "wb").write(js)
    r = {"clip": name, "seconds": round(seconds, 2),
         "mask_bits": mask_bytes * 8, "header_bits": header_bytes * 8, "json_bits": json_bytes * 8}
    for k in ("mask", "header", "json"):
        r[f"{k}_kbps"] = round(r[f"{k}_bits"] / seconds / 1000, 3)
    r["overhead_kbps"] = round(r["mask_kbps"] + r["header_kbps"] + r["json_kbps"], 3)
    rows.append(r)
    print(f"[{ci + 1}] {name}: mask {r['mask_kbps']:.2f} kbps | headers {r['header_kbps']:.2f} kbps | "
          f"JSON {r['json_bits']} bits once = {r['json_kbps']:.3f} kbps | TOTAL extra {r['overhead_kbps']:.2f} kbps", flush=True)

mean = {"clip": "MEAN", "seconds": round(float(np.mean([r["seconds"] for r in rows])), 2)}
for k in fields[2:]:
    mean[k] = round(float(np.mean([r[k] for r in rows])), 3)
with open(os.path.join(args.out, "overhead_per_clip.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows + [mean])
print(f"\nMEAN over {len(rows)} clips: mask {mean['mask_kbps']:.2f} + headers {mean['header_kbps']:.2f} + "
      f"JSON {mean['json_kbps']:.3f} = {mean['overhead_kbps']:.2f} kbps extra   (JSON = {mean['json_bits']:.0f} bits once)")
print("Ours full frame kbps = ours person kbps (eval_segmented.py) + this extra")
print("Saved", os.path.join(args.out, "overhead_per_clip.csv"))
