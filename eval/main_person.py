# MAIN PERSON ONLY  (new file; does not change any existing script)
#
# Problem: SegFormer marks EVERY person as "person" - also people walking behind you in a station or street.
#          They are then sent as part of "the person" (costs bits) and counted in the person quality.
# Fix:     keep only the SPEAKER (the main person in front) and drop the other people.
#   frame 1:      split the person mask into separate blobs; pick the biggest blob near the centre = the speaker
#   later frames: keep the blob(s) that overlap where the speaker was in the previous frame (simple tracking),
#                 so a person walking past is dropped even if they are big for a moment
#   speaker lost for a frame (e.g. motion blur): reuse the previous speaker mask
#   then dilate by 25 px as before
# Limit: if a background person touches/overlaps the speaker in the image, the two blobs merge and are kept together.
#
# Use: put this file next to eval_common.py and start any eval script through it:
#   python main_person.py eval_v4.py --vae sd --q 8 --clips ~/dynamic_bg_sharp --out ~/final_eval/results/dyn_ours_q8_main
#   python main_person.py eval_h264_h265.py --clips ~/dynamic_bg_sharp --out ~/final_eval/results/dyn_h26x_main
# Without "main_person.py" the scripts work exactly as before (all people).
import os, runpy, sys

import cv2
import numpy as np

MIN_AREA = 0.004      # blobs smaller than 0.4 % of the frame are ignored (noise, far-away people)
KEEP_NEAR = 15        # px: blobs touching the speaker's previous area (+15 px) are kept (e.g. a hand)


def select_main(raw, prev):
    """raw: 0/1 person mask (not dilated). prev: speaker mask of the previous frame or None."""
    h, w = raw.shape
    n, lab, stats, cent = cv2.connectedComponentsWithStats(raw, connectivity=8)
    blobs = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA * h * w]
    if not blobs:
        return prev.copy() if prev is not None else np.zeros_like(raw)
    if prev is not None and prev.any():
        near = cv2.dilate(prev, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * KEEP_NEAR + 1,) * 2))
        overlap = {i: int(((lab == i) & (near > 0)).sum()) for i in blobs}
        keep = [i for i in blobs if overlap[i] > 0.2 * stats[i, cv2.CC_STAT_AREA]]
        if keep:
            return np.isin(lab, keep).astype(np.uint8)
    # first frame (or speaker lost): biggest blob, preferring blobs near the centre of the frame
    def score(i):
        dx = abs(cent[i][0] - w / 2) / (w / 2)                 # 0 = centre, 1 = edge
        return stats[i, cv2.CC_STAT_AREA] * (1.0 - 0.5 * dx)
    return (lab == max(blobs, key=score)).astype(np.uint8)


def patch():
    import torch
    import torch.nn.functional as F
    import eval_common as ec

    old_read = ec.Evaluator.read_clip

    def read_clip(self, path):                                 # new clip -> forget the previous speaker
        self._speaker = None
        return old_read(self, path)

    def person_mask(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = (cv2.resize(rgb, (512, 512)).astype(np.float32) / 255.0 - self.mean) / self.std
        t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = F.interpolate(self.seg(pixel_values=t).logits.float(), size=(ec.H, ec.W),
                                   mode="bilinear", align_corners=False)
        m = (logits.argmax(1)[0] == 1).cpu().numpy().astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, self.small), cv2.MORPH_CLOSE, self.small)
        m = select_main(m, getattr(self, "_speaker", None))     # <- the only new step
        self._speaker = m
        return cv2.dilate(m, self.kernel) if self.args.dilate > 0 else m

    ec.Evaluator.read_clip = read_clip
    ec.Evaluator.person_mask = person_mask


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python main_person.py <eval script> [its arguments]")
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    patch()
    script = os.path.join(here, sys.argv[1]) if not os.path.isabs(sys.argv[1]) else sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    print("MAIN PERSON ONLY: other people in the background are removed from the mask")
    runpy.run_path(script, run_name="__main__")
