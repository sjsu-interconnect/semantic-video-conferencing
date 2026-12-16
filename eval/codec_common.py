# SHARED LOOP for v3 ... v6 of the final evaluation: the person is sent as CHANGES of the TAESD latent.
#   mask   : only the OUTLINE of the person (a few points), not resent if it barely moved (v2_codec.MaskEncoder)
#   latent : a "latent coder" (v2_codec.LatentCoder, v3_codec.LatentCoderV3, v6_codec.LatentCoderV6)
#            sends only what changed since the last frame, rounded; key frame every 30 frames
# The sender and the receiver each run their own coder; the receiver only sees the bytes. The script checks
# every frame that both sides have the same latent (else it stops with an error), then measures the result.
# Bytes counted per frame: mask bytes + 4, latent bytes + 4, + 5 header. Room JSON once (zipped) + 5.
import os

import numpy as np

from eval_common import Evaluator, Results, list_clips
from semantic_common import MSG_HEADER, Semantic
from v2_codec import MaskDecoder, MaskEncoder, latent_region


def run_versions(args, versions):
    """versions: list of (method name, function that makes a NEW latent coder, given the black latent)."""
    ev = Evaluator(args)
    sem = Semantic(args, ev.device)
    res = Results(args.out)
    clips = list_clips(args)
    for ci, path in enumerate(clips):
        name = os.path.basename(path).split("_")[0][:12]
        frames = ev.read_clip(path)
        if not frames:
            print(f"[{ci + 1}/{len(clips)}] {name}: could not read, skipped")
            continue
        n, seconds = len(frames), len(frames) / args.fps
        masks = [ev.person_mask(f) for f in frames]
        print(f"[{ci + 1}/{len(clips)}] {name}: {n} frames", flush=True)
        room_bytes, back = sem.room(frames, masks)                  # room: JSON once, painted once

        # mask as outline: what the receiver really has, and what it cost
        menc, mdec = MaskEncoder(), MaskDecoder()
        rx_masks, mask_bytes, lats = [], [], []
        for f, m in zip(frames, masks):
            data, _ = menc.encode(m)
            m_rx = mdec.decode(data)
            rx_masks.append(m_rx); mask_bytes.append(len(data) + 4)
            lats.append(np.frombuffer(sem.vae_encode(sem.person_only(f, m_rx)), np.uint8))

        for method, make in versions:
            enc, dec = make(sem.black_latent), make(sem.black_latent)
            rec, lat_bytes = [], []
            for i in range(n):
                region = latent_region(rx_masks[i])
                payload, enc_ref = enc.encode(lats[i], region, i)     # sender
                lat_rx = dec.decode(payload, region, i)               # receiver, from the bytes only
                if not np.array_equal(enc_ref, lat_rx):
                    raise RuntimeError(f"{method}: sender and receiver out of step at frame {i}")
                lat_bytes.append(len(payload) + 4)
                rec.append(sem.composite(sem.vae_decode(lat_rx.tobytes()), rx_masks[i], back))
            total = sum(mask_bytes) + sum(lat_bytes) + n * MSG_HEADER + room_bytes
            sent = sum(1 for b in lat_bytes if b > 4)                 # frames that carried a person update
            print(f"      {method}: person updated on {sent} of {n} frames ({sent / seconds:.1f} per second)")
            ev.save(name, method, frames, rec)
            res.add(name, method, total, seconds, ev.quality(frames, rec, masks))
    res.finish()
