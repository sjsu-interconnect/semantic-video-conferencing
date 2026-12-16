# VERSION 2 of the per-frame data (person mask + person latent). Pure numpy/OpenCV, no models,
# so the same file can later be used by the live edge servers.
#
# What changes compared with version 1 (43,200 bytes every frame):
#   MASK   v1: 1 bit per pixel = 28,800 bytes every frame
#          v2: only the OUTLINE of the person (a polygon, a few dozen points), zipped (~100-400 bytes).
#              If the person has hardly moved (overlap >= 98 %), nothing is sent: "same mask as before".
#   LATENT v1: all 4 x 45 x 80 values, 8 bit, every frame = 14,400 bytes
#          v2: - only the latent cells covered by the person (the rest is never shown)
#              - only the CHANGE since the previous frame (like H.264 does with pixels)
#              - the change is rounded to steps of Q (Q = 4, 8, 16 ...: bigger Q = fewer bytes, less detail)
#              - small changes are dropped (dead zone), so a still person costs almost nothing
#              - zipped (zlib)
#              - every K frames a "key frame" starts again from scratch, so errors cannot pile up
#              Encoder and decoder keep the SAME reference latent (closed loop), so they never drift apart.
import struct, zlib
import cv2
import numpy as np

H, W = 360, 640
LAT_C, LAT_H, LAT_W = 4, H // 8, W // 8


# ---------------------------------------------------------------- mask: outline only
def mask_to_polys(mask, eps=1.5, min_area=200):
    """Binary mask -> list of polygons (int arrays N x 2). eps = allowed outline error in pixels."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        p = cv2.approxPolyDP(c, eps, True)[:, 0, :]
        if len(p) >= 3:
            polys.append(p.astype(np.int32))
    return polys

def polys_to_mask(polys):
    m = np.zeros((H, W), np.uint8)
    if polys:
        cv2.fillPoly(m, [p.reshape(-1, 1, 2) for p in polys], 1)
    return m

def pack_polys(polys):
    """[number of polygons][per polygon: number of points, then x/y as steps from the previous point]"""
    out = [struct.pack(">H", len(polys))]
    for p in polys:
        d = np.diff(p, axis=0, prepend=np.zeros((1, 2), np.int32))
        out.append(struct.pack(">H", len(p)) + d.astype(">i2").tobytes())
    return zlib.compress(b"".join(out), 9)

def unpack_polys(data):
    raw = zlib.decompress(data)
    n, = struct.unpack_from(">H", raw, 0)
    pos, polys = 2, []
    for _ in range(n):
        k, = struct.unpack_from(">H", raw, pos); pos += 2
        d = np.frombuffer(raw, ">i2", count=2 * k, offset=pos).reshape(k, 2).astype(np.int32); pos += 4 * k
        polys.append(np.cumsum(d, axis=0))
    return polys

def iou(a, b):
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u

class MaskEncoder:
    """Returns (bytes to send, mask the decoder will have). b"" = 'same as last frame'."""
    def __init__(self, eps=1.5, reuse_iou=0.98):
        self.eps, self.reuse_iou, self.prev = eps, reuse_iou, None
    def encode(self, mask):
        if self.prev is not None and iou(mask > 0, self.prev > 0) >= self.reuse_iou:
            return b"", self.prev
        data = pack_polys(mask_to_polys(mask, self.eps))
        self.prev = polys_to_mask(unpack_polys(data))
        return data, self.prev

class MaskDecoder:
    def __init__(self):
        self.prev = np.zeros((H, W), np.uint8)
    def decode(self, data):
        if data:
            self.prev = polys_to_mask(unpack_polys(data))
        return self.prev

def latent_region(mask, grow=1):
    """Which latent cells (45 x 80) the person covers, grown by `grow` cells (VAE edges reach a bit further)."""
    small = cv2.resize(mask.astype(np.float32), (LAT_W, LAT_H), interpolation=cv2.INTER_AREA) > 0
    if grow > 0:
        small = cv2.dilate(small.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    return small


# ---------------------------------------------------------------- latent: only the change, rounded, zipped
class LatentCoder:
    """Used the same way on both sides. Encoder: payload, ref = c.encode(latent_u8, region, t).
    Decoder: ref = c.decode(payload, region, t). `ref` is the latent (uint8, 4 x 45 x 80) to VAE-decode.
    black = latent of an all-black frame (both sides compute it once), the starting point of key frames."""
    def __init__(self, q=8, key_every=30, dead_zone=0.6, black=None):
        self.q, self.key_every, self.dz = q, key_every, dead_zone
        self.black = (np.full((LAT_C, LAT_H, LAT_W), 128, np.int16) if black is None
                      else np.asarray(black, np.uint8).reshape(LAT_C, LAT_H, LAT_W).astype(np.int16))
        self.ref = self.black.copy()

    def _start(self, t):
        if t % self.key_every == 0:
            self.ref = self.black.copy()

    def encode(self, latent_u8, region, t):
        self._start(t)
        lat = np.asarray(latent_u8, np.uint8).reshape(LAT_C, LAT_H, LAT_W).astype(np.int16)
        diff = (lat - self.ref).astype(np.float32)
        r = np.round(diff / self.q)
        r[np.abs(diff) < self.dz * self.q] = 0
        r = np.clip(r, -127, 127).astype(np.int8)
        r[:, ~region] = 0
        self.ref = np.clip(self.ref + r.astype(np.int16) * self.q, 0, 255)
        return zlib.compress(r[:, region].tobytes(), 9), self.ref.astype(np.uint8)

    def decode(self, payload, region, t):
        self._start(t)
        r = np.zeros((LAT_C, LAT_H, LAT_W), np.int8)
        r[:, region] = np.frombuffer(zlib.decompress(payload), np.int8).reshape(LAT_C, -1)
        self.ref = np.clip(self.ref + r.astype(np.int16) * self.q, 0, 255)
        return self.ref.astype(np.uint8)
