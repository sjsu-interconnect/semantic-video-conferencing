# VERSION 3 of the per-frame latent coding. Builds on v2_codec.py (the mask coding is unchanged).
#
# What changes compared with version 2:
#   B. SKIP TINY CHANGES
#      - bigger dead zone (default 1.0 instead of 0.6): a latent value is only updated when it changed
#        by at least one full step Q. The small frame-to-frame jitter of the VAE is no longer sent.
#      - optional: update the person only every Nth frame (update_every=2 -> 7.5 updates/s);
#        in between, the decoder simply shows the last person again.
#   C. BETTER COMPRESSION THAN ZLIB
#      - an adaptive arithmetic coder (the same family as CABAC inside H.264/H.265):
#        it learns while coding how likely each value is, separately per situation ("context"):
#          * is this value zero?  context = latent channel + were the left / upper / previous-frame values zero?
#          * sign and size of non-zero values, learned per channel and per "do the neighbours change too?"
#        Values that are almost always 0 then cost only a few hundredths of a bit each.
#      - safety net: every frame is ALSO zipped with zlib, and the smaller of the two is sent
#        (1 extra byte says which), so version 3 is never worse than version 2's zlib.
# Encoder and decoder run exactly the same model, so they stay identical (closed loop, like v2).
import zlib

import numpy as np

from v2_codec import H, W, LAT_C, LAT_H, LAT_W, MaskEncoder, MaskDecoder, latent_region  # noqa: F401

PROB_BITS, PROB_ONE, MOVE = 11, 1 << 11, 5
TOP = 1 << 24
MASK32 = 0xFFFFFFFF


# ---------------------------------------------------------------- binary range coder (LZMA style)
class RangeEncoder:
    def __init__(self):
        self.low, self.range, self.cache, self.cache_size = 0, MASK32, 0, 1
        self.out = bytearray()

    def bit(self, probs, i, b):
        p = probs[i]
        bound = (self.range >> PROB_BITS) * p
        if b:
            self.low += bound
            self.range -= bound
            probs[i] = p - (p >> MOVE)
        else:
            self.range = bound
            probs[i] = p + ((PROB_ONE - p) >> MOVE)
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self._shift_low()

    def _shift_low(self):
        if self.low < 0xFF000000 or self.low > MASK32:
            carry = self.low >> 32
            temp = self.cache
            while True:
                self.out.append((temp + carry) & 0xFF)
                temp = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low & 0x00FFFFFF) << 8

    def finish(self):
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data):
        self.data, self.pos = data, 0
        self.range, self.code = MASK32, 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._byte()) & MASK32

    def _byte(self):
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def bit(self, probs, i):
        p = probs[i]
        bound = (self.range >> PROB_BITS) * p
        if self.code < bound:
            self.range = bound
            probs[i] = p + ((PROB_ONE - p) >> MOVE)
            b = 0
        else:
            self.code -= bound
            self.range -= bound
            probs[i] = p - (p >> MOVE)
            b = 1
        while self.range < TOP:
            self.range = (self.range << 8) & MASK32
            self.code = ((self.code << 8) | self._byte()) & MASK32
        return b


# ---------------------------------------------------------------- adaptive model for the residual values
UNARY_MAX = 14            # |r| = 1..15 coded as unary bins, larger values with 7 extra bits

class ResidualModel:
    """The 'learned probabilities'. One per call; encoder and decoder update it identically."""
    def __init__(self):
        self.zero = [PROB_ONE // 2] * (LAT_C * 8)
        self.sign = [PROB_ONE // 2] * LAT_C
        self.mag = [PROB_ONE // 2] * (LAT_C * 2 * (UNARY_MAX + 1))
        self.esc = [PROB_ONE // 2] * (LAT_C * 7)

    def copy(self):
        m = ResidualModel.__new__(ResidualModel)
        m.zero, m.sign, m.mag, m.esc = self.zero[:], self.sign[:], self.mag[:], self.esc[:]
        return m


def _cells(region):
    ys, xs = np.nonzero(region)
    return list(zip(ys.tolist(), xs.tolist()))

def encode_residual(r, region, prev_nz, model):
    """r: int8 array (C, H, W), zero outside region. prev_nz: bool array of last frame's non-zeros."""
    enc = RangeEncoder()
    rl = r.tolist()
    pl = prev_nz.tolist()
    cells = _cells(region)
    for c in range(LAT_C):
        rc, pc = rl[c], pl[c]
        zb, eb = c * 8, c * 7
        for y, x in cells:
            v = rc[y][x]
            nb = (1 if x > 0 and rc[y][x - 1] else 0) + (2 if y > 0 and rc[y - 1][x] else 0)
            ctx = zb + nb + (4 if pc[y][x] else 0)
            mb = (c * 2 + (1 if nb else 0)) * (UNARY_MAX + 1)
            if v == 0:
                enc.bit(model.zero, ctx, 0)
                continue
            enc.bit(model.zero, ctx, 1)
            enc.bit(model.sign, c, 1 if v < 0 else 0)
            m = abs(v) - 1
            for k in range(min(m, UNARY_MAX)):
                enc.bit(model.mag, mb + k, 1)
            if m < UNARY_MAX:
                enc.bit(model.mag, mb + m, 0)
            else:
                enc.bit(model.mag, mb + UNARY_MAX, 1)
                rest = m - UNARY_MAX
                for k in range(7):
                    enc.bit(model.esc, eb + k, (rest >> (6 - k)) & 1)
    return enc.finish()

def decode_residual(data, region, prev_nz, model):
    dec = RangeDecoder(data)
    r = [[[0] * LAT_W for _ in range(LAT_H)] for _ in range(LAT_C)]
    pl = prev_nz.tolist()
    cells = _cells(region)
    for c in range(LAT_C):
        rc, pc = r[c], pl[c]
        zb, eb = c * 8, c * 7
        for y, x in cells:
            nb = (1 if x > 0 and rc[y][x - 1] else 0) + (2 if y > 0 and rc[y - 1][x] else 0)
            ctx = zb + nb + (4 if pc[y][x] else 0)
            mb = (c * 2 + (1 if nb else 0)) * (UNARY_MAX + 1)
            if not dec.bit(model.zero, ctx):
                continue
            neg = dec.bit(model.sign, c)
            m = 0
            while m < UNARY_MAX and dec.bit(model.mag, mb + m):
                m += 1
            if m == UNARY_MAX:
                dec.bit(model.mag, mb + UNARY_MAX)          # escape flag (always 1)
                rest = 0
                for k in range(7):
                    rest = (rest << 1) | dec.bit(model.esc, eb + k)
                m += rest
            rc[y][x] = -(m + 1) if neg else (m + 1)
    return np.array(r, np.int8)


# ---------------------------------------------------------------- the latent coder (same use as v2's LatentCoder)
class LatentCoderV3:
    """Encoder: payload, ref = c.encode(latent_u8, region, t)   Decoder: ref = c.decode(payload, region, t)
    payload == b"" means 'no update this frame' (only with update_every > 1)."""
    def __init__(self, q=8, key_every=30, dead_zone=1.0, update_every=1, black=None):
        self.q, self.key_every, self.dz, self.update_every = q, key_every, dead_zone, max(1, update_every)
        self.black = (np.full((LAT_C, LAT_H, LAT_W), 128, np.int16) if black is None
                      else np.asarray(black, np.uint8).reshape(LAT_C, LAT_H, LAT_W).astype(np.int16))
        self.ref = self.black.copy()
        self.prev_nz = np.zeros((LAT_C, LAT_H, LAT_W), bool)
        self.model = ResidualModel()
        self.last_residual = None                       # for measuring what zlib would have needed
        self.last_sizes = (0, 0)                        # (arithmetic coder bytes, zlib bytes) of the last frame

    def _start(self, t):
        if t % self.key_every == 0:
            self.ref = self.black.copy()
            self.prev_nz[:] = False

    def _skip(self, t):
        return t % self.key_every != 0 and t % self.update_every != 0

    def encode(self, latent_u8, region, t):
        if self._skip(t):
            self.last_residual = None
            return b"", self.ref.astype(np.uint8)
        self._start(t)
        lat = np.asarray(latent_u8, np.uint8).reshape(LAT_C, LAT_H, LAT_W).astype(np.int16)
        diff = (lat - self.ref).astype(np.float32)
        r = np.round(diff / self.q)
        r[np.abs(diff) < self.dz * self.q] = 0
        r = np.clip(r, -127, 127).astype(np.int8)
        r[:, ~region] = 0
        trial = self.model.copy()
        ac = encode_residual(r, region, self.prev_nz, trial)
        zl = zlib.compress(r[:, region].tobytes(), 9)
        self.last_sizes = (len(ac), len(zl))
        if len(ac) <= len(zl):
            data, self.model = b"\x01" + ac, trial          # arithmetic coder (model learned from this frame)
        else:
            data = b"\x00" + zl                             # zlib was smaller; the model stays as it was
        self.ref = np.clip(self.ref + r.astype(np.int16) * self.q, 0, 255)
        self.prev_nz = r != 0
        self.last_residual = r[:, region]
        return data, self.ref.astype(np.uint8)

    def decode(self, payload, region, t):
        if self._skip(t):
            return self.ref.astype(np.uint8)
        self._start(t)
        if payload[:1] == b"\x01":
            r = decode_residual(payload[1:], region, self.prev_nz, self.model)
        else:
            r = np.zeros((LAT_C, LAT_H, LAT_W), np.int8)
            r[:, region] = np.frombuffer(zlib.decompress(payload[1:]), np.int8).reshape(LAT_C, -1)
        self.ref = np.clip(self.ref + r.astype(np.int16) * self.q, 0, 255)
        self.prev_nz = r != 0
        return self.ref.astype(np.uint8)
