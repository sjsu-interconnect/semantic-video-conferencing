# EDGE SERVER 2 (decoder) - DESCRIPTION-ONLY VERSION.
# Receives from Edge Server 1: the encoded person (VAE latent + mask) every frame, and the room
# DESCRIPTION (JSON, a few hundred bytes) once. It paints the background ITSELF with GLIGEN from that
# JSON, decodes the person with the VAE decoder, blends the person into the background, and sends the
# finished video (JPEG) + audio to Client B. Until the painting is ready, the plain wall colour is shown.
# Use together with edge1_encoder_json_only.py.
#
# Run:  python edge2_decoder_json_only.py
# Options: --vae taesd|sd  --no-gligen  --raw-out  --quality 85  --edge1-port 7100  --client-port 7200
#          blending: --edge-erode 15  --feather 6  --harmonize 0.15  --light-wrap 0  --no-blend
# Needs:   PyTorch and: pip install "transformers>=4.56" diffusers accelerate pillow opencv-python-headless
#
# Messages: [1 byte type][4 bytes length][payload]
#   from Edge 1  : b"H" hello, b"L" latent + mask, b"S" room JSON, b"A" audio
#   to Client B  : b"J" finished JPEG frame (or b"V" raw with --raw-out), b"A" audio
import argparse, collections, json, re, socket, struct, threading, time
import cv2
import numpy as np
import torch
from PIL import Image

W, H = 640, 360
LAT_C, LAT_H, LAT_W = 4, H // 8, W // 8
LAT_BYTES = LAT_C * LAT_H * LAT_W                # 14,400
MASK_BYTES = H * W // 8                          # 28,800 (1 bit per pixel)
LATENT_MAG, LATENT_SHIFT = 3.0, 0.5
MSG = struct.Struct(">cI")
GEN_SEED = 42
NEG_PROMPT = ("person, people, human, man, woman, face, hands, text, watermark, "
              "blurry, low quality, distorted")

p = argparse.ArgumentParser(description="Edge Server 2: VAE-decode the person, paint the background, send to Client B")
p.add_argument("--edge1-port", type=int, default=7100, help="port Edge Server 1 connects to")
p.add_argument("--client-port", type=int, default=7200, help="port Client B connects to")
p.add_argument("--vae", choices=["taesd", "sd"], default="taesd")
p.add_argument("--raw-out", action="store_true", help="send raw frames to Client B (avoid on AWS: data-out costs)")
p.add_argument("--quality", type=int, default=85, help="JPEG quality to Client B")
p.add_argument("--feather", type=float, default=6.0, help="softness of the person's edge (pixels)")
p.add_argument("--edge-erode", type=int, default=15,
               help="pull the edge in by N pixels, hiding the thin ring of the real room around the person")
p.add_argument("--harmonize", type=float, default=0.15,
               help="0..1: shift the person's colour and brightness towards the new background (0 = off)")
p.add_argument("--light-wrap", type=float, default=0.0,
               help="0..1: let the background's light spill over the person's edge (0 = off)")
p.add_argument("--no-blend", action="store_true", help="old simple paste, for comparison")
p.add_argument("--no-gligen", action="store_true", help="plain colour background only (for quick tests)")
args = p.parse_args()

# ---------------------------------------------------------------- models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu = device.type == "cuda"
dtype = torch.float16 if gpu else torch.float32
print("Edge Server 2 on", torch.cuda.get_device_name(0) if gpu else "CPU (slow - fine for testing)")

from diffusers import AutoencoderKL, AutoencoderTiny
if args.vae == "taesd":
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype).to(device).eval()
else:
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()

pipe = None
if not args.no_gligen:
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionGLIGENPipeline

    if device.type == "cuda":
        print("Loading GLIGEN ...")
        GEN_STEPS, GEN_SCALE = 30, 1.0          # full size, full quality: a few seconds on a GPU
    else:
        print("Loading GLIGEN on CPU (a background takes minutes) ...")
        GEN_STEPS, GEN_SCALE = 15, 0.6          # smaller + fewer steps so the CPU finishes in minutes

    pipe = StableDiffusionGLIGENPipeline.from_pretrained(
        "masterful/gligen-1-4-generation-text-box",
        variant="fp16", torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    gen_lock = threading.Lock()                 # one painting at a time on the GPU
    print("GLIGEN ready")
else:
    gen_lock = threading.Lock()

PEOPLE = r"(?:a |an |the |two |some )?(?:person|people|man|men|woman|women|girl|boy|child|guy|lady)"
def remove_people(text):
    """'A person standing in a room with a painting' -> 'a room with a painting'."""
    text = re.sub("^" + PEOPLE + r"(?: (?:is |are )?(?:standing|sitting|posing|smiling|looking))?"
                  r"(?: (?:in|at|on|by|near|of))?\s*", "", text, flags=re.I).strip(" ,.")
    return text or "a room"

def scene_to_prompt(scene):
    """Text prompt from the scene; drops object names until it fits CLIP's 77-token limit."""
    names = list(dict.fromkeys(o["name"] for o in scene["objects"]))
    base = [remove_people(scene["description"]), f"{scene['walls']} walls", f"{scene['lighting']} lighting"]
    suffix = ", empty scene with no people, photograph, high detail"
    tok = pipe.tokenizer
    while True:
        prompt = ", ".join(base + (["with " + ", ".join(names)] if names else [])) + suffix
        if not names or len(tok(prompt).input_ids) <= tok.model_max_length:
            return prompt
        names.pop()

@torch.no_grad()
def generate(scene, width, height):
    """Scene JSON -> width x height RGB image (numpy). Each object is painted inside its box."""
    phrases = [o["name"] for o in scene["objects"]]
    boxes = [[v / 100 for v in o["box"]] for o in scene["objects"]]
    if not phrases:
        phrases, boxes = ["room"], [[0.0, 0.0, 1.0, 1.0]]
    gw = max(64, int(width * GEN_SCALE) // 8 * 8)       # GLIGEN needs multiples of 8
    gh = max(64, int(height * GEN_SCALE) // 8 * 8)
    g = torch.Generator(device="cpu").manual_seed(GEN_SEED)
    img = pipe(prompt=scene_to_prompt(scene), negative_prompt=NEG_PROMPT,
               gligen_phrases=phrases, gligen_boxes=boxes, gligen_scheduled_sampling_beta=1.0,
               width=gw, height=gh, num_inference_steps=GEN_STEPS,
               guidance_scale=7.5, generator=g).images[0]
    if img.size != (width, height):
        img = img.resize((width, height), Image.BICUBIC)
    return np.asarray(img.convert("RGB"), np.uint8)

print("Models ready (VAE:", args.vae + ")")

@torch.no_grad()
def vae_decode(lat_bytes):
    """14,400 bytes -> latent 4 x 45 x 80 -> person image (BGR, 640 x 360)."""
    q = np.frombuffer(lat_bytes, np.uint8).reshape(1, LAT_C, LAT_H, LAT_W).copy()
    lat = (torch.from_numpy(q).to(device).float() / 255 - LATENT_SHIFT) * (2 * LATENT_MAG)
    lat = lat.to(dtype)
    if args.vae == "taesd":
        img = vae.decode(lat).sample
    else:
        img = vae.decode(lat / vae.config.scaling_factor).sample
    img = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------- background (painted once per room)
bg = np.full((H, W, 3), 128, np.uint8)
bg_lock = threading.Lock()
bg_ready = False
pending_scene, gen_thread = None, None

def gen_loop():
    global bg, bg_ready, pending_scene
    while True:
        with bg_lock:
            scene, pending_scene = pending_scene, None
        if scene is None:
            return
        t0 = time.time()
        print("[edge2] painting the background with GLIGEN ...")
        try:
            with gen_lock:
                rgb = generate(scene, W, H)
            with bg_lock:
                bg, bg_ready = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), True
            print(f"[edge2] background ready in {time.time() - t0:.1f}s")
        except Exception as e:
            print("[edge2] GLIGEN failed:", e, "- keeping the plain background")

def scene_from_json(js):
    """{"description": {...}, "brown bed": [x0,y0,x1,y1], "chair 2": [...], ...} -> the form GLIGEN uses."""
    d = js["description"]
    objects = [{"name": re.sub(r" \d+$", "", k), "box": v} for k, v in js.items() if k != "description"]
    return {"description": d.get("caption", "a room"), "walls": d.get("walls", "neutral"),
            "lighting": d.get("lighting", "bright"), "avg_rgb": d.get("avg_rgb", [128, 128, 128]),
            "objects": objects}

def on_scene(scene):
    global bg, bg_ready, pending_scene, gen_thread
    if isinstance(scene.get("description"), dict):     # JSON layout from edge1_encoder_json_only.py
        print("[edge2] room description received:")
        print(json.dumps(scene, indent=2))
        scene = scene_from_json(scene)
    print(f"[edge2] painting from: {scene['description']} ({len(scene['objects'])} objects)")
    r, g, b = scene.get("avg_rgb", [128, 128, 128])
    with bg_lock:
        bg, bg_ready = np.full((H, W, 3), (b, g, r), np.uint8), False   # plain wall colour meanwhile
        pending_scene = scene
    if pipe is not None and (gen_thread is None or not gen_thread.is_alive()):
        gen_thread = threading.Thread(target=gen_loop, daemon=True)
        gen_thread.start()

# ---------------------------------------------------------------- networking helpers
class Link:
    """Sends from a background thread, so a slow or frozen receiver can NEVER block this program.
    Video frames: only the newest one waits (older ones are dropped). Audio: at most 0.5 s waits.
    Control messages (hello, room, background): always delivered, in order."""
    VIDEO_KINDS = (b"J", b"V", b"L")
    MAX_AUDIO = 25
    def __init__(self, sock):
        self.sock, self.cv, self.closed = sock, threading.Condition(), False
        self.control, self.audio, self.video = collections.deque(), collections.deque(), None
        threading.Thread(target=self._run, daemon=True).start()
    def send(self, kind, payload):
        if self.closed:
            raise OSError("connection closed")
        with self.cv:
            if kind in self.VIDEO_KINDS:
                self.video = (kind, payload)
            elif kind == b"A":
                self.audio.append((kind, payload))
                while len(self.audio) > self.MAX_AUDIO:
                    self.audio.popleft()
            else:
                self.control.append((kind, payload))
            self.cv.notify()
    def close(self):
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        with self.cv:
            self.cv.notify()
    def _run(self):
        try:
            while not self.closed:
                with self.cv:
                    while not (self.control or self.audio or self.video or self.closed):
                        self.cv.wait()
                    if self.closed:
                        return
                    if self.control:
                        kind, payload = self.control.popleft()
                    elif self.audio:
                        kind, payload = self.audio.popleft()
                    else:
                        (kind, payload), self.video = self.video, None
                self.sock.sendall(MSG.pack(kind, len(payload)))
                self.sock.sendall(payload)
        except OSError:
            self.closed = True

def recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("connection closed")
        got += k
    return buf

def recv_msg(sock):
    kind, n = MSG.unpack(recv_exact(sock, MSG.size))
    return kind, recv_exact(sock, n)

class Latest:
    """Holds only the newest frame, so delay never builds up."""
    def __init__(self):
        self.cv, self.item = threading.Condition(), None
    def put(self, item):
        with self.cv:
            self.item = item
            self.cv.notify()
    def get(self):
        with self.cv:
            while self.item is None:
                self.cv.wait()
            item, self.item = self.item, None
            return item
STOP = object()

# ---------------------------------------------------------------- Client B (can connect any time)
client, client_lock = None, threading.Lock()

def accept_clients():
    global client
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.client_port))
    srv.listen(8)
    print(f"Edge Server 2 - waiting for Client B on port {args.client_port} ...")
    while True:
        c, a = srv.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with client_lock:
            if client is not None:
                client.close()                            # a newer Client B replaces the old one
            client = Link(c)
        print("Client B connected from", a[0])

def send_client(kind, payload):
    global client
    with client_lock:
        link = client
    if link is None:
        return False
    try:
        link.send(kind, payload)
        return True
    except OSError:
        print("Client B disconnected")
        with client_lock:
            if client is link:
                client = None
        return False

threading.Thread(target=accept_clients, daemon=True).start()

# ---------------------------------------------------------------- processing
# ---------------------------------------------------------------- blending the person into the background
_stats = {"bg_id": None, "bg_mean": None, "bg_std": None, "p_mean": None, "p_std": None, "glow": None}
_ERODE = None

def _lab_stats(img_lab, where):
    px = img_lab[where]
    return px.mean(0), px.std(0) + 1e-3

def blend(person, mask_u8, back):
    """Puts the person into the background so it looks like one picture:
    1. edge  : pull the edge in a little (hides the ring of the real room) and fade it softly
    2. colour: move the person's colour/brightness part of the way towards the background's (LAB space),
               smoothed over time so it never flickers
    3. light : blend a blurred copy of the background over the outer edge (light wrap)"""
    global _ERODE
    m = mask_u8
    if args.edge_erode > 0:
        if _ERODE is None:
            _ERODE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.edge_erode + 1,) * 2)
        m = cv2.erode(m, _ERODE)
    if not m.any():
        return back.copy()
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), args.feather)
    alpha = np.clip(alpha * 1.15, 0, 1)                      # keep the body fully solid
    a3 = alpha[..., None]

    if _stats["bg_id"] is not id(back):                      # once per background: stats + glow
        b_lab = cv2.cvtColor(back, cv2.COLOR_BGR2LAB).astype(np.float32)
        _stats["bg_mean"], _stats["bg_std"] = _lab_stats(b_lab, np.ones(m.shape, bool))
        _stats["glow"] = cv2.GaussianBlur(back, (0, 0), 12).astype(np.float32)
        _stats["bg_id"] = id(back)
    p = person
    if args.harmonize > 0 and (m[::4, ::4] > 0).any():
        p_lab = cv2.cvtColor(person, cv2.COLOR_BGR2LAB).astype(np.float32)
        pm, ps = _lab_stats(p_lab[::4, ::4], m[::4, ::4] > 0)   # every 4th pixel is plenty
        if _stats["p_mean"] is None:
            _stats["p_mean"], _stats["p_std"] = pm, ps
        else:                                                # smooth over time: no flicker
            _stats["p_mean"] = 0.9 * _stats["p_mean"] + 0.1 * pm
            _stats["p_std"] = 0.9 * _stats["p_std"] + 0.1 * ps
        tm = _stats["p_mean"] + args.harmonize * (_stats["bg_mean"] - _stats["p_mean"])
        ts = _stats["p_std"] + args.harmonize * 0.5 * (_stats["bg_std"] - _stats["p_std"])
        weight = np.array([1.0, 0.6, 0.6], np.float32)       # brightness most, colour gently
        target_mean = _stats["p_mean"] + weight * (tm - _stats["p_mean"])
        target_std = _stats["p_std"] + weight * (ts - _stats["p_std"])
        p_lab = (p_lab - _stats["p_mean"]) / _stats["p_std"] * target_std + target_mean
        p = cv2.cvtColor(np.clip(p_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    out = p.astype(np.float32) * a3 + back.astype(np.float32) * (1 - a3)
    if args.light_wrap > 0:
        edge = np.clip(alpha * (1 - alpha) * 4, 0, 1)[..., None]   # 1 at the edge, 0 inside/outside
        out = out * (1 - args.light_wrap * edge) + _stats["glow"] * (args.light_wrap * edge)
    return np.clip(out, 0, 255).astype(np.uint8)

def process_loop(frames):
    n, t_dec, sent, t0 = 0, 0.0, 0, time.time()
    while True:
        payload = frames.get()
        if payload is STOP:
            return
        if client is None:
            continue                                      # nobody watching: skip the work
        a = time.time()
        person = vae_decode(payload[:LAT_BYTES])
        mask = np.unpackbits(np.frombuffer(payload, np.uint8, count=MASK_BYTES, offset=LAT_BYTES),
                             count=H * W).reshape(H, W).astype(np.float32)
        with bg_lock:
            back = bg
        if args.no_blend:
            alpha = (cv2.GaussianBlur(mask, (0, 0), 3.0) * mask)[..., None]
            out = (person * alpha + back * (1 - alpha)).astype(np.uint8)
        else:
            out = blend(person, mask.astype(np.uint8), back)
        b = time.time()
        if args.raw_out:
            kind, data = b"V", out.tobytes()
        else:
            kind, data = b"J", cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
        send_client(kind, data)
        n += 1; t_dec += b - a; sent += len(data) + MSG.size
        if b - t0 >= 5:
            dt = b - t0
            print(f"[edge2] {n / dt:.1f} fps | VAE decode + composite {1000 * t_dec / n:.0f} ms | "
                  f"to Client B {sent * 8 / 1e6 / dt:.2f} Mbps | background {'GLIGEN' if bg_ready else 'plain'}")
            n, t_dec, sent, t0 = 0, 0.0, 0, b

# ---------------------------------------------------------------- accept Edge Server 1
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", args.edge1_port))
server.listen(1)
print(f"Edge Server 2 ready - waiting for Edge Server 1 on port {args.edge1_port} ...")

while True:
    conn, addr = server.accept()
    print("Edge Server 1 connected from", addr[0])
    frames = Latest()
    worker = threading.Thread(target=process_loop, args=(frames,), daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = recv_msg(conn)
            if kind == b"A":
                send_client(b"A", payload)                # audio: straight through
            elif kind == b"L" and len(payload) == LAT_BYTES + MASK_BYTES:
                frames.put(bytes(payload))
            elif kind == b"S":
                on_scene(json.loads(payload.decode("utf-8")))
            elif kind == b"H":
                hello = json.loads(payload.decode("utf-8"))
                if (hello.get("w"), hello.get("h")) != (W, H):
                    print(f"ERROR: Edge Server 1 uses {hello.get('w')}x{hello.get('h')}, this server {W}x{H}")
                if hello.get("vae") != args.vae:
                    print(f"NOTE: mixed VAEs - Edge 1 encodes with '{hello.get('vae')}', "
                          f"this server decodes with '{args.vae}' (works, slightly lower quality)")
    except (ConnectionError, OSError) as e:
        print("Edge Server 1 disconnected:", e)
    finally:
        frames.put(STOP)
        worker.join(timeout=5)
        conn.close()
