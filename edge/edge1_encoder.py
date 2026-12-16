# EDGE SERVER 1 (encoder) - VOICE COMMAND VERSION ("Hey Computer, show this phone").
# Same as edge1_encoder_json_only.py (person -> VAE latent + mask every frame, room DESCRIPTION once),
# plus voice commands taken from the sender's microphone sound:
#   "Hey Computer, show (this|the|my) phone"   -> the REAL phone is cut out of the camera image and sent
#                                                 together with the person (foreground), every frame
#   "Hey Computer, stop showing the phone"       -> the phone goes back to being background
#   "Hey Computer, stop" / "stop showing"       -> everything shown goes back to the background
#   "Hey Computer, new background"              -> describe the room again, the decoder repaints it
# A shown object is also taken OUT of the room description, so the decoder repaints the background
# without it (no second, painted copy). "stop showing" puts it back into the painted room.
# The person is ALWAYS in the foreground. Several objects can be shown at once.
# How: Whisper (speech-to-text) listens to the last few seconds of sound; when it hears the wake word,
# Florence-2 finds the named object in the camera image and outlines it; that outline is added to the
# person mask, so the decoder needs NO change (it shows whatever the mask covers).
# For testing without speaking, type into this window and press Enter:  show laptop / stop / new background
# Use together with edge2_decoder_json_only.py (unchanged).
#
# Run:  python edge1_encoder_voice2.py --dilate 25
# Wake word: "computer" (Whisper hears it reliably; "zoom" was often heard as "zun"/"soon"). Change: --wake-word zoom
# Debug: add --debug-asr to print every Whisper result, the words and the sound level every second
# Options: --wake-word zoom  --asr-model openai/whisper-base.en  --object-refresh 0.3  --object-grow 6  --no-tracking
#          --dilate 15  --max-objects 10  --debug-objects  --scene-every 0  --vae taesd|sd  --port 7000
# Needs:   PyTorch (+ torchvision) and: pip install "transformers>=4.56" diffusers accelerate pillow opencv-python-headless
#
# Messages: [1 byte type][4 bytes length][payload]
#   from Client A: b"J" JPEG frame, b"V" raw frame, b"A" audio (16 kHz mono int16, 20 ms)
#   to Edge 2    : b"H" hello, b"L" latent + mask, b"S" room JSON, b"A" audio
import argparse, collections, json, os, re, socket, struct, sys, threading, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import nms
from transformers import AutoProcessor, SegformerForSemanticSegmentation, Florence2ForConditionalGeneration

W, H = 640, 360                 # must be the same in all four programs (multiples of 8)
LAT_C, LAT_H, LAT_W = 4, H // 8, W // 8          # VAE latent: 4 x 45 x 80
LATENT_MAG, LATENT_SHIFT = 3.0, 0.5              # latent -> 0..255 byte (TAESD convention)
MSG = struct.Struct(">cI")

p = argparse.ArgumentParser(description="Edge Server 1: segment + VAE-encode the person")
p.add_argument("--port", type=int, default=7000, help="port Client A connects to")
p.add_argument("--edge2", default="127.0.0.1", help="IP of Edge Server 2")
p.add_argument("--edge2-port", type=int, default=7100)
p.add_argument("--vae", choices=["taesd", "sd"], default="taesd",
               help="taesd = tiny fast VAE (default), sd = full Stable Diffusion VAE (sharper, slower)")
p.add_argument("--scene-every", type=float, default=0, help="re-describe the room every N s (0 = once per call)")
p.add_argument("--dilate", type=int, default=15, help="grow the person mask by N pixels")
p.add_argument("--debug-objects", action="store_true", help="print every detection and why it was kept or dropped")
p.add_argument("--max-objects", type=int, default=10, help="keep the N objects closest to the person")
p.add_argument("--scene-file", default="scene.json", help="where the room JSON is saved")
p.add_argument("--wake-word", default="computer", help='word that starts a voice command ("Hey Computer, ...")')
p.add_argument("--asr-model", default="openai/whisper-base.en", help="speech-to-text model (Whisper)")
p.add_argument("--asr-every", type=float, default=1.0, help="listen for commands every N seconds")
p.add_argument("--asr-window", type=float, default=3.0, help="seconds of sound checked each time")
p.add_argument("--voice-level", type=float, default=0.01, help="ignore sound quieter than this (0..1)")
p.add_argument("--object-refresh", type=float, default=0.3, help="re-outline shown objects every N seconds")
p.add_argument("--no-tracking", action="store_true", help="do not move outlines between re-outlines (for comparison)")
p.add_argument("--object-grow", type=int, default=6, help="grow a shown object's outline by N pixels")
p.add_argument("--debug-asr", action="store_true",
               help="print EVERY Whisper result and the sound level each second (even quiet sound)")
p.add_argument("--no-voice", action="store_true", help="turn voice commands off (typed commands still work)")
p.add_argument("--show-heard", action=argparse.BooleanOptionalAction, default=True,
               help="print everything speech-to-text hears (--no-show-heard to hide)")
p.add_argument("--scene-delay", type=float, default=3.0, help="wait N s after the sender starts before describing the room")
p.add_argument("--min-brightness", type=float, default=40, help="do not describe a room darker than this (0-255)")
args = p.parse_args()

DILATE_PX = args.dilate
MAX_OBJECTS = args.max_objects
MAX_PERSON_OVERLAP = 0.85
FLORENCE = "florence-community/Florence-2-base"
# Florence-2 also detects people and body parts; these are dropped (the person is sent separately)
PERSON_WORDS = {"person", "man", "woman", "boy", "girl", "child", "human", "face", "head", "hair",
                "hand", "arm", "clothing", "shirt", "glasses", "eyeglasses", "beard", "mouth", "nose"}
PALETTE = {
    "white": (240, 240, 238), "black": (25, 25, 28), "gray": (128, 128, 128), "brown": (110, 72, 45),
    "beige": (215, 198, 170), "cream": (245, 236, 210), "tan": (196, 164, 120), "blue": (45, 75, 170),
    "light blue": (140, 180, 225), "navy": (25, 35, 80), "dark gray": (65, 65, 68),
    "light gray": (195, 195, 195), "green": (65, 135, 70), "red": (180, 40, 40),
    "orange": (225, 125, 45), "yellow": (225, 205, 70), "pink": (225, 150, 175), "purple": (115, 65, 145),
}
NO_COLOR_WORDS = {"window", "blinds", "mirror", "monitor", "television", "water", "river", "lake", "sea"}


# ---------------------------------------------------------------- models
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu = device.type == "cuda"
dtype = torch.float16 if gpu else torch.float32
SEG_SIZE = 512 if gpu else 256                   # smaller on CPU so it keeps up
print("Edge Server 1 on", torch.cuda.get_device_name(0) if gpu else "CPU (slow - fine for testing)")

seg = SegformerForSemanticSegmentation.from_pretrained("s3nh/SegFormer-b0-person-segmentation").to(device).eval()
flo_dtype = dtype
flo = Florence2ForConditionalGeneration.from_pretrained(FLORENCE, torch_dtype=dtype).to(device).eval()
flo_proc = AutoProcessor.from_pretrained(FLORENCE)

asr = None
if not args.no_voice:
    from transformers import pipeline
    print("Loading speech-to-text:", args.asr_model)
    asr = pipeline("automatic-speech-recognition", model=args.asr_model, torch_dtype=dtype,
                   device=0 if gpu else -1)

from diffusers import AutoencoderKL, AutoencoderTiny
if args.vae == "taesd":
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype).to(device).eval()
else:
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
print(f"Models ready (VAE: {args.vae})")

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE_PX + 1,) * 2)
SMALL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_PAL_NAMES = list(PALETTE)
_PAL_LAB = cv2.cvtColor(np.uint8([[PALETTE[n] for n in _PAL_NAMES]]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)



# ---------------------------------------------------------------- per-frame work
@torch.no_grad()
def person_mask(rgb):
    """HxW uint8 mask: 1 = person, 0 = background."""
    x = cv2.resize(rgb, (SEG_SIZE, SEG_SIZE)).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)
    logits = F.interpolate(seg(pixel_values=t).logits.float(), size=(H, W), mode="bilinear", align_corners=False)
    m = (logits.argmax(1)[0] == 1).cpu().numpy().astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, SMALL)       # remove specks
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, SMALL)      # fill small holes
    if DILATE_PX > 0:
        m = cv2.dilate(m, KERNEL)                        # keep hair/shoulders
    return m

@torch.no_grad()
def vae_encode(bgr):
    """Person image -> VAE latent (4 x 45 x 80), stored as 14,400 bytes."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).to(dtype) / 127.5 - 1.0
    if args.vae == "taesd":
        lat = vae.encode(x).latents
    else:
        lat = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
    q = (lat.float() / (2 * LATENT_MAG) + LATENT_SHIFT).clamp(0, 1).mul(255).round().to(torch.uint8)
    return q.cpu().numpy().tobytes()

# ---------------------------------------------------------------- room description (Florence-2)
def paint_out_person(rgb, mask):
    """Fill the person area with surrounding colours so the captioner describes only the room."""
    big = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    return cv2.inpaint(rgb, big * 255, 7, cv2.INPAINT_TELEA)

def color_name(pixels_rgb):
    """Median colour of some pixels -> nearest palette name."""
    if len(pixels_rgb) == 0:
        return ""
    med = np.median(pixels_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
    lab = cv2.cvtColor(med[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    d = (_PAL_LAB - lab) ** 2
    d[:, 0] *= 0.5
    return _PAL_NAMES[int(np.argmin(d.sum(1)))]

flo_lock = threading.Lock()                      # Florence-2 is shared by two threads

@torch.no_grad()
def florence(task, img_rgb, text_input=""):
    """Runs one Florence-2 task on an image. "<CAPTION>" -> text, "<OD>" -> {"bboxes", "labels"},
    "<REFERRING_EXPRESSION_SEGMENTATION>" + "laptop" -> {"polygons", "labels"}."""
    img = Image.fromarray(np.ascontiguousarray(img_rgb))
    with flo_lock:
        inputs = flo_proc(text=task + text_input, images=img, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].to(flo_dtype)
        ids = flo.generate(**inputs, max_new_tokens=512 if text_input else 256, num_beams=3, do_sample=False)
    text = flo_proc.batch_decode(ids, skip_special_tokens=False)[0]
    return flo_proc.post_process_generation(text, task=task, image_size=img.size)[task]

def distance_to_person(box, mask):
    """How far an object is from the person, in pixels: the gap between the object's box and the
    person's box (0 if they touch or overlap), plus a small part of the centre-to-centre distance
    so that, among touching objects, the more central ones come first."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    px0, py0, px1, py1 = xs.min(), ys.min(), xs.max(), ys.max()
    x0, y0, x1, y1 = box
    gap_x = max(0, px0 - x1, x0 - px1)
    gap_y = max(0, py0 - y1, y0 - py1)
    centre = np.hypot((x0 + x1) / 2 - (px0 + px1) / 2, (y0 + y1) / 2 - (py0 + py1) / 2)
    return float(np.hypot(gap_x, gap_y) + 0.1 * centre)

@torch.no_grad()
def describe_scene(rgb, mask):
    """Room -> small JSON: caption, wall colour, lighting, objects with boxes (in % of the frame)."""
    bg_fill = paint_out_person(rgb, mask)
    description = florence("<CAPTION>", bg_fill).strip()     # caption of the room only
    free = mask == 0
    top = free.copy(); top[H // 2:] = False
    walls = color_name(bg_fill[top]) or "neutral"
    luma = cv2.cvtColor(bg_fill, cv2.COLOR_RGB2GRAY)[free]
    lighting = "bright" if (luma.mean() if len(luma) else 128) >= 90 else "dim"

    # Find objects three ways and pool them (one way alone often finds only 0-2 things in a room):
    #   <OD> on the room with the person painted out, <OD> on the camera image,
    #   and <DENSE_REGION_CAPTION> (short descriptions of many regions) on the painted-out room.
    found = []
    for task, img in (("<OD>", bg_fill), ("<OD>", rgb), ("<DENSE_REGION_CAPTION>", bg_fill)):
        try:
            det = florence(task, img)
            found += [(box, lab, task) for box, lab in zip(det["bboxes"], det["labels"])]
        except Exception as e:
            print(f"[edge1] {task} failed: {e}")
    pm = torch.from_numpy(mask).float()
    keep_boxes, keep_labels = [], []
    if args.debug_objects:
        print(f"[edge1] {len(found)} raw detections:")
    for box, label, task in found:
        label = label.strip().lower().rstrip(".")
        reason = ""
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        x0, x1 = max(0, min(x0, W)), max(0, min(x1, W))
        y0, y1 = max(0, min(y0, H)), max(0, min(y1, H))
        if not label:
            reason = "no name"
        elif any(w in PERSON_WORDS for w in label.split()):
            reason = "is the person"
        elif x1 - x0 < 8 or y1 - y0 < 8:
            reason = "too small"
        elif pm[y0:y1, x0:x1].mean().item() >= MAX_PERSON_OVERLAP:
            reason = "mostly covered by the person"
        elif (x1 - x0) * (y1 - y0) > 0.9 * W * H:
            reason = "whole frame"
        if args.debug_objects:
            print(f"         {task:24s} {label:30s} {[x0, y0, x1, y1]}  {'DROPPED: ' + reason if reason else 'kept'}")
        if not reason:
            keep_boxes.append([x0, y0, x1, y1]); keep_labels.append(label)
    objects = []
    if keep_boxes:
        bx = torch.tensor(keep_boxes, dtype=torch.float32)
        idx = nms(bx, torch.ones(len(bx)), 0.5).tolist()       # drop duplicate boxes
        idx = sorted(idx, key=lambda i: distance_to_person(keep_boxes[i], mask))[:MAX_OBJECTS]
        for i in idx:
            x0, y0, x1, y1 = keep_boxes[i]
            label = keep_labels[i]
            attr = "" if label in NO_COLOR_WORDS else color_name(rgb[y0:y1, x0:x1][free[y0:y1, x0:x1]])
            objects.append({
                "name": f"{attr} {label}" if attr and attr not in label else label,
                "box": [round(100 * x0 / W), round(100 * y0 / H), round(100 * x1 / W), round(100 * y1 / H)],
            })
    bg = bg_fill.reshape(-1, 3)
    return {"description": description, "walls": walls, "lighting": lighting,
            "objects": objects, "avg_rgb": [int(v) for v in bg.mean(0)]}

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
    """Holds only the newest frame: if processing is slower than the camera, old frames are dropped."""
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

def connect_edge2():
    while True:
        try:
            s = socket.create_connection((args.edge2, args.edge2_port), timeout=5)
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"Connected to Edge Server 2 at {args.edge2}:{args.edge2_port}")
            return Link(s)
        except OSError as e:
            print(f"Waiting for Edge Server 2 at {args.edge2}:{args.edge2_port} ({e}) - retrying in 3 s ...")
            time.sleep(3)

down = connect_edge2()
def send_down(kind, payload):
    try:
        down.send(kind, payload)
    except OSError as e:
        print("Lost the connection to Edge Server 2:", e, "- restart both servers.")
        os._exit(1)

send_down(b"H", json.dumps({"vae": args.vae, "w": W, "h": H}).encode())

# ---------------------------------------------------------------- processing (one call at a time)
def scene_to_json(scene):  # objects arrive closest-to-the-person first
    """Room description in the simple layout:
    {"description": {"caption": ..., "walls": ..., "lighting": ..., "avg_rgb": [r, g, b]},
     "brown sofa": [x0, y0, x1, y1],  "lamp": [x0, y0, x1, y1],  ...}
    Positions are the object's box in % of the frame (left, top, right, bottom), 0-100.
    A name that appears twice gets a number: "chair", "chair 2", ..."""
    out = {"description": {"caption": scene["description"], "walls": scene["walls"],
                           "lighting": scene["lighting"], "avg_rgb": scene["avg_rgb"]}}
    for o in scene["objects"]:
        name, k = o["name"], 2
        while name in out:
            name, k = f"{o['name']} {k}", k + 1
        out[name] = o["box"]
    return out

last_scene = {"full": None, "sent": None}   # room description as described / as last sent to Edge 2

def _matches(obj, key):
    """'clock' matches 'light gray clock'; 'phone' matches 'black cell phone'."""
    kw = key.lower().split()
    return obj in key.lower() or any(w in kw for w in obj.lower().split() if len(w) > 2)

def scene_without_shown(scene_json):
    """The room description minus every object that is shown in the foreground (real pixels),
    so GLIGEN does not paint a second copy of it in the background."""
    with shown_lock:
        names = list(shown)
    return {k: v for k, v in scene_json.items()
            if k == "description" or not any(_matches(n, k) for n in names)}

def resend_scene_if_changed():
    """After show/stop: if the objects to paint changed, send the new description -> Edge 2 repaints."""
    full = last_scene["full"]
    if full is None:
        return
    new = scene_without_shown(full)
    if new != last_scene["sent"]:
        last_scene["sent"] = new
        send_down(b"S", json.dumps(new, separators=(",", ":")).encode("utf-8"))
        removed = [k for k in full if k not in new]
        print(f"[edge1] background repainted without: {', '.join(removed) or '-'}")

def scene_worker(rgb, mask):
    """Once per call: describe the room and send ONLY that description (a few hundred bytes).
    No picture of the room - real or painted - ever leaves this server."""
    t0 = time.time()
    try:
        scene_json = scene_to_json(describe_scene(rgb, mask))
        last_scene["full"] = scene_json
        scene_json = scene_without_shown(scene_json)     # objects in the foreground are not painted
        last_scene["sent"] = scene_json
        data = json.dumps(scene_json, separators=(",", ":")).encode("utf-8")
        send_down(b"S", data)
        with open(args.scene_file, "w") as f:
            json.dump(scene_json, f, indent=2)
        print(f"[edge1] room described in {time.time() - t0:.1f}s, sent {len(data)} bytes "
              f"(saved to {args.scene_file}):")
        print(json.dumps(scene_json, indent=2))
    except Exception as e:
        print("[edge1] room description failed:", e)

# ---------------------------------------------------------------- voice commands + shown objects
shown = {}                         # object name -> its current mask (uint8 HxW), sent with the person
shown_lock = threading.Lock()
latest_rgb = {"img": None}         # newest camera frame, for finding objects
audio_buf = collections.deque(maxlen=int(16000 * 10 / 320))   # last 10 s of 20 ms chunks
audio_lock = threading.Lock()
FILLER = {"the", "this", "that", "my", "a", "an", "our", "your", "me", "us", "them", "everyone", "please",
          "now", "here", "it", "showing", "show", "again", "thanks", "thank", "you", "anymore", "any", "more"}
CUT = {"to", "on", "in", "for", "please", "now", "and", "so", "with", "from", "at"}

def object_words(words):
    """'the laptop to everyone please' -> 'laptop'."""
    out = []
    for w in words:
        if w in CUT and out:
            break
        if w not in FILLER and w not in CUT and w != args.wake_word:
            out.append(w)
        if len(out) == 3:
            break
    return " ".join(out)

WAKE_ALIKE = {"zoom", "zoomed", "zooms", "zum", "zoo", "zoon", "zune", "zoe", "zuma", "zooom", "soom", "suem",
              "zun", "zoomm", "soon", "zone", "zoomie"}   # a command still needs "show"/"stop" after it

def find_wake(words):
    """Index of the wake word. Whisper often writes "Hey Zoom" as "Hey Zum", "Hazoom", "Hey, Zoo" ..."""
    for i, w in enumerate(words):
        if w == args.wake_word:
            return i
        if args.wake_word == "zoom" and (w in WAKE_ALIKE or (w.startswith("hey") and w[3:] in WAKE_ALIKE)
                                         or (w.startswith("ha") and w[2:] in WAKE_ALIKE)):
            return i
    return None

def parse_command(text):
    """Whisper text -> ("show", "laptop") / ("stop", "laptop") / ("stop", "") / ("background", "") / None."""
    t = re.sub(r"[^a-z ]+", " ", text.lower().replace("'", ""))
    words = t.split()
    k = find_wake(words)
    if k is None:
        return None
    rest = words[k + 1:]
    if "background" in rest or "room" in rest:          # "Hey Zoom, new background" / "describe the room"
        if any(w in rest for w in ("new", "change", "refresh", "redo", "update", "again", "describe", "repaint")):
            return ("background", "")
    for i, w in enumerate(rest):
        if w in ("stop", "hide", "remove") or (w in ("dont", "do") and "show" in rest[i:i + 3]):
            return ("stop", object_words(rest[i + 1:]))
        if w in ("show", "showing"):
            obj = object_words(rest[i + 1:])
            return ("show", obj) if obj else None
    return None

@torch.no_grad()
def find_object(name, rgb):
    """Outline of the named object in the camera image (Florence-2 segmentation; box if that fails)."""
    m = np.zeros((H, W), np.uint8)
    try:
        res = florence("<REFERRING_EXPRESSION_SEGMENTATION>", rgb, name)
        for polys in res.get("polygons", []):
            for poly in polys:
                pts = np.array(poly, np.float32).reshape(-1, 2)
                if len(pts) >= 3:
                    cv2.fillPoly(m, [pts.round().astype(np.int32)], 1)
    except Exception as e:
        print(f"[edge1] outline of '{name}' failed: {e}")
    if not m.any():                                    # fall back to a box
        try:
            res = florence("<CAPTION_TO_PHRASE_GROUNDING>", rgb, name)
            if res.get("bboxes"):
                x0, y0, x1, y1 = (int(round(v)) for v in res["bboxes"][0])
                m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 1
        except Exception as e:
            print(f"[edge1] box of '{name}' failed: {e}")
    if m.any() and args.object_grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.object_grow + 1,) * 2)
        m = cv2.dilate(m, k)
    if m.sum() > 0.6 * H * W:                          # "the whole picture" is not an object
        return np.zeros((H, W), np.uint8)
    return m

rescan = threading.Event()          # set -> describe the room again and repaint the background

def run_command(cmd):
    action, obj = cmd
    if action == "background":
        print("[edge1] VOICE: new background -> describing the room again")
        rescan.set()
        return
    with shown_lock:
        if action == "show":
            if obj not in shown:
                shown[obj] = None                      # outline is found by the object thread
                print(f"[edge1] VOICE: show '{obj}' -> moving it to the FOREGROUND")
        else:
            gone = [k for k in shown if not obj or obj in k or k in obj]
            for k in gone:
                del shown[k]
            print(f"[edge1] VOICE: stop showing {obj or 'everything'} -> back to the background "
                  f"({', '.join(gone) if gone else 'nothing was shown'})")
    object_wakeup.set()
    resend_scene_if_changed()                          # shown objects are left out of the painted room

object_wakeup = threading.Event()

def object_loop():
    """Keeps the outline of every shown object up to date (it may move)."""
    missed = {}
    while True:
        object_wakeup.wait(timeout=args.object_refresh)
        object_wakeup.clear()
        with shown_lock:
            names = list(shown)
        rgb = latest_rgb["img"]
        if not names or rgb is None:
            continue
        for name in names:
            t0 = time.time()
            m = find_object(name, rgb)
            with shown_lock:
                if name not in shown:
                    continue
                if m.any():
                    first = shown[name] is None
                    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                    shown[name], missed[name] = {"mask": m, "gray": gray, "pts": None}, 0
                    if first:
                        print(f"[edge1] found '{name}' ({int(100 * m.mean())}% of the picture) "
                              f"in {1000 * (time.time() - t0):.0f} ms - now in the foreground")
                else:
                    missed[name] = missed.get(name, 0) + 1
                    if missed[name] == 1:
                        print(f"[edge1] cannot see '{name}' in the camera right now")

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

def track_object(st, gray):
    """Moves an object's outline with the object, EVERY frame (Florence-2 only re-outlines it every
    --object-refresh seconds). Follows feature points inside the outline with optical flow and shifts
    the outline by their median movement - a few ms per frame."""
    mask = st["mask"]
    if st["pts"] is None or len(st["pts"]) < 8:
        inner = mask
        if args.object_grow > 0:                      # find points on the object, not the grown border
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.object_grow + 1,) * 2)
            inner = cv2.erode(mask, k)
            if not inner.any():
                inner = mask
        st["pts"] = cv2.goodFeaturesToTrack(st["gray"], maxCorners=60, qualityLevel=0.01,
                                            minDistance=5, mask=(inner * 255).astype(np.uint8))
    if st["pts"] is not None and len(st["pts"]) > 0:
        new, status, _ = cv2.calcOpticalFlowPyrLK(st["gray"], gray, st["pts"], None, **LK)
        good = status.ravel() == 1 if status is not None else np.zeros(0, bool)
        if good.sum() >= 5:
            dx, dy = np.median((new[good] - st["pts"][good]).reshape(-1, 2), axis=0)
            if abs(dx) > 0.3 or abs(dy) > 0.3:
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
            st["pts"] = new[good].reshape(-1, 1, 2)
        else:
            st["pts"] = None                              # lost the points: find new ones next frame
    st["mask"], st["gray"] = mask, gray
    return mask

def shown_mask(gray=None):
    with shown_lock:
        states = [v for v in shown.values() if v is not None]
    if not states:
        return None
    out = None
    for st in states:
        m = track_object(st, gray) if (gray is not None and not args.no_tracking) else st["mask"]
        out = m.copy() if out is None else (out | m)
    return out

prev_heard = {"text": "", "t": 0.0}

def voice_loop():
    """Every --asr-every seconds: speech-to-text on the last --asr-window seconds, look for commands."""
    need = int(args.asr_window * 16000 / 320)
    while True:
        time.sleep(args.asr_every)
        with audio_lock:
            chunks = list(audio_buf)[-need:]
        if len(chunks) < need // 2:
            continue
        pcm = np.frombuffer(b"".join(chunks), np.int16).astype(np.float32) / 32768.0
        level = float(np.sqrt(np.mean(pcm ** 2)))
        if level < args.voice_level and not args.debug_asr:
            continue                                   # silence: Whisper would only make things up
        if args.debug_asr:
            print(f"[edge1] sound level {level:.4f} (needs >= {args.voice_level})"
                  + ("   <- quiet: normally skipped" if level < args.voice_level else ""))
        peak = float(np.abs(pcm).max())
        if peak > 0:
            pcm = pcm * min(20.0, 0.9 / peak)            # make quiet speech louder before Whisper
        try:
            text = asr({"raw": pcm, "sampling_rate": 16000})["text"].strip()
        except Exception as e:
            print("[edge1] speech-to-text failed:", e)
            continue
        cmd = parse_command(text)
        # A slow command is often split over two listening windows ("Okay, Zoom. Show this." + "Show this clock.").
        # So also try the previous text + this text, if the previous one was heard less than 5 s ago.
        now_t = time.time()
        if cmd is None and prev_heard["text"] and now_t - prev_heard["t"] < 5:
            cmd = parse_command(prev_heard["text"] + " " + text)
        prev_heard["text"], prev_heard["t"] = (text if not cmd else ""), now_t
        if args.show_heard or cmd or args.debug_asr:
            print(f'[edge1] heard: "{text}"' + ("" if cmd else "   (no command)"))
            if args.debug_asr:
                words = re.sub(r"[^a-z ]+", " ", text.lower().replace("'", "")).split()
                print(f"[edge1]   words: {words} | wake word found: {find_wake(words) is not None} | command: {cmd}")
        if cmd:
            run_command(cmd)
            with audio_lock:
                audio_buf.clear()                      # do not hear the same command twice

def typed_loop():
    """Type a command in this window for testing: 'show laptop', 'stop laptop', 'stop'."""
    print("[edge1] typing works here too: show laptop | stop laptop | stop | new background")
    for line in sys.stdin:
        if not line.strip():
            continue
        print(f"[edge1] typed: {line.strip()}")
        cmd = parse_command(f"{args.wake_word} {line}")
        if cmd:
            run_command(cmd)
        else:
            print("[edge1] commands: show <object>  |  stop <object>  |  stop  |  new background")

threading.Thread(target=object_loop, daemon=True).start()
if asr is not None:
    threading.Thread(target=voice_loop, daemon=True).start()
    print(f'Voice commands on: say "Hey {args.wake_word.title()}, show this laptop" / '
          f'"Hey {args.wake_word.title()}, stop showing the laptop"')
threading.Thread(target=typed_loop, daemon=True).start()

def process_loop(frames):
    last_scene_t, first_frame_t, last_dark_note = None, None, 0.0
    n, t_seg, t_vae, sent, t0 = 0, 0.0, 0.0, 0, time.time()
    while True:
        bgr = frames.get()
        if bgr is STOP:
            return
        a = time.time()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        m = person_mask(rgb)
        b = time.time()

        # The room is described once per call - but NOT from the first frames: webcams send black or
        # very dark frames while starting up ("a black and white photo of a person in the dark").
        # Wait --scene-delay seconds and until the background is bright enough; "new background" redoes it.
        if first_frame_t is None:
            first_frame_t = b
        bg_px = rgb[m == 0]
        bright = float(bg_px.mean()) if bg_px.size else 0.0
        due = (last_scene_t is None and b - first_frame_t >= args.scene_delay) or rescan.is_set() or \
              (args.scene_every > 0 and last_scene_t is not None and b - last_scene_t >= args.scene_every)
        if due:
            if bright < args.min_brightness and not rescan.is_set() and b - first_frame_t < 20:
                if b - last_dark_note > 3:
                    print(f"[edge1] room too dark to describe (brightness {bright:.0f}, need "
                          f"{args.min_brightness:.0f}) - waiting; turn on a light")
                    last_dark_note = b
            else:
                rescan.clear()
                last_scene_t = b
                threading.Thread(target=scene_worker, args=(rgb.copy(), m.copy()), daemon=True).start()

        latest_rgb["img"] = rgb                          # for finding shown objects
        extra = shown_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))   # outlines follow moving objects
        if extra is not None:
            m = m | extra                                 # shown objects join the person in the foreground
        person = bgr.copy()
        person[m == 0] = 0                                # background never goes further
        payload = vae_encode(person) + np.packbits(m).tobytes()
        c = time.time()
        send_down(b"L", payload)

        n += 1; t_seg += b - a; t_vae += c - b; sent += len(payload) + MSG.size
        if c - t0 >= 5:
            dt = c - t0
            with shown_lock:
                fg = ", ".join(shown) or "-"
            print(f"[edge1] {n / dt:.1f} fps | segmentation {1000 * t_seg / n:.0f} ms | "
                  f"VAE encode {1000 * t_vae / n:.0f} ms | to Edge 2 {sent * 8 / 1e6 / dt:.2f} Mbps | "
                  f"shown: {fg}")
            n, t_seg, t_vae, sent, t0 = 0, 0.0, 0.0, 0, c

# ---------------------------------------------------------------- accept Client A
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", args.port))
server.listen(8)
print(f"Edge Server 1 ready - waiting for Client A on port {args.port} ...")

current = {"conn": None}

def handle_client(conn, addr):
    print("Client A connected from", addr[0])
    frames = Latest()
    worker = threading.Thread(target=process_loop, args=(frames,), daemon=True)
    worker.start()
    try:
        while True:
            kind, payload = recv_msg(conn)
            if kind == b"A":
                send_down(b"A", payload)                  # audio: straight through, never waits
                with audio_lock:
                    audio_buf.append(bytes(payload))      # ... and kept for voice commands
            elif kind == b"J":
                img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    if img.shape[:2] != (H, W):
                        img = cv2.resize(img, (W, H))
                    frames.put(img)
            elif kind == b"V" and len(payload) == W * H * 3:
                frames.put(np.frombuffer(payload, np.uint8).reshape(H, W, 3))
    except (ConnectionError, OSError) as e:
        print("Client A disconnected:", e)
    finally:
        frames.put(STOP)
        worker.join(timeout=5)
        conn.close()

while True:
    conn, addr = server.accept()
    conn.settimeout(15)                                   # a silent/dead Client A is dropped after 15 s
    old = current["conn"]
    if old is not None:                                   # a new Client A replaces a stuck old one
        try:
            old.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    current["conn"] = conn
    threading.Thread(target=handle_client, args=(conn, addr), daemon=True).start()
