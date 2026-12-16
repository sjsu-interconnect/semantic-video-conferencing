# SHARED PARTS of OUR codec for the final evaluation (eval_v1.py ... eval_v7.py).
# Same pipeline as the live system (edge1_encoder_json_only.py / edge2_decoder_json_only.py), offline:
#   SENDER   person mask (SegFormer, from eval_common) -> person on black -> TAESD latent (4 x 45 x 80, 8 bit)
#            room: Florence-2 describes the first frame ONCE -> small JSON (objects + boxes + colours)
#   RECEIVER TAESD decodes the person; GLIGEN paints the room ONCE from the JSON; person pasted on the room
# Every version (v1 ... v7) uses this; they differ only in HOW the person data is packed.
import json, re, zlib

import cv2
import numpy as np
import torch
from PIL import Image

from eval_common import H, W

LAT_C, LAT_H, LAT_W = 4, H // 8, W // 8
LAT_BYTES = LAT_C * LAT_H * LAT_W            # 14,400 bytes: one person latent, 8 bit
MASK_BYTES = H * W // 8                      # 28,800 bytes: one person mask, 1 bit per pixel
MSG_HEADER = 5                               # 1 byte type + 4 bytes length, per message
LATENT_MAG, LATENT_SHIFT = 3.0, 0.5          # float latent -> 0..255 (same as the edge servers)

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
NEG_PROMPT = "person, people, human, man, woman, face, hands, text, watermark, blurry, low quality, distorted"
PEOPLE = r"(?:a |an |the |two |some )?(?:person|people|man|men|woman|women|girl|boy|child|guy|lady)"


def add_semantic_args(p):
    p.add_argument("--max-objects", type=int, default=10, help="room objects in the JSON")
    p.add_argument("--gen-steps", type=int, default=30, help="GLIGEN steps for the room painting")
    p.add_argument("--vae", choices=["taesd", "sd"], default="taesd",
                   help="person autoencoder: taesd = tiny (default, fast) | sd = full Stable Diffusion VAE (sharper, slower)")


class Semantic:
    """Loads TAESD, Florence-2 and GLIGEN once (on the same GPU as the metric models)."""

    def __init__(self, args, device):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        from diffusers import AutoencoderKL, AutoencoderTiny, DPMSolverMultistepScheduler, StableDiffusionGLIGENPipeline
        self.args, self.device = args, device
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.vae_kind = getattr(args, "vae", "taesd")
        if self.vae_kind == "sd":
            # full Stable Diffusion VAE (84M parameters). float32: the SD VAE can give NaNs in float16.
            self.vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32).to(device).eval()
            self.vae_dtype = torch.float32
        else:
            self.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=self.dtype).to(device).eval()
            self.vae_dtype = self.dtype
        name = "florence-community/Florence-2-base"
        self.flo = Florence2ForConditionalGeneration.from_pretrained(name, torch_dtype=self.dtype).to(device).eval()
        self.flo_proc = AutoProcessor.from_pretrained(name)
        pipe = StableDiffusionGLIGENPipeline.from_pretrained(
            "masterful/gligen-1-4-generation-text-box", variant="fp16", torch_dtype=self.dtype,
            safety_checker=None, requires_safety_checker=False)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        self.pipe = pipe.to(device)
        self.pipe.enable_attention_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        names = list(PALETTE)
        self._pal_names = names
        self._pal_lab = cv2.cvtColor(np.uint8([[PALETTE[n] for n in names]]), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        self.black_latent = np.frombuffer(self.vae_encode(np.zeros((H, W, 3), np.uint8)), np.uint8)
        print(f"Codec models ready ({'full SD VAE' if self.vae_kind == 'sd' else 'TAESD'}, Florence-2, GLIGEN)")

    # ---------------------------------------------------------------- person: TAESD
    @torch.no_grad()
    def vae_encode(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).to(self.vae_dtype) / 127.5 - 1.0
        if self.vae_kind == "sd":     # SD latents x 0.18215 = the same scale TAESD uses, so the 8-bit mapping is shared
            lat = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
        else:
            lat = self.vae.encode(x).latents
        q = (lat.float() / (2 * LATENT_MAG) + LATENT_SHIFT).clamp(0, 1).mul(255).round().to(torch.uint8)
        return q.cpu().numpy().tobytes()

    @torch.no_grad()
    def vae_decode(self, lat_bytes):
        q = np.frombuffer(lat_bytes, np.uint8).reshape(1, LAT_C, LAT_H, LAT_W).copy()
        lat = ((torch.from_numpy(q).to(self.device).float() / 255 - LATENT_SHIFT) * (2 * LATENT_MAG)).to(self.vae_dtype)
        if self.vae_kind == "sd":
            lat = lat / self.vae.config.scaling_factor
        img = self.vae.decode(lat).sample
        img = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    @staticmethod
    def person_only(bgr, mask):
        p = bgr.copy(); p[mask == 0] = 0
        return p

    @staticmethod
    def composite(person, mask, back):
        m = mask.astype(np.float32)
        alpha = (cv2.GaussianBlur(m, (0, 0), 3.0) * m)[..., None]
        return (person * alpha + back * (1 - alpha)).astype(np.uint8)

    # ---------------------------------------------------------------- room: Florence-2 -> JSON (sender, once)
    @staticmethod
    def paint_out_person(rgb, mask):
        big = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        return cv2.inpaint(rgb, big * 255, 7, cv2.INPAINT_TELEA)

    def _color_name(self, pixels_rgb):
        if len(pixels_rgb) == 0:
            return ""
        med = np.median(pixels_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
        lab = cv2.cvtColor(med[None, None], cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        d = (self._pal_lab - lab) ** 2
        d[:, 0] *= 0.5
        return self._pal_names[int(np.argmin(d.sum(1)))]

    @torch.no_grad()
    def florence(self, task, img_rgb):
        img = Image.fromarray(np.ascontiguousarray(img_rgb))
        inputs = self.flo_proc(text=task, images=img, return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        ids = self.flo.generate(**inputs, max_new_tokens=256, num_beams=3, do_sample=False)
        text = self.flo_proc.batch_decode(ids, skip_special_tokens=False)[0]
        return self.flo_proc.post_process_generation(text, task=task, image_size=img.size)[task]

    @staticmethod
    def _distance_to_person(box, mask):
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return 0.0
        px0, py0, px1, py1 = xs.min(), ys.min(), xs.max(), ys.max()
        x0, y0, x1, y1 = box
        gx, gy = max(0, px0 - x1, x0 - px1), max(0, py0 - y1, y0 - py1)
        centre = np.hypot((x0 + x1) / 2 - (px0 + px1) / 2, (y0 + y1) / 2 - (py0 + py1) / 2)
        return float(np.hypot(gx, gy) + 0.1 * centre)

    @torch.no_grad()
    def room_json(self, first_bgr, mask):
        """Florence-2 on the first frame -> the room JSON bytes that are sent once."""
        from torchvision.ops import nms
        rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
        bg_fill = self.paint_out_person(rgb, mask)
        description = self.florence("<CAPTION>", bg_fill).strip()
        free = mask == 0
        top = free.copy(); top[H // 2:] = False
        walls = self._color_name(bg_fill[top]) or "neutral"
        luma = cv2.cvtColor(bg_fill, cv2.COLOR_RGB2GRAY)[free]
        lighting = "bright" if (luma.mean() if len(luma) else 128) >= 90 else "dim"
        found = []
        for task, img in (("<OD>", bg_fill), ("<OD>", rgb), ("<DENSE_REGION_CAPTION>", bg_fill)):
            try:
                det = self.florence(task, img)
                found += list(zip(det["bboxes"], det["labels"]))
            except Exception as e:
                print(f"  {task} failed: {e}")
        pm = mask.astype(np.float32)
        boxes, labels = [], []
        for box, label in found:
            label = label.strip().lower().rstrip(".")
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            x0, x1 = max(0, min(x0, W)), max(0, min(x1, W))
            y0, y1 = max(0, min(y0, H)), max(0, min(y1, H))
            if (not label or any(w in PERSON_WORDS for w in label.split()) or x1 - x0 < 8 or y1 - y0 < 8
                    or pm[y0:y1, x0:x1].mean() >= 0.85 or (x1 - x0) * (y1 - y0) > 0.9 * W * H):
                continue
            boxes.append([x0, y0, x1, y1]); labels.append(label)
        js = {"description": {"caption": description, "walls": walls, "lighting": lighting,
                              "avg_rgb": [int(v) for v in bg_fill.reshape(-1, 3).mean(0)]}}
        if boxes:
            idx = nms(torch.tensor(boxes, dtype=torch.float32), torch.ones(len(boxes)), 0.5).tolist()
            idx = sorted(idx, key=lambda i: self._distance_to_person(boxes[i], mask))[:self.args.max_objects]
            for i in idx:
                x0, y0, x1, y1 = boxes[i]
                attr = "" if labels[i] in NO_COLOR_WORDS else self._color_name(rgb[y0:y1, x0:x1][free[y0:y1, x0:x1]])
                name = f"{attr} {labels[i]}" if attr and attr not in labels[i] else labels[i]
                key, k = name, 2
                while key in js:
                    key, k = f"{name} {k}", k + 1
                js[key] = [round(100 * x0 / W), round(100 * y0 / H), round(100 * x1 / W), round(100 * y1 / H)]
        return json.dumps(js, separators=(",", ":")).encode()

    # ---------------------------------------------------------------- room: JSON -> GLIGEN painting (receiver, once)
    @staticmethod
    def _remove_people(text):
        text = re.sub("^" + PEOPLE + r"(?: (?:is |are )?(?:standing|sitting|posing|smiling|looking))?"
                      r"(?: (?:in|at|on|by|near|of))?\s*", "", text, flags=re.I).strip(" ,.")
        return text or "a room"

    @torch.no_grad()
    def paint_room(self, json_bytes):
        js = json.loads(json_bytes)
        d = js["description"]
        objects = [(re.sub(r" \d+$", "", k), v) for k, v in js.items() if k != "description"]
        names = list(dict.fromkeys(n for n, _ in objects))
        base = [self._remove_people(d.get("caption", "a room")), f"{d.get('walls', 'neutral')} walls",
                f"{d.get('lighting', 'bright')} lighting"]
        tok = self.pipe.tokenizer
        while True:
            prompt = ", ".join(base + (["with " + ", ".join(names)] if names else [])) + \
                     ", empty scene with no people, photograph, high detail"
            if not names or len(tok(prompt).input_ids) <= tok.model_max_length:
                break
            names.pop()
        phrases = [n for n, _ in objects] or ["room"]
        boxes = [[v / 100 for v in b] for _, b in objects] or [[0.0, 0.0, 1.0, 1.0]]
        g = torch.Generator(device="cpu").manual_seed(42)
        img = self.pipe(prompt=prompt, negative_prompt=NEG_PROMPT, gligen_phrases=phrases, gligen_boxes=boxes,
                        gligen_scheduled_sampling_beta=1.0, width=W, height=H,
                        num_inference_steps=self.args.gen_steps, guidance_scale=7.5, generator=g).images[0]
        return cv2.cvtColor(np.asarray(img.convert("RGB"), np.uint8), cv2.COLOR_RGB2BGR)

    # ---------------------------------------------------------------- the room part of every version
    def room(self, frames, masks):
        """Sender: JSON once.  Receiver: painted room once.  Returns (json bytes counted, painted room)."""
        js = self.room_json(frames[0], masks[0])
        sent = len(zlib.compress(js, 9)) + MSG_HEADER
        return sent, self.paint_room(js)
