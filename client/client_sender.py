# CLIENT A (sender): webcam + microphone -> Edge Server 1. No AI runs here.
#
# Run:  python client_sender.py EDGE1_IP          e.g.  python client_sender.py 54.12.34.56
#       python client_sender.py 127.0.0.1         (edge servers on this same computer)
# Options: --fps 15  --raw  --camera 1  --no-audio  --mic 2
# Needs:   pip install opencv-python numpy sounddevice
#
# Every message on the connection: [1 byte type][4 bytes length][payload]
#   b"J" = one camera frame as JPEG     b"V" = one raw frame (W*H*3 bytes, BGR)
#   b"A" = 20 ms of microphone sound (320 samples, 16-bit, mono, 16 kHz)
import argparse, collections, socket, struct, sys, threading, time
import cv2

W, H = 640, 360                 # must be the same in all four programs
AUDIO_RATE, AUDIO_BLOCK = 16000, 320
MSG = struct.Struct(">cI")      # message type (1 byte) + payload length (4 bytes)

p = argparse.ArgumentParser(description="Client A: send webcam + microphone to Edge Server 1")
p.add_argument("edge1", help="IP address of Edge Server 1")
p.add_argument("--port", type=int, default=7000)
p.add_argument("--fps", type=float, default=15, help="frames per second to send (default 15)")
p.add_argument("--raw", action="store_true", help="send raw frames instead of JPEG (needs ~80 Mbps)")
p.add_argument("--quality", type=int, default=90, help="JPEG quality (default 90)")
p.add_argument("--camera", type=int, default=0)
p.add_argument("--no-audio", action="store_true")
p.add_argument("--mic", type=int, default=None, help="microphone number (list them: python -m sounddevice)")
args = p.parse_args()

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

def connect(host, port, what):
    """Keeps trying until the server is up, so the start order is less critical."""
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"Connected to {what} at {host}:{port}")
            return s
        except OSError as e:
            print(f"Waiting for {what} at {host}:{port} ({e}) - retrying in 3 s ...")
            time.sleep(3)

cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    sys.exit("Could not open the camera. Try --camera 1")

link = Link(connect(args.edge1, args.port, "Edge Server 1"))
stop = threading.Event()

def mic_loop():
    try:
        import sounddevice as sd
        with sd.InputStream(samplerate=AUDIO_RATE, channels=1, dtype="int16",
                            blocksize=AUDIO_BLOCK, device=args.mic) as mic:
            print("Microphone on")
            while not stop.is_set():
                samples, _ = mic.read(AUDIO_BLOCK)
                link.send(b"A", samples.tobytes())
    except Exception as e:                       # audio problems never stop the video
        if not stop.is_set():
            print("Audio stopped:", e)

if not args.no_audio:
    threading.Thread(target=mic_loop, daemon=True).start()

interval = 1.0 / args.fps
next_send = time.time()
sent_bytes, frames, t0 = 0, 0, time.time()
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (W, H))
        now = time.time()
        if now >= next_send:                         # keep to the chosen frame rate
            next_send = max(next_send + interval, now)
            if args.raw:
                kind, payload = b"V", frame.tobytes()
            else:
                kind = b"J"
                payload = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
            link.send(kind, payload)                 # never blocks: a slow network drops frames instead
            sent_bytes += len(payload) + MSG.size
            frames += 1
        if now - t0 >= 2:
            dt = now - t0
            print(f"sending {sent_bytes * 8 / 1e6 / dt:.2f} Mbps, {frames / dt:.1f} fps")
            sent_bytes, frames, t0 = 0, 0, now

        cv2.imshow("Client A - your camera (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
except OSError as e:
    print("Connection to Edge Server 1 lost:", e)

stop.set()
cap.release()
link.close()
cv2.destroyAllWindows()
