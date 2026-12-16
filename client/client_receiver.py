# CLIENT B (receiver): shows the finished video from Edge Server 2 and plays the sound. No AI runs here.
#
# Run:  python client_receiver.py EDGE2_IP        e.g.  python client_receiver.py 54.12.34.56
#       python client_receiver.py 127.0.0.1       (edge servers on this same computer)
# Options: --port 7200  --no-audio  --speaker 3
# Needs:   pip install opencv-python numpy sounddevice      (Linux also: sudo apt install libportaudio2)
#
# Messages from Edge Server 2: [1 byte type][4 bytes length][payload]
#   b"J" = finished frame as JPEG    b"V" = finished raw frame (W*H*3, BGR)    b"A" = 20 ms of sound
import argparse, collections, socket, struct, threading, time
import cv2
import numpy as np

W, H = 640, 360
AUDIO_RATE, AUDIO_BLOCK = 16000, 320
AUDIO_START_BLOCKS = 3          # buffer 60 ms before playing (smooths network hiccups)
AUDIO_MAX_BLOCKS = 10           # never more than 200 ms behind
MSG = struct.Struct(">cI")

p = argparse.ArgumentParser(description="Client B: show the video from Edge Server 2")
p.add_argument("edge2", help="IP address of Edge Server 2")
p.add_argument("--port", type=int, default=7200)
p.add_argument("--no-audio", action="store_true")
p.add_argument("--speaker", type=int, default=None, help="speaker number (list them: python3 -m sounddevice)")
args = p.parse_args()

def recv_exact(sock, n):
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("Edge Server 2 closed the connection")
        got += k
    return buf

def recv_msg(sock):
    kind, n = MSG.unpack(recv_exact(sock, MSG.size))
    return kind, recv_exact(sock, n)

def connect(host, port, what):
    while True:
        try:
            s = socket.create_connection((host, port), timeout=5)
            s.settimeout(None)
            print(f"Connected to {what} at {host}:{port}")
            return s
        except OSError as e:
            print(f"Waiting for {what} at {host}:{port} ({e}) - retrying in 3 s ...")
            time.sleep(3)

# ---------------------------------------------------------------- audio playback
# A separate thread WRITES the sound to the speaker (no callback): stream.write() waits until the
# sound card has room, so it plays at exactly the right speed and works with any sound card.
audio_q = collections.deque()           # 20 ms chunks from the network
audio_lock = threading.Lock()
audio_playing = False
audio_stats = {"chunks": 0, "played": 0, "errors": 0, "last_error": ""}
speaker = None

def speaker_loop(stream):
    global audio_playing
    silence = np.zeros((AUDIO_BLOCK, 1), np.int16)
    while True:
        try:
            with audio_lock:
                n = len(audio_q)
                if not audio_playing and n >= AUDIO_START_BLOCKS:
                    audio_playing = True              # enough buffered: start playing
                chunk = audio_q.popleft() if (audio_playing and n) else None
            if chunk is None:
                audio_playing = False                 # ran dry: buffer a little again
                stream.write(silence)                 # keep the speaker fed with 20 ms of silence
            else:
                stream.write(np.frombuffer(chunk, np.int16).reshape(-1, 1))
                audio_stats["played"] += 1
        except Exception as e:
            audio_stats["errors"] += 1
            audio_stats["last_error"] = str(e)
            time.sleep(0.02)

if not args.no_audio:
    try:
        import sounddevice as sd
        speaker = sd.OutputStream(samplerate=AUDIO_RATE, channels=1, dtype="int16",
                                  device=args.speaker, latency="low")
        speaker.start()
        threading.Thread(target=speaker_loop, args=(speaker,), daemon=True).start()
        try:
            name = sd.query_devices(args.speaker if args.speaker is not None else sd.default.device[1])["name"]
        except Exception:
            name = "default output"
        print(f"Speaker on ({name}, {AUDIO_RATE} Hz)")
    except Exception as e:
        speaker = None
        print("Audio disabled:", e)
        print("  -> list speakers with:  python3 -m sounddevice   then add  --speaker <number>")

# ---------------------------------------------------------------- main loop
waiting = np.zeros((H, W, 3), np.uint8)
cv2.putText(waiting, "Connected - waiting for video ...", (110, H // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
WINDOW = "Client B - remote person (q to quit)"

# The network is read in its own thread, ALL the time, so:
#  - the window never shows "not responding" while waiting for video
#  - this program never makes the servers (or the sender) wait - old frames are simply skipped
latest = {"frame": None, "count": 0, "bytes": 0, "error": None}
lock = threading.Lock()

def reader(sock):
    try:
        while True:
            kind, payload = recv_msg(sock)
            with lock:
                latest["bytes"] += len(payload) + MSG.size
            if kind == b"A":
                with audio_lock:
                    audio_q.append(bytes(payload))
                    while len(audio_q) > AUDIO_MAX_BLOCKS:
                        audio_q.popleft()
                audio_stats["chunks"] += 1
            elif kind in (b"J", b"V"):
                with lock:
                    latest["frame"] = (kind, payload)          # keep only the newest
    except (ConnectionError, OSError) as e:
        latest["error"] = e

sock = connect(args.edge2, args.port, "Edge Server 2")
threading.Thread(target=reader, args=(sock,), daemon=True).start()
shown, frames, t0 = waiting, 0, time.time()
while latest["error"] is None:
    with lock:
        item, latest["frame"] = latest["frame"], None
    if item is not None:
        kind, payload = item
        if kind == b"J":
            img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = np.frombuffer(payload, np.uint8).reshape(H, W, 3)
        if img is not None:
            shown, frames = img, frames + 1
    now = time.time()
    if now - t0 >= 2:
        with lock:
            got, latest["bytes"] = latest["bytes"], 0
        print(f"receiving {got * 8 / 1e6 / (now - t0):.2f} Mbps, {frames / (now - t0):.1f} fps | "
              f"audio: {audio_stats['chunks'] / (now - t0):.0f} chunks/s in (50 = all), "
              f"{audio_stats['played'] / (now - t0):.0f} played/s, "
              f"{'playing' if audio_playing else ('NO SPEAKER' if speaker is None else 'waiting')}"
              f"{', ERROR: ' + audio_stats['last_error'] if audio_stats['errors'] else ''}")
        audio_stats["chunks"] = audio_stats["played"] = audio_stats["errors"] = 0
        frames, t0 = 0, now
    cv2.imshow(WINDOW, shown)
    if cv2.waitKey(10) & 0xFF == ord("q"):             # ~100 refreshes/s, window always responsive
        break
if latest["error"] is not None:
    print(latest["error"])

if speaker is not None:
    speaker.stop()
sock.close()
cv2.destroyAllWindows()
