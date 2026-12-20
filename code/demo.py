# Demo video: skeleton overlay + predicted label + confidence + correct/wrong mark, on unseen test clips.
import sys, os, json, numpy as np, cv2, subprocess
vids, kps, res_json, out = sys.argv[1:5]
res = {d["video"]: d for d in json.load(open(res_json))["final"]["per_video"]}
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(0,11),(0,12)]
W, H, FPS, SLOW = 1280, 720, 30, 2   # each frame shown twice -> half speed
tmp = out + ".raw.mp4"; vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
def canvas(fr):
    h, w = fr.shape[:2]; s = min(W / w, H / h); fr = cv2.resize(fr, (int(w * s), int(h * s)))
    c = np.zeros((H, W, 3), np.uint8); y0, x0 = (H - fr.shape[0]) // 2, (W - fr.shape[1]) // 2
    c[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr; return c, s, x0, y0, w, h
t = np.zeros((H, W, 3), np.uint8)
for i, l in enumerate(["Baseball action classification", "Classes:  PITCH  /  SWING  /  BUNT"]):
    cv2.putText(t, l, (120, 320 + i * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
for _ in range(FPS * 4): vw.write(t)
for name in ["pitch_t1", "pitch_t2", "swing_t1", "swing_t2", "bunt_t1", "bunt_t2"]:
    d = res[name]; ok = d["pred"] == d["true"]; col = (80, 200, 80) if ok else (60, 60, 230)
    k = np.load(os.path.join(kps, name + ".npy")); cap = cv2.VideoCapture(os.path.join(vids, name + ".mp4")); f = 0
    while True:
        r, fr = cap.read()
        if not r: break
        c, s, x0, y0, w, h = canvas(fr)
        if f < len(k) and not np.isnan(k[f, 0, 0]):
            P = [(int(x0 + p[0] * w * s), int(y0 + p[1] * h * s)) for p in k[f]]
            for a, b in EDGES: cv2.line(c, P[a], P[b], (0, 255, 255), 3, cv2.LINE_AA)
            for j in range(11, 29): cv2.circle(c, P[j], 5, (255, 0, 255), -1)
        cv2.rectangle(c, (0, 0), (W, 110), (0, 0, 0), -1)
        cv2.putText(c, f"Predicted: {d['pred'].upper()}   conf {d['conf']:.2f}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, col, 3, cv2.LINE_AA)
        cv2.putText(c, f"True: {d['true'].upper()}   " + ("CORRECT" if ok else "WRONG"), (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3, cv2.LINE_AA)
        bar = "  ".join(f"{cl} {p:.2f}" for cl, p in d["probs"].items())
        cv2.putText(c, bar, (20, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        for _ in range(SLOW): vw.write(c)
        f += 1
    for _ in range(FPS): vw.write(c)   # hold last frame 1s
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out]); os.remove(tmp)
