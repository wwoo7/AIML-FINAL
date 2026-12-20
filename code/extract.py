# video -> keypoints (T, 33, 4: x, y, z, visibility) using MediaPipe PoseLandmarker
import sys, os, glob, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "pose_landmarker_full.task")
def extract(path):
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        h, w = fr.shape[:2]
        if max(h, w) > 960:
            s = 960 / max(h, w); fr = cv2.resize(fr, (int(w*s), int(h*s)))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        r = lm.detect_for_video(img, int(i * 1000 / fps)); i += 1
        if r.pose_landmarks:
            out.append([[p.x, p.y, p.z, p.visibility] for p in r.pose_landmarks[0]])
        else:
            out.append(np.full((33, 4), np.nan).tolist())
    lm.close(); cap.release()
    return np.array(out, dtype=np.float32)
if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]; os.makedirs(dst, exist_ok=True)
    for v in sorted(glob.glob(os.path.join(src, "*"))):
        name = os.path.splitext(os.path.basename(v))[0]
        k = extract(v)
        miss = np.isnan(k[:, 0, 0]).mean() if len(k) else 1
        np.save(os.path.join(dst, name + ".npy"), k)
        print(f"{name}: {len(k)} frames, missing {miss:.0%}")
