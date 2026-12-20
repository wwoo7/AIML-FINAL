# keypoints -> features -> MLP. Baseline + 3 experiments, leave-one-clip-out CV, confusion matrix.
import sys, os, glob, json, numpy as np, warnings
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
CLASSES = ["pitch", "swing", "bunt"]; T = 32
# MediaPipe left/right landmark pairs for mirroring
PAIRS = [(1,4),(2,5),(3,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),(25,26),(27,28),(29,30),(31,32)]

def load(d):
    X, y, names = [], [], []
    for f in sorted(glob.glob(os.path.join(d, "*.npy"))):
        n = os.path.splitext(os.path.basename(f))[0]; c = n.split("_")[0].lower()
        if c not in CLASSES: continue
        k = np.load(f)
        if len(k) == 0 or np.isnan(k[:, 0, 0]).all(): print("skip (no pose):", n); continue
        X.append(k); y.append(CLASSES.index(c)); names.append(n)
    return X, np.array(y), names

def fill(k):  # linear interpolation over missing frames
    k = k[..., :2].copy(); t = np.arange(len(k)); ok = ~np.isnan(k[:, 0, 0])
    for j in range(33):
        for a in range(2): k[:, j, a] = np.interp(t, t[ok], k[ok, j, a])
    return k

def resample(k):
    src = np.linspace(0, 1, len(k)); dst = np.linspace(0, 1, T)
    return np.stack([[np.interp(dst, src, k[:, j, a]) for a in range(2)] for j in range(33)]).transpose(2, 0, 1)

def normalize(k):  # center on hip midpoint, scale by torso length (per clip)
    hip = (k[:, 23] + k[:, 24]) / 2; sh = (k[:, 11] + k[:, 12]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=1)) + 1e-6
    return (k - hip[:, None]) / torso

def feats(k, norm=True, vel=False):
    k = resample(fill(k))
    if norm: k = normalize(k)
    f = [k.reshape(-1)]
    if vel: f.append(np.diff(k, axis=0).reshape(-1))
    return np.concatenate(f)

def run(Xtr, ytr, Xte, cfg, seed):
    A, Y = [], []
    for k, c in zip(Xtr, ytr):
        A.append(feats(k, cfg["norm"], cfg["vel"])); Y.append(c)
        if cfg["mirror"]:  # flip horizontally in image coords (x -> 1-x) and swap L/R joints
            m = k.copy(); m[..., 0] = 1 - m[..., 0]
            for a, b in PAIRS: m[:, [a, b]] = m[:, [b, a]]
            A.append(feats(m, cfg["norm"], cfg["vel"])); Y.append(c)
    sc = StandardScaler().fit(A)
    clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=seed, alpha=1e-3)
    clf.fit(sc.transform(A), Y)
    return clf.predict(sc.transform([feats(k, cfg["norm"], cfg["vel"]) for k in Xte]))

def loocv(X, y, cfg, seeds=(0, 1, 2, 3, 4)):
    accs, preds_all = [], []
    for s in seeds:
        p = np.zeros_like(y)
        for i in range(len(X)):
            tr = [j for j in range(len(X)) if j != i]
            p[i] = run([X[j] for j in tr], y[tr], [X[i]], cfg, s)[0]
        accs.append((p == y).mean()); preds_all.append(p)
    # majority vote across seeds for the confusion matrix
    P = np.array(preds_all); vote = np.array([np.bincount(P[:, i], minlength=3).argmax() for i in range(len(y))])
    return float(np.mean(accs)), float(np.std(accs)), vote

def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.6)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    for i in range(3):
        for j in range(3): ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)

CFGS = {
    "Baseline (raw coords)":      dict(norm=False, vel=False, mirror=False),
    "E1 + hip/torso normalize":   dict(norm=True,  vel=False, mirror=False),
    "E2 + velocity features":     dict(norm=True,  vel=True,  mirror=False),
    "E3 + mirror augmentation":   dict(norm=True,  vel=True,  mirror=True),
}

if __name__ == "__main__":
    tr_dir, out = sys.argv[1], sys.argv[2]; te_dir = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(out, exist_ok=True)
    X, y, names = load(tr_dir)
    print("train clips:", {c: int((y == i).sum()) for i, c in enumerate(CLASSES)})
    res = {}; lines = ["| 설정 | LOOCV 정확도 (5 seeds) |", "|---|---|"]
    for name, cfg in CFGS.items():
        m, s, vote = loocv(X, y, cfg)
        cm = confusion_matrix(y, vote, labels=[0, 1, 2])
        tag = name.split()[0]; plot_cm(cm, f"{name}\nLOOCV acc {m:.2f}", os.path.join(out, f"cm_{tag}.png"))
        wrong = [f"{names[i]} → {CLASSES[vote[i]]}" for i in range(len(y)) if vote[i] != y[i]]
        res[name] = dict(acc=m, std=s, cm=cm.tolist(), wrong=wrong,
                         per_class={c: float((vote[y == i] == i).mean()) for i, c in enumerate(CLASSES)})
        lines.append(f"| {name} | {m:.2f} ± {s:.2f} |"); print(name, f"{m:.3f}±{s:.3f}", wrong)
    if te_dir:
        Xt, yt, nt = load(te_dir)
        if len(Xt):
            for name, cfg in [("Baseline (raw coords)", CFGS["Baseline (raw coords)"]), ("E3 + mirror augmentation", CFGS["E3 + mirror augmentation"])]:
                P = np.array([run(X, y, Xt, cfg, s) for s in range(5)])
                vote = np.array([np.bincount(P[:, i], minlength=3).argmax() for i in range(len(yt))])
                cm = confusion_matrix(yt, vote, labels=[0, 1, 2]); tag = "TEST_" + name.split()[0]
                plot_cm(cm, f"TEST {name}\nacc {(vote == yt).mean():.2f}", os.path.join(out, f"cm_{tag}.png"))
                res["TEST " + name] = dict(acc=float((vote == yt).mean()), cm=cm.tolist(),
                    preds={nt[i]: CLASSES[vote[i]] for i in range(len(yt))})
                print("TEST", name, (vote == yt).mean(), res["TEST " + name]["preds"])
    json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=2, ensure_ascii=False)
    open(os.path.join(out, "results_table.md"), "w").write("\n".join(lines) + "\n")
