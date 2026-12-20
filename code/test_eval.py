# Train Baseline and final model (E3) on all 12 training clips, evaluate once on the 6 held-out test clips.
import sys, os, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load, feats, CFGS, CLASSES, PAIRS, plot_cm
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

def fit(X, y, cfg, seed):
    A, Y = [], []
    for k, c in zip(X, y):
        A.append(feats(k, cfg["norm"], cfg["vel"])); Y.append(c)
        if cfg["mirror"]:
            m = k.copy(); m[..., 0] = 1 - m[..., 0]
            for a, b in PAIRS: m[:, [a, b]] = m[:, [b, a]]
            A.append(feats(m, cfg["norm"], cfg["vel"])); Y.append(c)
    sc = StandardScaler().fit(A)
    clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=seed, alpha=1e-3).fit(sc.transform(A), Y)
    return sc, clf

if __name__ == "__main__":
    tr, te, out, mdir = sys.argv[1:5]; os.makedirs(out, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    X, y, _ = load(tr); Xt, yt, nt = load(te); res = {}
    for tag, key in [("baseline", "Baseline (raw coords)"), ("final", "E3 + mirror augmentation")]:
        cfg = CFGS[key]; models = [fit(X, y, cfg, s) for s in range(5)]
        pickle.dump({"cfg": cfg, "models": models, "classes": CLASSES}, open(os.path.join(mdir, f"{tag}.pkl"), "wb"))
        F = [feats(k, cfg["norm"], cfg["vel"]) for k in Xt]
        P = np.mean([clf.predict_proba(sc.transform(F)) for sc, clf in models], axis=0)  # 5-seed average
        pred = P.argmax(1); acc = float((pred == yt).mean())
        cm = confusion_matrix(yt, pred, labels=[0, 1, 2])
        plot_cm(cm, f"TEST {tag}  acc {acc:.2f}", os.path.join(out, "test_confusion_matrix.png" if tag == "final" else f"test_confusion_matrix_{tag}.png"))
        res[tag] = dict(acc=acc, cm=cm.tolist(), per_video=[dict(video=nt[i], true=CLASSES[yt[i]], pred=CLASSES[pred[i]],
                        conf=float(P[i, pred[i]]), probs={c: float(P[i, j]) for j, c in enumerate(CLASSES)}) for i in range(len(yt))])
        print(tag, acc); [print(" ", d["video"], d["true"], "->", d["pred"], f"{d['conf']:.2f}") for d in res[tag]["per_video"]]
    json.dump(res, open(os.path.join(out, "test_results.json"), "w"), indent=2)
