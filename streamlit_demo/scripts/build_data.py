"""One-time, read-only preparation of the files in streamlit_demo/data/.

1. clips.csv         every clip with its label and its subset in both split schemes
2. predictions.npz   softmax outputs of the saved checkpoints for every clip (no training)
3. checks the recomputed numbers against the saved results and demo baseline
4. model00_*.png     confusion matrices exactly as stored in model_00.ipynb

Run from the project folder:  python streamlit_demo/scripts/build_data.py
"""
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from utils import config, model_loader, preprocessing

config.APP_DATA.mkdir(exist_ok=True)

# ---------- 1. clip index ----------
split = pd.read_csv(config.RESULT_DIR / "split.csv")
parts = split.path.str.replace("\\", "/", regex=False).str.split("/")
clips = pd.DataFrame({
    "rel_path": parts.str[-3:].str.join("/"),
    "filename": split.filename, "orig": split.orig, "l1": split.l1, "group": split.group,
    "folder": parts.str[-3], "recording": split.subset,
})
# official mode of the notebook: validation is carved from training/ by recording, testing/ is the test set
pool = clips.index[clips.folder == "training"].to_numpy()
tr, va = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(
    pool, clips.loc[pool, "orig"], groups=clips.loc[pool, "group"]))
clips["official"] = "test"
clips.loc[pool[tr], "official"] = "train"
clips.loc[pool[va], "official"] = "val"
counts = clips.official.value_counts().to_dict()
assert counts == {"train": 2627, "test": 837, "val": 668}, counts
assert all((config.DATA_ROOT / p).is_file() for p in clips.rel_path), "some audio files are missing"
clips.to_csv(config.APP_DATA / "clips.csv", index=False)
print("clips.csv:", len(clips), "official", counts, "recording", clips.recording.value_counts().to_dict())

# ---------- 2. predictions ----------
cache_files = sorted((config.RUN_DIR / "cache").glob("mfcc_*.npz"))
assert cache_files, "feature cache not found in revised_outputs/cache"
z = np.load(cache_files[0])
feats = z["feats"][z["ok"]]
assert len(feats) == len(clips)

# the cache must match a fresh extraction from the audio files
for i in np.random.default_rng(0).choice(len(clips), 12, replace=False):
    fresh = preprocessing.mfcc_stack(preprocessing.fix_clip(
        preprocessing.load_audio(config.DATA_ROOT / clips.rel_path[i])))
    assert np.allclose(fresh, feats[i], atol=1e-2), f"cache differs from audio for {clips.rel_path[i]}"
print("feature cache matches fresh extraction (12 random clips)")

probs = {}
for run_id in sorted({p[level] for p in config.PIPELINES.values() for level in ("L1", "L2")}):
    run = model_loader.load_run(run_id)
    x = preprocessing.select_feature(feats, run["meta"]["cfg"]["feature"])
    x = preprocessing.to_model_input(x, run["norm"], run["meta"]["input_kind"])
    probs[run_id] = run["model"].predict(x, batch_size=64, verbose=0).astype(np.float32)
    print("predicted", run_id)
    del run
np.savez_compressed(config.APP_DATA / "predictions.npz", **probs)

# ---------- 3. verification ----------
val_csv = pd.read_csv(config.RESULT_DIR / "val_results.csv").set_index("run_id")
is_stres = (clips.l1 == "Stres").to_numpy()
y1 = clips.l1.map({c: i for i, c in enumerate(config.L1_CLASSES)}).to_numpy()
y2 = clips.orig.map({c: i for i, c in enumerate(config.STRES_CLASSES)}).fillna(-1).astype(int).to_numpy()
for run_id, p in probs.items():
    level = run_id[:2]
    mask = (clips.recording == "val").to_numpy() & (is_stres if level == "L2" else True)
    y = y1 if level == "L1" else y2
    f1 = f1_score(y[mask], p[mask].argmax(1), average="macro")
    print(f"  {run_id}: val macro-F1 {f1:.4f} (saved {val_csv.val_macro_f1[run_id]:.4f})")
    assert abs(f1 - val_csv.val_macro_f1[run_id]) < 0.01

sel = config.PIPELINES["selected"]
test = (clips.recording == "test").to_numpy()
pred1, pred2 = probs[sel["L1"]].argmax(1), probs[sel["L2"]].argmax(1)
e2e_pred = np.where(pred1 == 2, 2 + pred2, pred1)
e2e_true = np.where(y1 == 2, 2 + y2, y1)
got = {
    "L1": (accuracy_score(y1[test], pred1[test]), f1_score(y1[test], pred1[test], average="macro")),
    "L2": (accuracy_score(y2[test & is_stres], pred2[test & is_stres]),
           f1_score(y2[test & is_stres], pred2[test & is_stres], average="macro")),
    "end-to-end": (accuracy_score(e2e_true[test], e2e_pred[test]),
                   f1_score(e2e_true[test], e2e_pred[test], average="macro")),
}
expected = {"L1": (0.762, 0.759), "L2": (0.730, 0.709), "end-to-end": (0.710, 0.651)}
for key, (acc, f1) in got.items():
    print(f"  test {key}: accuracy {acc:.4f}, macro-F1 {f1:.4f} (notebook {expected[key]})")
    assert abs(acc - expected[key][0]) < 0.006 and abs(f1 - expected[key][1]) < 0.006

# ---------- 4. model_00 confusion matrices ----------
nb = json.loads((config.PROJECT_DIR / "model_00.ipynb").read_text(encoding="utf-8"))
for cell_no, name in ((44, "model00_cm_level1.png"), (57, "model00_cm_level2.png")):
    image = next(o["data"]["image/png"] for o in nb["cells"][cell_no]["outputs"]
                 if "image/png" in o.get("data", {}))
    (config.APP_DATA / name).write_bytes(base64.b64decode("".join(image)))
    print("saved", name)
print("done")
