"""Two-level inference. Takes audio only; ground-truth labels never enter this module."""
import numpy as np

from utils import preprocessing


def predict_level(run, stack):
    """run: output of model_loader.load_run; stack: (120, 87) features of one clip."""
    meta = run["meta"]
    x = preprocessing.select_feature(stack, meta["cfg"]["feature"])[np.newaxis]
    x = preprocessing.to_model_input(x, run["norm"], meta["input_kind"])
    prob = np.asarray(run["model"](x, training=False))[0]
    best = int(prob.argmax())
    return {"run_id": meta["run_id"], "classes": meta["classes"], "prob": prob,
            "label": meta["classes"][best], "confidence": float(prob[best])}


def predict_clip(path, l1_run, l2_run):
    """Level 1 on every clip; Level 2 only when Level 1 predicts 'Stres'."""
    y = preprocessing.fix_clip(preprocessing.load_audio(path))
    stack = preprocessing.mfcc_stack(y)
    level1 = predict_level(l1_run, stack)
    level2 = predict_level(l2_run, stack) if level1["label"] == "Stres" else None
    return {"level1": level1, "level2": level2, "final": (level2 or level1)["label"]}
