"""Cached access to the clip index, saved predictions and result tables, plus metrics."""
import json

import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from utils import config, model_loader, preprocessing

MODEL_NAMES = {"model00_cnn": "Original CNN (model_00)", "vgg_cnn": "Revised VGG CNN",
               "compact_cnn": "Revised Compact CNN"}
TASKS = {"L1": "Level 1 (3 classes)", "L2": "Level 2 (5 Stres classes)", "E2E": "End-to-end (7 labels)"}


@st.cache_data
def clips():
    return pd.read_csv(config.APP_DATA / "clips.csv")


@st.cache_data
def predictions():
    with np.load(config.APP_DATA / "predictions.npz") as z:
        return {k: z[k] for k in z.files}


@st.cache_data
def official_results():
    frames = [pd.read_csv(config.APP_DATA / name)
              for name in ("model00_results.csv", "official_test_results.csv")]
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df.arch.map(MODEL_NAMES)
    return df


@st.cache_data
def overlap_results():
    return pd.read_csv(config.APP_DATA / "official_test_by_overlap.csv")


@st.cache_data
def validation_results():
    return pd.read_csv(config.RESULT_DIR / "val_results.csv")


@st.cache_data
def history(run_id):
    return json.loads((config.RESULT_DIR / f"{run_id}_history.json").read_text())


@st.cache_resource(show_spinner="Loading the model checkpoint...")
def get_run(run_id):
    return model_loader.load_run(run_id)


def audio_path(rel_path):
    return config.DATA_ROOT / rel_path


@st.cache_data(max_entries=64)
def read_clip(rel_path):
    """File info plus the waveform exactly as the model pipeline loads it."""
    path = audio_path(rel_path)
    info = sf.info(str(path))
    y = preprocessing.load_audio(path)
    return {"native_sr": info.samplerate, "channels": info.channels,
            "duration": info.frames / info.samplerate, "subtype": info.subtype, "y": y}


def task_view(pipeline_key, task, scheme_subset="test"):
    """Truth, prediction and class names for one task on one subset of the recording-level split.

    Level 2 uses the clips whose true Level 1 label is Stres. End-to-end routes by the Level 1 prediction.
    """
    df, probs = clips(), predictions()
    pipe = config.PIPELINES[pipeline_key]
    p1, p2 = probs[pipe["L1"]], probs[pipe["L2"]]
    mask = (df.recording == scheme_subset).to_numpy()
    if task == "L1":
        classes = config.L1_CLASSES
        truth, prob = df.l1, p1
        pred = np.array(classes)[p1.argmax(1)]
        conf = p1.max(1)
    elif task == "L2":
        classes = config.STRES_CLASSES
        mask &= (df.l1 == "Stres").to_numpy()
        truth, prob = df.orig, p2
        pred = np.array(classes)[p2.argmax(1)]
        conf = p2.max(1)
    else:
        classes = config.PIPELINE_CLASSES
        truth = df.l1.where(df.l1 != "Stres", df.orig)
        l1_pred = np.array(config.L1_CLASSES)[p1.argmax(1)]
        to_l2 = l1_pred == "Stres"
        pred = np.where(to_l2, np.array(config.STRES_CLASSES)[p2.argmax(1)], l1_pred)
        conf = np.where(to_l2, p2.max(1), p1.max(1))
        prob = None
    rows = df[mask].copy()
    rows["truth"] = truth[mask]
    rows["predicted"] = pred[mask]
    rows["confidence"] = conf[mask]
    rows["correct"] = rows.truth == rows.predicted
    return rows, list(classes), (prob[mask] if prob is not None else None)


def score(rows, classes):
    p, r, f, n = precision_recall_fscore_support(rows.truth, rows.predicted, labels=classes, zero_division=0)
    per_class = pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f, "clips": n})
    return {"accuracy": accuracy_score(rows.truth, rows.predicted), "macro_precision": p.mean(),
            "macro_recall": r.mean(), "macro_f1": f.mean(), "per_class": per_class,
            "cm": confusion_matrix(rows.truth, rows.predicted, labels=classes)}
