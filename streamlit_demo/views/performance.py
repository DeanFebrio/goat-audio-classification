import pandas as pd
import streamlit as st

from utils import config, data_loader, ui, visualization as viz

LEVEL_NAMES = {"L1": "Level 1 (3 classes)", "L2": "Level 2 (5 classes)"}

st.title("Model Performance Dashboard")
st.warning("All results come from **one training seed (42)**. Small differences between models are not "
           "statistically conclusive rankings.", icon=":material/info:")

official_tab, recording_tab, validation_tab = st.tabs(
    ["Official split (reference)", "Recording-level split (demo models)", "Validation experiments"])

# ================= official split =================
with official_tab:
    res = data_loader.official_results()
    res["task"] = res.level.map(LEVEL_NAMES)
    st.caption("Test set of the official folder split: 837 clips (Level 1), 332 Stres clips (Level 2). "
               "Original CNN values are from the saved outputs of model_00.ipynb. Revised values are from the "
               "official-split run's result file; that run's checkpoints are no longer on disk.")
    table = res.sort_values("level", kind="stable")[["task", "model", "accuracy", "macro_f1", "macro_precision", "macro_recall"]]
    st.dataframe(table.rename(columns={"macro_f1": "macro-F1", "macro_precision": "macro precision",
                                       "macro_recall": "macro recall"})
                 .style.format({"accuracy": "{:.1%}", "macro-F1": "{:.3f}", "macro precision": "{:.3f}",
                                "macro recall": "{:.3f}"}), hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        ui.plot(viz.grouped_bars(res, "task", "accuracy", "model", viz.MODEL_COLORS, "Accuracy", percent=True))
    with right:
        ui.plot(viz.grouped_bars(res, "task", "macro_f1", "model", viz.MODEL_COLORS, "Macro-F1"))
    st.markdown("**Reading it:** on Level 1 the three models are within 5 points. On Level 2 the VGG CNN "
                "drops sharply, while the Compact CNN stays close to the original with far fewer parameters.")

    left, right = st.columns(2)
    with left:
        ui.plot(viz.grouped_bars(res, "task", "macro_precision", "model", viz.MODEL_COLORS, "Macro precision"))
    with right:
        ui.plot(viz.grouped_bars(res, "task", "macro_recall", "model", viz.MODEL_COLORS, "Macro recall"))
    st.caption("Original CNN values are reported to two decimals in model_00.ipynb.")

    st.subheader("Recall per class")
    level = st.radio("Level", ["L2", "L1"], format_func=LEVEL_NAMES.get, horizontal=True)
    classes = config.L1_CLASSES if level == "L1" else config.STRES_CLASSES
    long = res[res.level == level].melt(id_vars="model", value_vars=[f"recall__{c}" for c in classes],
                                        var_name="class", value_name="recall")
    long["class"] = long["class"].str.replace("recall__", "").str.replace(
        "Presence of unknown visitors", "Unknown visitors")
    ui.plot(viz.grouped_bars(long, "class", "recall", "model", viz.MODEL_COLORS,
                             "Share of each true class that was found", height=420))
    if level == "L2":
        st.markdown("**Mother-kid separation** is the clearest difference: recall **0.76** for the Compact CNN, "
                    "**0.59** for the original CNN and **0.00** for the revised VGG CNN, which never "
                    "predicted it correctly in this run.")

    st.subheader("Confusion matrices")
    st.caption("Only the original CNN's matrices were saved for this split (images below are the stored outputs "
               "of model_00.ipynb). The prediction arrays of the revised official-split run were not kept, "
               "so no matrix is shown for it.")
    left, right = st.columns(2)
    left.image(str(config.APP_DATA / "model00_cm_level1.png"), caption="Original CNN, Level 1", width="stretch")
    right.image(str(config.APP_DATA / "model00_cm_level2.png"), caption="Original CNN, Level 2 (the title inside the image says 'Level 1'; "
                "that is a labelling slip in the original notebook)", width="stretch")

    st.subheader("Recording overlap in the official split")
    overlap = data_loader.overlap_results()
    overlap["model"] = overlap.arch.map(data_loader.MODEL_NAMES)
    overlap["task"] = overlap.level.map(LEVEL_NAMES)
    st.dataframe(overlap[["task", "model", "test_subset", "n", "accuracy", "macro_f1"]]
                 .rename(columns={"test_subset": "test clips whose...", "n": "clips", "macro_f1": "macro-F1"})
                 .style.format({"accuracy": "{:.1%}", "macro-F1": "{:.3f}"}), hide_index=True, width="stretch")
    st.markdown(
        "Going by file names, 630 of the 837 test clips share a recording id with training clips, and both "
        "revised models score higher on those. That is **consistent with** an optimistic official-split "
        "score, but it does not prove data leakage: the ids are inferred from file names, and the two groups "
        "may differ in other ways.")

# ================= recording split =================
with recording_tab:
    st.caption("Test set of the recording-level split (799 clips; 330 of them Stres). No recording id is shared "
               "with training. These numbers are computed from the saved predictions of the checkpoints "
               "used in this demo. They are **not** comparable one-to-one with the official-split tab.")
    rows, classes, _ = data_loader.task_view("selected", "E2E", "test")
    e2e = data_loader.score(rows, classes)
    stres_true = rows.truth.isin(config.STRES_CLASSES)
    stres_pred = rows.predicted.isin(config.STRES_CLASSES)
    st.subheader("End-to-end, selected pipeline (7 labels)")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{e2e['accuracy']:.1%}")
    b.metric("Macro-F1", f"{e2e['macro_f1']:.3f}")
    c.metric("Stres clips missed by Level 1", f"{int((stres_true & ~stres_pred).sum())} / {int(stres_true.sum())}")
    d.metric("Non-Stres clips sent to Level 2", int((~stres_true & stres_pred).sum()))

    summary = []
    for key, pipe in config.PIPELINES.items():
        for task, task_name in data_loader.TASKS.items():
            r, cls, _ = data_loader.task_view(key, task, "test")
            s = data_loader.score(r, cls)
            summary.append({"model": pipe["short"], "task": task_name, "accuracy": s["accuracy"],
                            "macro_f1": s["macro_f1"], "macro_precision": s["macro_precision"],
                            "macro_recall": s["macro_recall"]})
    summary = pd.DataFrame(summary)
    colors = dict(zip([p["short"] for p in config.PIPELINES.values()], ["#6a4ce2", viz.AQUA, viz.ORANGE, viz.BLUE]))
    metric = st.radio("Metric", ["macro_f1", "accuracy", "macro_precision", "macro_recall"], horizontal=True,
                      format_func={"macro_f1": "Macro-F1", "accuracy": "Accuracy",
                                   "macro_precision": "Macro precision", "macro_recall": "Macro recall"}.get)
    ui.plot(viz.grouped_bars(summary, "task", metric, "model", colors, None, percent=metric == "accuracy",
                             height=420))
    st.caption("Level 2 here is scored only on clips labelled Stres. End-to-end includes Level 1's routing "
               "mistakes. The demo's Compact CNN Level 1 was retrained using the notebook configuration and split.")

    st.subheader("Confusion matrices")
    key = st.selectbox("Model", list(config.PIPELINES), format_func=lambda k: config.PIPELINES[k]["name"])
    for tab, task in zip(st.tabs(list(data_loader.TASKS.values())), data_loader.TASKS):
        with tab:
            r, cls, _ = data_loader.task_view(key, task, "test")
            s = data_loader.score(r, cls)
            ui.plot(viz.confusion_matrix(s["cm"], cls))
            st.caption("Each row adds to 100%: of all clips with that true label, where did they go? "
                       "Counts are in brackets.")

# ================= validation =================
with validation_tab:
    val = data_loader.validation_results()
    st.caption("All 20 training runs of the notebook, scored on the recording-level validation set. "
               "Model selection used these numbers only.")
    level = st.radio("Level ", ["L1", "L2"], format_func=LEVEL_NAMES.get, horizontal=True)
    view = val[val.level == level].sort_values("val_macro_f1", ascending=False)
    st.dataframe(view[["arch", "feature", "normalize", "class_weight", "lr", "n_params",
                       "val_accuracy", "val_macro_f1", "best_epoch"]]
                 .style.format({"val_accuracy": "{:.1%}", "val_macro_f1": "{:.3f}", "n_params": "{:,}",
                                "lr": "{:g}"}), hide_index=True, width="stretch")
    run_id = st.selectbox("Training curves of run", view.run_id.tolist())
    try:
        hist = data_loader.history(run_id)
    except FileNotFoundError:
        st.info("Training curves are unavailable for this run.")
    else:
        left, right = st.columns(2)
        with left:
            ui.plot(viz.training_curves(hist, "loss", "Loss"))
        with right:
            ui.plot(viz.training_curves(hist, "accuracy", "Accuracy"))
