import streamlit as st

from utils import config, data_loader, ui, visualization as viz

st.title("Prediction Analysis")
st.markdown("Where does each model succeed and fail? These are saved predictions of the actual checkpoints "
            "(recording-level split), so nothing is re-evaluated while you click around.")

c1, c2, c3 = st.columns([1.6, 1, 1])
key = c1.selectbox("Model", list(config.PIPELINES), format_func=lambda k: config.PIPELINES[k]["short"])
subset = c2.selectbox("Dataset split", ["test", "val", "train"], format_func=config.SPLIT_LABELS.get)
task = c3.selectbox("Task", list(data_loader.TASKS), format_func=data_loader.TASKS.get)
if subset == "train":
    st.warning("Training clips: the model learned from these, so the scores are inflated.")

rows, classes, prob = data_loader.task_view(key, task, subset)
s = data_loader.score(rows, classes)
a, b, c, d = st.columns(4)
a.metric("Clips", f"{len(rows):,}")
b.metric("Accuracy", f"{s['accuracy']:.1%}")
c.metric("Macro-F1", f"{s['macro_f1']:.3f}")
d.metric("Misclassified", f"{int((~rows.correct).sum()):,}")

left, right = st.columns([1.15, 1])
with left:
    st.subheader("Confusion matrix")
    ui.plot(viz.confusion_matrix(s["cm"], classes))
with right:
    st.subheader("Per class")
    st.dataframe(s["per_class"].style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("**Recall:** of the clips that truly are this class, how many were found. "
               "**Precision:** of the clips predicted as this class, how many really are.")

st.subheader("Individual predictions")
f1, f2 = st.columns(2)
truth = f1.selectbox("Filter by true class", [ui.ALL] + classes)
outcome = f2.radio("Show", ["All", "Correct", "Incorrect"], horizontal=True)
view = rows
if truth != ui.ALL:
    view = view[view.truth == truth]
if outcome != "All":
    view = view[view.correct == (outcome == "Correct")]
if view.empty:
    st.info("No clips match.")
    st.stop()

view = view.sort_values("confidence", ascending=False)
shown = view[["filename", "truth", "predicted", "confidence", "correct"]].copy()
shown["correct"] = shown.correct.map({True: "✅", False: "❌"})
st.caption(f"{len(view):,} clips, most confident first. Select a row to listen to it.")
event = st.dataframe(shown.rename(columns={"truth": "true label"}).style.format({"confidence": "{:.1%}"}),
                     hide_index=True, width="stretch", height=320,
                     on_select="rerun", selection_mode="single-row")
selected = event.selection.rows
row = view.iloc[selected[0] if selected and selected[0] < len(view) else 0]

with st.container(border=True):
    mark = "✅" if row.correct else "❌"
    st.markdown(f"{mark} **{row.filename}**  \ntrue: **{row.truth}**  ·  predicted: **{row.predicted}** "
                f"({row.confidence:.1%})")
    try:
        st.audio(str(data_loader.audio_path(row.rel_path)))
        audio = data_loader.read_clip(row.rel_path)
        left, right = st.columns(2)
        with left:
            ui.plot(viz.waveform(audio["y"]))
        with right:
            if prob is not None:
                position = rows.index.get_loc(row.name)
                ui.plot(viz.probability_bars(classes, prob[position], row.predicted, row.truth))
            else:
                st.caption("End-to-end labels come from two networks, so there is no single probability "
                           "distribution. Choose the Level 1 or Level 2 task to see one.")
    except Exception as exc:
        st.error(f"Could not read this clip: {exc}")
