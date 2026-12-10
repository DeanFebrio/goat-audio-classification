import time

import pandas as pd
import streamlit as st

from utils import config, data_loader, inference, ui, visualization as viz


def quick_examples():
    """Three test clips chosen from the saved predictions of the selected pipeline."""
    rows, _, _ = data_loader.task_view("selected", "E2E", "test")
    stres = rows.truth.isin(config.STRES_CLASSES)
    picks = {
        "Stops at Level 1": rows[rows.correct & (rows.truth == "Birahi")],
        "Goes to Level 2": rows[rows.correct & stres],
        "A mistake": rows[~rows.correct & stres],
    }
    return {name: part.sort_values("confidence", ascending=False).iloc[0].rel_path
            for name, part in picks.items() if len(part)}


def use_example(rel_path):
    st.session_state.update(pick_scheme="recording", pick_subset="test", pick_level="L1",
                            pick_class=ui.ALL, pick_clip=rel_path)
    st.session_state.pop("result", None)


def verdict(predicted, truth):
    if predicted == truth:
        st.success(f"Correct: predicted **{predicted}**", icon=":material/check_circle:")
    else:
        st.error(f"Incorrect: predicted **{predicted}**, true label is **{truth}**", icon=":material/cancel:")


st.title("Model Demo")
st.markdown("Run the trained checkpoints on a dataset clip. The model receives only the audio.")

key = st.selectbox("Model", list(config.PIPELINES), format_func=lambda k: config.PIPELINES[k]["name"])
pipe = config.PIPELINES[key]
st.caption(f"{pipe['note']}  \nCheckpoints: `{pipe['L1']}.keras` and `{pipe['L2']}.keras` "
           "(recording-level split, seed 42).")

examples = quick_examples()
cols = st.columns([1.6] + [1] * len(examples), vertical_alignment="center")
cols[0].markdown("**Quick examples** (hand-picked from test results):")
for col, (name, path) in zip(cols[1:], examples.items()):
    col.button(name, on_click=use_example, args=(path,), width="stretch")

row = ui.sample_picker()
if row is None:
    st.stop()
audio = ui.load_clip_or_stop(row)
st.audio(str(data_loader.audio_path(row.rel_path)))
ui.plot(viz.waveform(audio["y"]))

if row.recording == "train":
    st.warning("This clip was in the **training data** of these checkpoints, so a correct answer here says "
               "little. Use a Testing clip of the recording-level split for a fair demonstration.")
elif row.recording == "val":
    st.info("This clip was in the **validation data** used to choose the models.")

try:
    l1_run, l2_run = data_loader.get_run(pipe["L1"]), data_loader.get_run(pipe["L2"])
except Exception as exc:
    st.error(f"This model cannot be used: {exc}")
    st.stop()

wanted = (row.rel_path, key)
if st.button("Run Classification", type="primary", width="stretch"):
    start = time.perf_counter()
    try:
        with st.spinner("Extracting features and running the model..."):
            result = inference.predict_clip(data_loader.audio_path(row.rel_path), l1_run, l2_run)
        st.session_state["result"] = (wanted, result, time.perf_counter() - start)
    except Exception as exc:
        st.error(f"Inference failed: {exc}")

stored = st.session_state.get("result")
if not stored or stored[0] != wanted:
    st.caption("Press **Run Classification** to see the prediction.")
    st.stop()
_, result, seconds = stored
l1, l2 = result["level1"], result["level2"]
final_truth = row.orig if row.l1 == "Stres" else row.l1

# ---------- prediction path ----------
st.subheader("Prediction path")
steps = [("Audio", "2 s clip"),
         ("Level 1", f"{l1['label']} ({l1['confidence']:.0%})"),
         ("Level 2", f"{l2['label']} ({l2['confidence']:.0%})" if l2 else "not run"),
         ("Final label", result["final"])]
cols = st.columns(4)
decided_by = "Level 2" if l2 else "Level 1"
for col, (name, value) in zip(cols, steps):
    with col.container(border=True):
        st.caption(name + ("  ·  decided here" if name == decided_by else ""))
        st.markdown(f"**{value}**")
verdict(result["final"], final_truth)
st.caption(f"Computed just now from the audio file in {seconds:.2f} s. Percentages are softmax outputs of the "
           "network; they are not calibrated probabilities of being right.")

# ---------- per level ----------
left, right = st.columns(2, gap="large")
with left:
    st.subheader("Level 1")
    a, b, c = st.columns(3)
    ui.field(a, "Predicted", l1["label"])
    ui.field(b, "Ground truth", row.l1)
    ui.field(c, "Confidence", f"{l1['confidence']:.1%}")
    verdict(l1["label"], row.l1)
    ui.plot(viz.probability_bars(l1["classes"], l1["prob"], l1["label"], row.l1))
with right:
    st.subheader("Level 2")
    if l2:
        truth2 = row.orig if row.l1 == "Stres" else None
        a, b, c = st.columns(3)
        ui.field(a, "Predicted", l2["label"])
        ui.field(b, "Ground truth", truth2 or "none")
        ui.field(c, "Confidence", f"{l2['confidence']:.1%}")
        if truth2:
            verdict(l2["label"], truth2)
        else:
            st.error(f"This clip is not a Stres clip (true label **{row.l1}**). Level 1 sent it here by "
                     "mistake, so no Level 2 answer can be correct.")
        ui.plot(viz.probability_bars(l2["classes"], l2["prob"], l2["label"], truth2))
    else:
        st.info(f"Level 2 was **not run**, because Level 1 predicted **{l1['label']}**. Level 2 only separates "
                "the five kinds of Stres.")
        if row.l1 == "Stres":
            st.warning(f"The clip really is Stres ({row.orig}), so Level 1 missed it.")

# ---------- compare ----------
st.divider()
if st.toggle("Compare all four models on this clip"):
    table = []
    for other_key, other in config.PIPELINES.items():
        try:
            res = inference.predict_clip(data_loader.audio_path(row.rel_path),
                                         data_loader.get_run(other["L1"]), data_loader.get_run(other["L2"]))
            table.append({"model": other["short"],
                          "Level 1": f"{res['level1']['label']} ({res['level1']['confidence']:.0%})",
                          "Level 2": f"{res['level2']['label']} ({res['level2']['confidence']:.0%})"
                          if res["level2"] else "not run",
                          "final label": res["final"],
                          "result": "✅ correct" if res["final"] == final_truth else "❌ incorrect"})
        except Exception as exc:
            table.append({"model": other["short"], "final label": f"unavailable: {exc}"})
    st.markdown(f"True label: **{final_truth}**")
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("One clip cannot rank models. See the Performance Dashboard for results over the whole test set.")
