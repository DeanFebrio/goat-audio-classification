import pandas as pd
import streamlit as st

from utils import config, data_loader, preprocessing as pre, ui, visualization as viz

st.title("Methodology and Technical Pipeline")
st.graphviz_chart("""
digraph {
  rankdir=LR; nodesep=0.2; ranksep=0.25; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f2f5f3", color="#1f6f50", fontname="Arial", fontsize=12, margin="0.12,0.08"];
  edge [color="#5f6368"];
  a [label="1 Load WAV"]; b [label="2 Resample\\n22.05 kHz mono"]; c [label="3 Pad / cut\\nto 2 s"];
  d [label="4 MFCC\\n40 × 87"]; e [label="5 Normalise\\n(train statistics)"];
  f [label="6 Network\\nLevel 1", fillcolor="#dcebfb", color="#257de0"];
  g [label="7 Network Level 2\\n(only if Stres)", fillcolor="#fde6d9", color="#f47230"];
  h [label="8 Final label", fillcolor="#1f6f50", fontcolor="white"];
  a -> b -> c -> d -> e -> f -> g -> h; f -> h [style=dashed];
}
""", width="stretch")

audio_tab, feature_tab, model_tab, level_tab = st.tabs(
    ["Audio preparation", "Features", "Model architectures", "Training and evaluation"])

df = data_loader.clips()
example = df[(df.recording == "test") & (df.orig == "Heat")].iloc[0]
audio = ui.load_clip_or_stop(example)
y = pre.fix_clip(audio["y"])
stack = pre.mfcc_stack(y)

with audio_tab:
    st.markdown(
        f"1. **Loading:** `librosa.load` reads the WAV file (the files are {audio['native_sr'] / 1000:g} kHz mono).\n"
        "2. **Sampling rate:** resampled to **22,050 Hz**, mono.\n"
        "3. **Length:** zero-padded at the end, or cut, to **2 s = 44,100 samples**.\n\n"
        "Silence trimming, peak normalisation, noise reduction and pre-emphasis are **not** applied.")
    st.caption(f"Example (a real Heat test clip): `{example.filename}`")
    st.audio(str(data_loader.audio_path(example.rel_path)))
    ui.plot(viz.waveform(audio["y"]))

with feature_tab:
    st.markdown(
        "**MFCC** (mel-frequency cepstral coefficients) summarise the shape of the spectrum in each short frame:\n\n"
        "- window 2,048 samples (93 ms), hop 512 samples (23 ms) → **87 frames**\n"
        "- 128 mel bands, then **40 coefficients** per frame\n"
        "- the BiLSTM experiments also tried adding delta and delta-delta (120 values per frame); "
        "the models in this demo use plain MFCC\n\n"
        "**Normalisation:** each coefficient is shifted and scaled using the mean and standard deviation "
        "of the **training clips only**. The same saved values are applied at prediction time.")
    left, right = st.columns(2)
    with left:
        ui.plot(viz.log_mel(y))
    with right:
        ui.plot(viz.mfcc(stack[:pre.N_MFCC], "MFCC before normalisation"))
    run = data_loader.get_run(config.PIPELINES["selected"]["L1"])
    mean, std = run["norm"]
    left, right = st.columns(2)
    with left:
        ui.plot(viz.mfcc((stack[:pre.N_MFCC] - mean) / std, "MFCC after normalisation (model input)"))
    with right:
        st.markdown("Before normalisation, the first coefficient (overall loudness) is hundreds of times "
                    "larger than the others and dominates the colour scale. Afterwards every coefficient "
                    "has a comparable range, so the network can use all of them.")

with model_tab:
    st.markdown(
        "| Model | Idea | Parameters (L1) |\n|---|---|---:|\n"
        "| VGG-style CNN | 4 blocks of two 3×3 convolutions (64 → 512 filters), two Dense 4,096 layers | 42,453,443 |\n"
        "| Compact CNN | 3 blocks (16, 32, 64 filters) with batch norm and dropout, average over time, Dense 64 | 44,483 |\n"
        "| BiLSTM-attention | reads the frames forwards and backwards; attention weights the useful frames | 190,042 |\n")
    st.caption("YAMNet + MLP was tried in model_00 but has no saved checkpoint, so it is not part of this demo.")
    key = st.selectbox("Show the real layers of", list(config.PIPELINES),
                       format_func=lambda k: config.PIPELINES[k]["short"])
    level = st.radio("Level", ["L1", "L2"], horizontal=True)
    run_id = config.PIPELINES[key][level]
    try:
        model = data_loader.get_run(run_id)["model"]
        layers = [{"layer": type(layer).__name__,
                   "output shape": str(getattr(getattr(layer, "output", None), "shape", "")),
                   "parameters": layer.count_params()} for layer in model.layers]
        st.caption(f"Read from `{run_id}.keras` · total parameters: **{model.count_params():,}**")
        st.dataframe(pd.DataFrame(layers), hide_index=True, width="stretch")
    except Exception as exc:
        st.error(f"Could not load {run_id}: {exc}")

with level_tab:
    st.markdown(
        "**Level 1** learns three classes from all clips. **Level 2** is a separate network trained on Stres "
        "clips only, with five outputs. At prediction time Level 2 runs only when Level 1 answers Stres, "
        "so a Level 1 mistake cannot be repaired later.\n\n"
        "**Training:** Adam, categorical cross-entropy, at most 50 epochs, early stopping on validation loss "
        "(patience 5), learning rate halved after 2 stagnant epochs, seed 42.")
    st.markdown(
        "| Model | Learning rate | Batch size |\n|---|---:|---:|\n| VGG-style CNN | 0.0001 | 12 |\n"
        "| Compact CNN | 0.001 | 16 |\n| BiLSTM-attention | 0.0001 | 16 |")
    st.markdown(
        "**Evaluation:** accuracy, and macro-averaged precision, recall and F1. Macro-F1 gives every class the "
        "same weight, which matters because the classes are unbalanced (1,194 Heat clips, 146 Social isolation).\n\n"
        "**Data splits:** the recording-level split (2,445 / 888 / 799) keeps all cuts of one recording id "
        "together. The official folder split (2,627 / 668 / 837) shares recording ids between training and test.")
