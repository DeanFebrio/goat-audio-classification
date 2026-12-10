"""Widgets shared by several pages."""
import random

import streamlit as st

from utils import config, data_loader, visualization as viz

LEVELS = {"L1": "Level 1 (3 classes)", "L2": "Level 2 (Stres subclasses)"}
ALL = "All classes"


def _keep_valid(key, options, default=None):
    """Reset a stored choice that is no longer among the options (before the widget is drawn)."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]


def sample_picker():
    """Split / level / class filters and a file list. Returns the chosen row of the clip index or None.

    The choice is shared between the Dataset Explorer and the Model Demo.
    """
    df = data_loader.clips()
    c1, c2, c3, c4 = st.columns([1.4, 1, 1.1, 1.3])
    _keep_valid("pick_scheme", list(config.SCHEMES), "recording")
    scheme = c1.selectbox("Split scheme", list(config.SCHEMES), key="pick_scheme",
                          format_func=lambda s: "Recording-level" if s == "recording" else "Official folders",
                          help="The demo checkpoints were trained on the recording-level split. "
                               "The official folder split (2,627 / 668 / 837) is the reference experiment.")
    _keep_valid("pick_subset", list(config.SPLIT_LABELS), "test")
    subset = c2.selectbox("Dataset split", list(config.SPLIT_LABELS), key="pick_subset",
                          format_func=config.SPLIT_LABELS.get)
    _keep_valid("pick_level", list(LEVELS), "L1")
    level = c3.selectbox("Classification level", list(LEVELS), key="pick_level", format_func=LEVELS.get)
    classes = config.L1_CLASSES if level == "L1" else config.STRES_CLASSES
    _keep_valid("pick_class", [ALL] + classes)
    cls = c4.selectbox("Class label", [ALL] + classes, key="pick_class")

    rows = df[df[scheme] == subset]
    if level == "L2":
        rows = rows[rows.l1 == "Stres"]
    if cls != ALL:
        rows = rows[(rows.l1 if level == "L1" else rows.orig) == cls]
    if rows.empty:
        st.warning("No clips match these filters.")
        return None

    options = rows.rel_path.tolist()
    labels = dict(zip(rows.rel_path, rows.orig + "  ·  " + rows.filename))
    _keep_valid("pick_clip", options)

    def pick_random():
        st.session_state["pick_clip"] = random.choice(options)

    left, right = st.columns([5, 1], vertical_alignment="bottom")
    clip = left.selectbox(f"Audio file ({len(options):,} available)", options, key="pick_clip",
                          format_func=lambda p: labels.get(p, p))
    right.button("Random clip", on_click=pick_random, width="stretch")
    with st.expander(f"Show the filtered file list ({len(rows):,} clips)"):
        st.dataframe(rows[["filename", "orig", "l1", "group"]].rename(
            columns={"orig": "original class", "l1": "level 1 label", "group": "recording id"}),
            hide_index=True, width="stretch", height=260)
    return df[df.rel_path == clip].iloc[0]


def load_clip_or_stop(row):
    try:
        return data_loader.read_clip(row.rel_path)
    except Exception as exc:  # missing or corrupted file
        st.error(f"Could not read `{row.rel_path}`: {exc}. Pick another clip.")
        st.stop()


def field(col, label, value):
    """Like st.metric, but long class names wrap instead of being cut off."""
    col.caption(label)
    col.markdown(f"##### {value}")


def clip_facts(row, audio):
    """Ground truth, split membership and file properties."""
    c1, c2, c3 = st.columns(3)
    field(c1, "Ground truth (Level 1)", row.l1)
    field(c2, "Ground truth (original class)", row.orig)
    field(c3, "Duration", f"{audio['duration']:.2f} s")
    st.caption(
        f"**File:** `{row.filename}`  ·  **Folder:** `{row.rel_path.rsplit('/', 1)[0]}`  ·  "
        f"**Recording id** (inferred from the file name): `{row.group}`")
    st.caption(
        f"**File sampling rate:** {audio['native_sr']:,} Hz, {audio['channels']} channel, {audio['subtype']}  ·  "
        f"**Resampled to** 22,050 Hz for the model  ·  "
        f"**Recording-level split:** {config.SPLIT_LABELS[row.recording]}  ·  "
        f"**Official split:** {config.SPLIT_LABELS[row.official]}")


def plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def audio_visuals(y):
    plot(viz.waveform(y))
    st.caption("**Waveform:** air pressure over time. Tall sections are loud, flat sections are quiet. "
               "The model always sees exactly 2 s: shorter clips are zero-padded, longer ones cut.")
    left, right = st.columns(2)
    with left:
        from utils import preprocessing
        plot(viz.log_mel(preprocessing.fix_clip(y)))
        st.caption("**Log-mel spectrogram:** energy per frequency band over time, on the perceptual mel scale. "
                   "Bright horizontal stripes are the harmonics of a bleat. MFCCs are computed from this.")
    with right:
        plot(viz.amplitude_histogram(y))
        st.caption("**Amplitude distribution:** how often each sample value occurs. A narrow peak at zero "
                   "means a mostly quiet clip; wide tails mean loud passages.")
