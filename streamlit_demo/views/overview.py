import streamlit as st

from utils import config, data_loader

df = data_loader.clips()

st.title("MBELYS – GOAT Audio Classification")
st.markdown("##### Speech and Audio Processing · Final Project")

left, right = st.columns([1.35, 1], gap="large")
with left:
    st.subheader("Background")
    st.markdown("Goats call differently when they are fed, in oestrus, separated from their kid, giving birth "
                "or hurt. A system that listens to short bleats could help a farmer notice an animal that "
                "needs attention.")
    st.subheader("Problem")
    st.markdown("Given a **2-second goat audio clip**, which situation was it recorded in?")
    st.subheader("Objectives")
    st.markdown(
        "1. Turn each clip into MFCC features.\n"
        "2. Classify it into a broad state (Level 1), then into a stress context if needed (Level 2).\n"
        "3. Compare CNN and BiLSTM-attention models.\n"
        "4. Evaluate honestly, including how recordings are shared between training and test data.")
with right:
    photo = config.ASSET_DIR / "goat.jpg"
    if photo.exists():
        st.image(str(photo), width="stretch")
        st.caption("Photo: George Chernilevsky, Wikimedia Commons, CC BY-SA 4.0. Not part of the dataset.")

st.divider()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Audio clips in the dataset", "4,147", help="15 exact duplicate files are removed, leaving 4,132.")
c2.metric("Original classes", "8")
c3.metric("Level 1 classes", "3")
c4.metric("Level 2 classes (Stres)", "5")

st.subheader("Two-level classification")
st.graphviz_chart("""
digraph {
  rankdir=LR; nodesep=0.25; ranksep=0.35; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f2f5f3", color="#1f6f50", fontname="Arial", fontsize=13, margin="0.18,0.12"];
  edge [color="#5f6368", fontname="Arial", fontsize=11];
  audio [label="Audio input"]; pre [label="Preprocessing\\n22.05 kHz, 2 s"]; feat [label="Feature extraction\\nMFCC"];
  l1 [label="Level 1\\n3 classes", fillcolor="#dcebfb", color="#257de0"];
  l2 [label="Level 2\\n5 Stres classes", fillcolor="#fde6d9", color="#f47230"];
  final [label="Final prediction", fillcolor="#1f6f50", fontcolor="white"];
  audio -> pre -> feat -> l1;
  l1 -> l2 [label="if Stres"];
  l1 -> final [label="Aktivitas Normal\\nor Birahi"];
  l2 -> final;
}
""", width="stretch")
st.info("**Level 2 runs only when Level 1 predicts Stres.** Otherwise the Level 1 label is the final answer.")

st.subheader("Label structure")
cols = st.columns(3)
for col, (group, originals) in zip(cols, config.CATEGORY_MAPPING.items()):
    with col.container(border=True):
        st.markdown(f"#### {group}")
        st.caption(config.CLASS_HELP[group])
        for name in originals:
            st.markdown(f"- {name} · **{int((df.orig == name).sum()):,}** clips")
st.caption("Clip counts are after removing the 15 duplicates. Class names are the ones used in the code.")
