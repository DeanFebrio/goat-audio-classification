import pandas as pd
import streamlit as st

from utils import config, data_loader, ui

df = data_loader.clips()

st.title("Dataset Explorer")
st.markdown("Real clips from the dataset. Pick one, listen, and look at what the model receives.")

row = ui.sample_picker()
if row is not None:
    audio = ui.load_clip_or_stop(row)
    st.audio(str(data_loader.audio_path(row.rel_path)))
    ui.clip_facts(row, audio)
    ui.audio_visuals(audio["y"])

st.divider()
with st.expander("Split sizes and class balance"):
    for scheme, title in config.SCHEMES.items():
        st.markdown(f"**{title}**")
        table = pd.crosstab(df.orig, df[scheme], margins=True, margins_name="Total")
        st.dataframe(table.reindex(columns=["train", "val", "test", "Total"]).rename(columns=config.SPLIT_LABELS),
                     width="stretch")
    st.markdown(
        "**About the official split:** judging by file names, 630 of its 837 test clips (75%) come from "
        "recordings that also have clips in training. This is a *possible* source of optimistic scores. "
        "It is inferred from file names, so it is not confirmed data leakage. The recording-level split "
        "keeps all clips of one recording id in the same subset. It does not guarantee that different "
        "recordings come from different goats.")
