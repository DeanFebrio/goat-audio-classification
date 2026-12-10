"""MBELYS goat audio classification: classroom demo.  Run:  streamlit run streamlit_demo/app.py"""
import streamlit as st

from utils import config, warmup

st.set_page_config(page_title="MBELYS · Goat Audio Classification", page_icon="🐐", layout="wide")

# keep the chosen sample when switching pages
for key in [k for k in st.session_state if k.startswith("pick_")]:
    st.session_state[key] = st.session_state[key]

required = [config.APP_DATA / "clips.csv", config.APP_DATA / "predictions.npz", config.DATA_ROOT]
missing = [str(p) for p in required if not p.exists()]
if missing:
    st.error("Required files are missing:\n\n" + "\n".join(f"- `{m}`" for m in missing) +
             "\n\nSee streamlit_demo/README.md (run `python streamlit_demo/scripts/build_data.py`).")
    st.stop()

warmup.warm_up()

page = st.navigation([
    st.Page("views/overview.py", title="Project Overview", icon=":material/home:", default=True),
    st.Page("views/explorer.py", title="Dataset Explorer", icon=":material/library_music:"),
    st.Page("views/demo.py", title="Model Demo", icon=":material/play_circle:"),
    st.Page("views/performance.py", title="Performance Dashboard", icon=":material/bar_chart:"),
    st.Page("views/analysis.py", title="Prediction Analysis", icon=":material/troubleshoot:"),
    st.Page("views/methodology.py", title="Methodology", icon=":material/account_tree:"),
])
st.sidebar.markdown("**MBELYS**  \nGoat Audio Classification")
st.sidebar.caption("Speech and Audio Processing")
page.run()
