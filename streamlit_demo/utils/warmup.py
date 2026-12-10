"""Do the slow work once at start-up, so nothing stalls in the middle of a presentation."""
import numpy as np
import streamlit as st

from utils import config, data_loader, inference, preprocessing


@st.cache_resource(show_spinner="Starting the demo: loading audio libraries and models. "
                                "This takes a minute or so, only the first time...")
def warm_up():
    stack = preprocessing.mfcc_stack(np.zeros(preprocessing.N_SAMPLES, dtype=np.float32))
    try:
        for level in ("L1", "L2"):
            inference.predict_level(data_loader.get_run(config.PIPELINES["selected"][level]), stack)
    except Exception:
        pass  # the Model Demo page reports the problem with details
    return True
