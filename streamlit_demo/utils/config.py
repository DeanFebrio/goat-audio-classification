"""Paths, labels and model registry. Labels are copied from GOAT_Audio_Classification_REVISED.ipynb."""
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = APP_DIR.parent
DATA_ROOT = Path(os.environ.get("GOAT_DATA_ROOT", PROJECT_DIR / "goat_bleatings"))
RUN_DIR = PROJECT_DIR / "revised_outputs"
MODEL_DIR = RUN_DIR / "models"
ARTIFACT_DIR = RUN_DIR / "artifacts"
RESULT_DIR = RUN_DIR / "results"
APP_DATA = APP_DIR / "data"
ASSET_DIR = APP_DIR / "assets"

SEED = 42

L1_CLASSES = ["Aktivitas Normal", "Birahi", "Stres"]
STRES_CLASSES = ["Injury or death", "Mother-kid separation", "Parturition",
                 "Presence of unknown visitors", "Social isolation"]
CATEGORY_MAPPING = {
    "Aktivitas Normal": ["Feed distribution", "Mother-kid reunion"],
    "Birahi": ["Heat"],
    "Stres": STRES_CLASSES,
}
ORIG_TO_L1 = {orig: group for group, origs in CATEGORY_MAPPING.items() for orig in origs}
# labels of the end-to-end (Level 1 -> Level 2) output
PIPELINE_CLASSES = ["Aktivitas Normal", "Birahi"] + STRES_CLASSES

CLASS_HELP = {
    "Aktivitas Normal": "Normal activity: feed distribution and mother-kid reunion",
    "Birahi": "Oestrus (the 'Heat' folder)",
    "Stres": "Stress contexts, split further by Level 2",
}

SPLIT_LABELS = {"train": "Training", "val": "Validation", "test": "Testing"}
SCHEMES = {
    "recording": "Recording-level split (used by the demo checkpoints)",
    "official": "Official folder split (reference experiment)",
}

# Run IDs identify the saved predictions and their matching live checkpoints.
PIPELINES = {
    "selected": {
        "name": "Selected pipeline: Compact CNN (L1) + BiLSTM-attention (L2)",
        "short": "Selected (Compact + BiLSTM)",
        "L1": "L1_compact_cnn_mfcc_n1_cw0_lr0.001_s42",
        "L2": "L2_bilstm_att_mfcc_n1_cw0_lr0.0001_s42",
        "note": "Chosen by validation macro-F1 in the notebook. The demo uses a retrained Compact CNN with the "
                "same settings and split, alongside the original BiLSTM checkpoint.",
    },
    "compact": {
        "name": "Compact CNN (both levels)",
        "short": "Compact CNN",
        "L1": "L1_compact_cnn_mfcc_n1_cw0_lr0.001_s42",
        "L2": "L2_compact_cnn_mfcc_n1_cw0_lr0.001_s42",
        "note": "Same configuration as the Compact CNN of the official-split experiment, "
                "but trained on the recording-level split.",
    },
    "vgg": {
        "name": "VGG-style CNN (both levels)",
        "short": "VGG CNN",
        "L1": "L1_vgg_cnn_mfcc_n1_cw0_lr0.0001_s42",
        "L2": "L2_vgg_cnn_mfcc_n1_cw0_lr0.0001_s42",
        "note": "Same configuration as the revised VGG CNN of the official-split experiment, "
                "but trained on the recording-level split.",
    },
    "bilstm": {
        "name": "BiLSTM-attention (both levels)",
        "short": "BiLSTM-attention",
        "L1": "L1_bilstm_att_mfcc_n1_cw0_lr0.0001_s42",
        "L2": "L2_bilstm_att_mfcc_n1_cw0_lr0.0001_s42",
        "note": "Normalised MFCC input.",
    },
}
