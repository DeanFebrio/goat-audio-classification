"""Load a trained run: .keras checkpoint, metadata and training-set normaliser. No training happens here."""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from utils import config, preprocessing

_layer_class = None


def _attention_layer():
    """The custom layer of the notebook, needed to deserialise the BiLSTM checkpoints."""
    global _layer_class
    if _layer_class is not None:
        return _layer_class
    import keras
    from keras import layers

    @keras.utils.register_keras_serializable(package="goat")
    class AttentionLayer(layers.Layer):
        def build(self, input_shape):
            self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                     initializer="random_normal", trainable=True)
            self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                     initializer="zeros", trainable=True)
            super().build(input_shape)

        def call(self, inputs):
            ops = keras.ops
            e = ops.tanh(ops.tensordot(inputs, self.W, axes=1) + self.b)
            alpha = ops.expand_dims(ops.softmax(ops.squeeze(e, axis=-1), axis=-1), axis=-1)
            return ops.sum(inputs * alpha, axis=1)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], input_shape[2])

    _layer_class = AttentionLayer
    return _layer_class


def run_files(run_id):
    return {"model": config.MODEL_DIR / f"{run_id}.keras",
            "meta": config.ARTIFACT_DIR / f"{run_id}.json",
            "norm": config.ARTIFACT_DIR / f"{run_id}_norm.npz"}


def missing_files(run_id):
    files = run_files(run_id)
    needed = [files["model"], files["meta"]]
    if "_n1_" in run_id:
        needed.append(files["norm"])
    return [str(p) for p in needed if not p.exists()]


def load_run(run_id):
    """Return {'model', 'norm', 'meta'}; raises FileNotFoundError with the missing paths."""
    missing = missing_files(run_id)
    if missing:
        raise FileNotFoundError("Missing checkpoint file(s): " + ", ".join(missing))
    import keras

    files = run_files(run_id)
    meta = json.loads(files["meta"].read_text(encoding="utf-8"))
    if meta["preprocess"] != preprocessing.PREPROCESS:
        raise ValueError(f"{run_id} was trained with different preprocessing settings: {meta['preprocess']}")
    norm = None
    if meta["normalize"]:
        z = np.load(files["norm"])
        norm = (z["mean"][0], z["std"][0])  # (coefficients, 1), broadcasts over frames
    model = keras.models.load_model(files["model"], custom_objects={"AttentionLayer": _attention_layer()},
                                    compile=False)
    if model.output_shape[-1] != len(meta["classes"]):
        raise ValueError(f"{run_id}: model has {model.output_shape[-1]} outputs but {len(meta['classes'])} classes")
    return {"model": model, "norm": norm, "meta": meta}
