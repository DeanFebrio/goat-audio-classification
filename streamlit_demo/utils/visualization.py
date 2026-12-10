"""Plotly figures. Colour follows the entity: each model keeps the same colour on every chart."""
import librosa
import numpy as np
import plotly.graph_objects as go

from utils import preprocessing as pre

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b9bfc4"
INK, MUTED, GRID = "#191919", "#5f6368", "#e6e8ea"
MODEL_COLORS = {"Original CNN (model_00)": BLUE, "Revised VGG CNN": ORANGE, "Revised Compact CNN": AQUA}
SEQUENTIAL = [[0, "#f3f8fe"], [0.35, "#a9cdf3"], [0.7, "#4a93e4"], [1, "#0d3f7a"]]


def _style(fig, height, title=None, legend=False):
    fig.update_layout(
        height=height, template="plotly_white", showlegend=legend,
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        font=dict(size=15, color=INK),
        title=dict(text=title, font=dict(size=17), x=0, xanchor="left") if title else None,
        legend=dict(orientation="h", y=-0.22, x=0),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def waveform(y):
    t = np.arange(len(y)) / pre.SR
    fig = go.Figure(go.Scatter(x=t, y=y, mode="lines", line=dict(color=BLUE, width=1),
                               hovertemplate="%{x:.2f} s<br>amplitude %{y:.3f}<extra></extra>"))
    if len(y) < pre.N_SAMPLES:
        fig.add_vrect(x0=len(y) / pre.SR, x1=pre.CLIP_SECONDS, fillcolor=GRAY, opacity=0.3, line_width=0,
                      annotation_text="zero padding", annotation_position="top left")
    elif len(y) > pre.N_SAMPLES:
        fig.add_vrect(x0=pre.CLIP_SECONDS, x1=len(y) / pre.SR, fillcolor=ORANGE, opacity=0.2, line_width=0,
                      annotation_text="cut off", annotation_position="top left")
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title="amplitude")
    return _style(fig, 260, "Waveform")


def amplitude_histogram(y):
    counts, edges = np.histogram(y, bins=61)
    fig = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=counts, marker_color=BLUE,
                           hovertemplate="amplitude %{x:.3f}<br>%{y} samples<extra></extra>"))
    fig.update_layout(bargap=0.08)
    fig.update_xaxes(title="amplitude")
    fig.update_yaxes(title="samples (log scale)", type="log")
    return _style(fig, 300, "Amplitude distribution")


def _heatmap(z, title, y_title, y=None, colorbar="", height=320):
    t = np.arange(z.shape[1]) * pre.HOP_LENGTH / pre.SR
    fig = go.Figure(go.Heatmap(z=z, x=t, y=y, colorscale="Viridis", colorbar=dict(title=colorbar, thickness=12)))
    fig.update_xaxes(title="time (s)")
    fig.update_yaxes(title=y_title)
    return _style(fig, height, title)


def log_mel(y):
    z = pre.log_mel(y)
    freqs = librosa.mel_frequencies(n_mels=pre.N_MELS, fmax=pre.SR / 2)
    fig = _heatmap(z, "Log-mel spectrogram (128 mel bands)", "frequency (Hz, mel spacing)", colorbar="dB")
    ticks = [0, 500, 1000, 2000, 4000, 8000]
    fig.update_yaxes(tickvals=[int(np.argmin(np.abs(freqs - f))) for f in ticks], ticktext=[str(f) for f in ticks])
    return fig


def mfcc(matrix, title="MFCC (40 coefficients × 87 frames)"):
    return _heatmap(matrix, title, "coefficient", colorbar="")


def probability_bars(classes, prob, predicted, truth=None):
    """One bar per class. The predicted class is highlighted; the true class is named in its label."""
    labels = [f"{c}  (true)" if c == truth else c for c in classes]
    fig = go.Figure(go.Bar(
        x=prob, y=labels, orientation="h",
        marker_color=[BLUE if c == predicted else GRAY for c in classes],
        text=[f"{p:.1%}" for p in prob], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.25], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1])
    fig.update_yaxes(autorange="reversed")
    return _style(fig, 80 + 48 * len(classes))


def grouped_bars(table, x, y, series, colors, title, percent=False, height=380):
    """table: long-format DataFrame; one bar group per x value, one bar per series."""
    fig = go.Figure()
    for name, color in colors.items():
        part = table[table[series] == name]
        if part.empty:
            continue
        values = part[y]
        fig.add_bar(name=name, x=part[x], y=values, marker_color=color,
                    text=[f"{v:.1%}" if percent else f"{v:.2f}" for v in values],
                    textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%" if percent else ".1f")
    return _style(fig, height, title, legend=True)


def confusion_matrix(cm, classes, normalise=True):
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    text = [[f"{share[i, j]:.0%}<br>({cm[i, j]})" if normalise else str(cm[i, j])
             for j in range(len(classes))] for i in range(len(classes))]
    short = [c.replace("Presence of unknown visitors", "Unknown visitors") for c in classes]
    fig = go.Figure(go.Heatmap(z=share, x=short, y=short, colorscale=SEQUENTIAL, zmin=0, zmax=1,
                               text=text, texttemplate="%{text}", showscale=False, xgap=2, ygap=2,
                               hovertemplate="true %{y}<br>predicted %{x}<br>%{text}<extra></extra>"))
    fig.update_xaxes(title="predicted", side="bottom", tickangle=-30 if len(classes) > 3 else 0)
    fig.update_yaxes(title="true", autorange="reversed")
    return _style(fig, 170 + 62 * len(classes))


def training_curves(hist, key, title):
    fig = go.Figure()
    epochs = list(range(1, len(hist[key]) + 1))
    fig.add_scatter(x=epochs, y=hist[key], name="training", line=dict(color=BLUE, width=2))
    fig.add_scatter(x=epochs, y=hist["val_" + key], name="validation", line=dict(color=ORANGE, width=2))
    fig.update_xaxes(title="epoch")
    return _style(fig, 320, title, legend=True)
