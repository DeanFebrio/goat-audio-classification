"""Smoke and behaviour tests.  Run from the project folder:  python streamlit_demo/scripts/test_app.py"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

import soundfile as sf
from streamlit.testing.v1 import AppTest

from utils import config, data_loader, inference, model_loader

failures = []


def check(name, condition, detail=""):
    print(("PASS " if condition else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not condition:
        failures.append(name)


def open_page(page=None):
    at = AppTest.from_file(str(APP / "app.py"), default_timeout=300).run()
    if page:
        at.switch_page(f"views/{page}.py").run()
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def clean(at):
    return not at.exception, "; ".join(str(e.value)[:300] for e in at.exception)


# ---------- every page loads ----------
for page in ("overview", "explorer", "demo", "performance", "analysis", "methodology"):
    at = open_page(page)
    check(f"page {page} renders without exception", *clean(at))

# ---------- dataset ----------
df = data_loader.clips()
check("4132 clips indexed", len(df) == 4132)
check("every indexed file exists", all(data_loader.audio_path(p).is_file() for p in df.rel_path))
check("labels match the dataset folder names", (df.rel_path.str.split("/").str[1] == df.orig).all())
check("level 1 labels follow the mapping", (df.orig.map(config.ORIG_TO_L1) == df.l1).all())
bad = 0
for p in df.rel_path.sample(40, random_state=1):
    try:
        sf.info(str(data_loader.audio_path(p)))
        data_loader.read_clip(p)
    except Exception:
        bad += 1
check("40 random clips load", bad == 0)

# ---------- explorer filters ----------
at = open_page("explorer")
for scheme in ("recording", "official"):
    for subset in ("train", "val", "test"):
        at.selectbox(key="pick_scheme").set_value(scheme)
        at.selectbox(key="pick_subset").set_value(subset)
        at.run()
        ok, err = clean(at)
        check(f"explorer {scheme}/{subset}", ok, err)
at.selectbox(key="pick_level").set_value("L2").run()
at.selectbox(key="pick_class").set_value("Social isolation").run()
ok, err = clean(at)
chosen = at.selectbox(key="pick_clip").value
check("explorer level 2 class filter", ok and "/Social isolation/" in chosen, err or chosen)
button(at, "Random clip").click().run()
check("random clip button", clean(at)[0] and "/Social isolation/" in at.selectbox(key="pick_clip").value)

# ---------- real inference, one per path ----------
sel = config.PIPELINES["selected"]
l1_run, l2_run = model_loader.load_run(sel["L1"]), model_loader.load_run(sel["L2"])
for example, wants_l2 in (("Stops at Level 1", False), ("Goes to Level 2", True), ("A mistake", None)):
    at = open_page("demo")
    button(at, example).click().run()
    button(at, "Run Classification").click().run()
    ok, err = clean(at)
    stored = at.session_state["result"] if "result" in at.session_state else None
    check(f"demo '{example}' runs", ok and stored is not None, err)
    if stored:
        (clip, _), result, seconds = stored
        row = df[df.rel_path == clip].iloc[0]
        direct = inference.predict_clip(data_loader.audio_path(clip), l1_run, l2_run)
        print(f"     {row.filename}: truth {row.l1} / {row.orig} -> L1 {result['level1']['label']} "
              f"({result['level1']['confidence']:.3f}), L2 "
              f"{result['level2']['label'] if result['level2'] else 'not run'}  [{seconds:.2f}s]")
        check("  same answer as direct inference", direct["final"] == result["final"])
        check("  probabilities sum to 1", abs(float(result["level1"]["prob"].sum()) - 1) < 1e-4)
        if wants_l2 is not None:
            check("  level 2 executed exactly when expected", (result["level2"] is not None) == wants_l2)
        saved = data_loader.task_view("selected", "E2E", "test")[0].set_index("rel_path").predicted[clip]
        check("  matches saved prediction", saved == result["final"], f"{saved} vs {result['final']}")

# ---------- all four models on one clip ----------
at = open_page("demo")
button(at, "Goes to Level 2").click().run()
button(at, "Run Classification").click().run()
at.toggle[0].set_value(True).run()
ok, err = clean(at)
table = at.dataframe[-1].value
available = {key: not any(model_loader.missing_files(pipe[level]) for level in ("L1", "L2"))
             for key, pipe in config.PIPELINES.items()}
check("comparison reports missing checkpoints", ok and len(table) == len(available) and
      table["final label"].str.startswith("unavailable:").tolist() == [not ready for ready in available.values()], err)
for key, ready in available.items():
    at.selectbox[0].set_value(key).run()
    if ready:
        button(at, "Run Classification").click().run()
        check(f"demo with model '{key}'", *clean(at))
    else:
        check(f"demo reports missing checkpoints for '{key}'", clean(at)[0] and
              any("Missing checkpoint file(s)" in error.value for error in at.error))

# ---------- training-clip warning ----------
at = open_page("demo")
at.selectbox(key="pick_subset").set_value("train").run()
check("warns when the clip was used for training", any("training data" in w.value for w in at.warning))

# ---------- dashboard numbers ----------
res = data_loader.official_results().set_index(["level", "arch"])
for (level, arch), acc, f1 in [(("L1", "model00_cnn"), .851, .850), (("L1", "vgg_cnn"), .815, .818),
                               (("L1", "compact_cnn"), .802, .803), (("L2", "model00_cnn"), .880, .870),
                               (("L2", "vgg_cnn"), .675, .508), (("L2", "compact_cnn"), .855, .860)]:
    r = res.loc[(level, arch)]
    check(f"official {level} {arch}", abs(r.accuracy - acc) < .001 and abs(r.macro_f1 - f1) < .001)
rows, classes, _ = data_loader.task_view("selected", "E2E", "test")
s = data_loader.score(rows, classes)
check("end-to-end 71.0% / 0.651 (recording split)", abs(s["accuracy"] - .710) < .001 and abs(s["macro_f1"] - .651) < .001)

at = open_page("performance")
for radio in at.radio:
    radio.set_value(radio.options and radio.value).run()
check("dashboard interactions", *clean(at))

# ---------- analysis page ----------
at = open_page("analysis")
for key in config.PIPELINES:
    for task in ("L1", "L2", "E2E"):
        at.selectbox[0].set_value(key)
        at.selectbox[2].set_value(task)
        at.run()
        check(f"analysis {key}/{task}", *clean(at))
at.radio[0].set_value("Incorrect").run()
check("analysis incorrect filter", *clean(at))

# ---------- missing checkpoint is reported, not faked ----------
try:
    model_loader.load_run("L1_does_not_exist_n1_s42")
    check("missing checkpoint raises", False)
except FileNotFoundError:
    check("missing checkpoint raises", True)

print("\n" + ("ALL TESTS PASSED" if not failures else f"{len(failures)} FAILED: {failures}"))
sys.exit(1 if failures else 0)
