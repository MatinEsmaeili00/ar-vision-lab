"""Figures and tables for docs/EXPERIMENTS.md, made only from the files in research/results.

    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:/repo -w /repo ar-vision-lab:latest python scripts/plot_results.py

Uses the newest finished run of each kind. Writes docs/media/*.svg and fills the tables between the
"table" markers in docs/EXPERIMENTS.md, so that no number is copied by hand.
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

sys.path.insert(0, "backend")
from arvl.evaluation.metrics import bootstrap  # noqa: E402

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIFFUSION, CHOSEN, REST = "#f47230", "#257de0", "#9a9a9a"  # the question, what the app uses, context
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "svg.fonttype": "none", "svg.hashsalt": "arvl", "figure.facecolor": "white"})
NAMES = {"color_hist": "Color", "clip": "CLIP", "dinov2": "DINOv2", "diffusion": "Diffusion", "sam3": "SAM 3", "combined": "Color + CLIP + DINOv2",
         "combined with diffusion": "All four", "diffusion+dinov2": "Diffusion + DINOv2", "sam3+contour": "SAM 3 + contour",
         "combined+contour": "Combined + contour", "sam3+kass": "Kass", "sam3+gac": "Geodesic", "sam3+morph_gac": "Morphological geodesic", "sam3+chan_vese": "Chan-Vese"}
OUT, tables = Path("docs/media"), {}


def newest(kind: str) -> dict | None:
    for folder in sorted(Path("research/results").glob(f"*-{kind}"), reverse=True):
        if not (folder / "manifest.json").exists():
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["status"] == "done":
            return json.loads((folder / "result.json").read_text()) | {"folder": folder.name}
    print("no finished run:", kind)


def color(name: str) -> str:
    return CHOSEN if name == "combined" else DIFFUSION if name == "diffusion" else REST


def panels(names, columns, value, title, note, file, label=lambda n: NAMES.get(n, n), paint=color):
    """One row per method, one panel per question: a dot with its 95 % interval, and the number."""
    fig, axes = plt.subplots(1, len(columns), figsize=(2.6 * len(columns) + 1.9, 0.36 * len(names) + 1.35), sharey=True, layout="constrained")
    for ax, (head, key) in zip(axes if len(columns) > 1 else [axes], columns):
        for y, n in enumerate(names):
            v = value(n, key)
            if v is None:
                continue
            ax.plot(v["ci95"], [y, y], color=paint(n), lw=2, solid_capstyle="round", alpha=0.45)
            ax.plot(v["mean"], y, "o", ms=8, color=paint(n), mec="white", mew=1.5, clip_on=False, zorder=5)
            ax.text(1.03, y, f"{v['mean']:.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color=INK)
        ax.set_title(head, fontsize=10, loc="left", color=INK)
        ax.set_xlim(0, 1), ax.set_xticks([0, 0.5, 1]), ax.set_yticks(range(len(names)), [label(n) for n in names])
        ax.grid(axis="x", color=GRID, lw=0.8), ax.set_axisbelow(True), ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    (axes[0] if len(columns) > 1 else axes).invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.supxlabel(note, x=0.01, ha="left", fontsize=8.5, color=SOFT)
    fig.savefig(OUT / file, metadata={"Date": None})
    plt.close(fig)


def table(key, folder, head, rows):
    tables[key] = (f"| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows) + "\n" + (f"\nRun: [`{folder}`](../research/results/{folder}/)\n" if folder else ""))


def cell(v, digits=2):
    if v is None:
        return "–"
    if v["ci95"][0] == v["ci95"][1]:  # nothing varies between the videos, so there is no honest interval
        return f"{round(v['mean'] * v['n'])} of {v['n']}"
    return f"{v['mean']:.{digits}f} ({v['ci95'][0]:.{digits}f}–{v['ci95'][1]:.{digits}f})"


def paired(folder: str, a: str, b: str, kind: str, good: str) -> str:
    """How much more often `a` gives the outcome `good` than `b`, on the same objects."""
    rows = defaultdict(dict)
    for r in csv.DictReader(open(Path("research/results") / folder / "recovery.csv")):
        if r["kind"] == kind:
            rows[r["group"], r["sequence"], r["object"]][r["method"]] = float(r["outcome"] == good)
    groups = defaultdict(list)
    for (g, *_), v in rows.items():
        groups[g].append(v[a] - v[b])
    mean, lo, hi = bootstrap(groups)
    return "the same" if lo == hi == 0 else f"{mean:+.2f} ({lo:+.2f} to {hi:+.2f})"


OUT.mkdir(parents=True, exist_ok=True)
if r := newest("reid"):
    e = r["extractors"]
    order = sorted(e, key=lambda n: -e[n]["val"]["all"]["top1"]["mean"])
    panels(order, [("Fully visible", "0.0"), ("60 % covered", "0.6"), ("Other light", "light")], lambda n, k: e[n]["val"][k]["top1"],
           "Right object ranked first", "Share of questions, 30 validation videos of DAVIS 2017. Lines: 95 % interval over videos.", "features.svg")
    table("features", r["folder"], ["Feature", "All", "Visible", "30 % covered", "60 % covered", "Other light", "AUROC known/new", "ms per view", "minus diffusion"],
          [[NAMES.get(n, n), cell(e[n]["val"]["all"]["top1"]), *(f"{e[n]['val'][k]['top1']['mean']:.2f}" for k in ("0.0", "0.3", "0.6", "light")),
            f"{e[n]['val']['all']['auroc_known_unknown']:.2f}", f"{e[n]['ms_per_view']:.0f}" if e[n]["ms_per_view"] >= 1 else e[n]["ms_per_view"],
            (lambda d: "–" if d is None else f"{d['top1']:+.2f} ({d['ci95'][0]:+.2f} to {d['ci95'][1]:+.2f})")(r["difference_to_diffusion"].get(n))] for n in order])
if r := newest("ablation-settings"):
    rows = {(x["model"], x["readout"], str(x["covered"])): x for x in r["rows"]}
    models = list(dict.fromkeys(m for m, o, _ in rows if o == "parts" and (m, "mean", "0.0") in rows))
    table("readout", r["folder"], ["Feature", "Visible: average", "Visible: parts", "60 % covered: average", "60 % covered: parts", "Other light: average", "Other light: parts"],
          [[m, *(f"{rows[m, o, c]['top1']:.2f}" for c in ("0.0", "0.6", "light") for o in ("mean", "parts"))] for m in models])
if r := newest("sequences"):
    m = r["methods"]
    shown = [n for n in m if "contour" not in n]  # contours change the masks, not the identity
    panels(shown, [("Kept after 3 s\n(more is better)", "recovered"), ("New taken for old, 3 s\n(less is better)", "false_recovery_of_new_objects"),
                   ("Kept, 10 min + restart\n(more is better)", "recovered_late"), ("New taken for old, 10 min\n(less is better)", "false_recovery_late")], lambda n, k: None if n == "sam3" and k.endswith("late") else m[n][k],
           "Identity after an occlusion", "DAVIS 2017 validation videos with an inserted cover. Lines: 95 % interval over videos.", "pipeline.svg")
    table("pipeline", r["folder"], ["Method", "Kept", "Wrong identity", "New identity", "Undecided", "New taken for old", "Kept, 10 min + restart", "New taken for old, 10 min", "Frames named", "IDF1", "ID switches"],
          [[NAMES.get(n, n), cell(v["recovered"]), *(f"{v[k]['mean']:.2f}" for k in ("wrong_identity", "new_identity", "undecided")), cell(v["false_recovery_of_new_objects"]),
            *(["by definition 0"] * 2 if n == "sam3" else [cell(v["recovered_late"]), cell(v["false_recovery_late"])]), f"{v['frames_with_identity']:.2f}", f"{v['idf1']:.2f}", v["id_switches"]] for n, v in m.items() if "contour" not in n])
    f = r["folder"]
    table("paired", f, ["Difference", "Kept, 3 s", "New taken for old, 3 s", "Kept, 10 min + restart", "New taken for old, 10 min"],
          [[f"{NAMES[a]} minus {NAMES[b]}", *(paired(f, a, b, *q) for q in (("return", "recovered"), ("replaced", "false_recovery"), ("return-late", "recovered"), ("replaced-late", "false_recovery")))]
           for a, b in (("combined", "sam3"), ("combined", "diffusion"), ("combined", "clip"), ("combined", "color_hist"), ("diffusion+dinov2", "dinov2"), ("diffusion", "dinov2"))])
if r := newest("contours"):
    table("contours", r["folder"], ["Method", "IoU", "Dice", "Boundary F", "Extra jitter", "ms per frame"],
          [["SAM 3 alone" if n == "sam3" else NAMES[n], cell(v["iou"], 3), *(f"{v[k]['mean']:.3f}" for k in ("dice", "boundary_f", "jitter")), v["ms_contour_median"]] for n, v in r["methods"].items()])
tuning = {p.name.split("doubt-")[1]: json.loads((p / "result.json").read_text())["methods"] for p in sorted(Path("research/results").glob("*-tuning-doubt-*")) if (p / "result.json").exists()}
if tuning:
    rows = [["SAM 3 alone", next(t["sam3"] for t in tuning.values() if "sam3" in t)]] if any("sam3" in t for t in tuning.values()) else []
    rows += [[d, tuning[d]["combined"]] for d in sorted(tuning, key=float)]
    table("doubt", "", ["Trust", "Kept", "Wrong identity", "New taken for old", "IDF1"],
          [[d, cell(v["recovered"]), f"{v['wrong_identity']['mean']:.2f}", cell(v["false_recovery_of_new_objects"]), f"{v['idf1']:.3f}"] for d, v in rows])
doc = Path("docs/EXPERIMENTS.md")
text = doc.read_text()
for key, body in tables.items():
    text, n = re.subn(rf"(<!-- table: {key} -->\n).*?(<!-- end -->)", lambda m: m[1] + body + m[2], text, flags=re.S)
    print(f"{key}: {'written' if n else 'NO MARKER'}")
doc.write_text(text)
