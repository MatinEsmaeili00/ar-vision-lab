"""python -m arvl.evaluation reid        which feature recognises an object again
python -m arvl.evaluation ablation    how to read the features out (train videos only)
python -m arvl.evaluation sequences   full pipeline on videos with an inserted occlusion
"""
import argparse
import logging
import os
from pathlib import Path

from ..config import PipelineConfig, get_settings
from ..features.registry import FeatureHub
from .davis import Davis
from .report import finish, new_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
for noisy in ("httpx", "transformers", "diffusers"):
    logging.getLogger(noisy).setLevel(logging.ERROR)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("what", choices=["reid", "ablation", "sequences"])
ap.add_argument("--data", default=os.environ.get("ARVL_DAVIS", "data/datasets/DAVIS"))
ap.add_argument("--out", default="research/results")
ap.add_argument("--extractors", default="diffusion,dinov2,clip,sam3,color_hist,hybrid")
ap.add_argument("--set", action="append", default=[], metavar="features.diffusion_timestep=101")
ap.add_argument("--methods", default="")
ap.add_argument("--limit", type=int, default=0, help="only the first N sequences (quick check, not a result)")
ap.add_argument("--name", default="")
args = ap.parse_args()

cfg = PipelineConfig()
for item in args.set:
    import json

    path, value = item.split("=", 1)
    target = cfg
    *parents, leaf = path.split(".")
    for p in parents:
        target = getattr(target, p)
    setattr(target, leaf, json.loads(value))
cfg = PipelineConfig.model_validate(cfg.model_dump())
s, data, hub = get_settings(), Davis(args.data), FeatureHub(cfg.features)


def sam_model():
    from ..segmentation.sam3 import Sam3Model

    m = Sam3Model(s.sam3_path, s.sam3_input, compile=s.sam3_compile)
    m.load()
    return m


if args.what == "reid":
    from .reid import run

    names = args.extractors.split(",")
    folder, manifest = new_run(Path(args.out), args.name or "reid", "Recognising an object again: feature comparison",
                               cfg.features.model_dump(), dataset="DAVIS 2017 trainval 480p", split="calibrated on train, tested on val")
    result = run(data, hub, names, sam_model() if "sam3" in names else None)
    manifest["extractors"] = [hub.get(n).describe() for n in names]
    rows = []
    for n, r in result["extractors"].items():
        for level, v in r["val"].items():
            rows.append({"extractor": n, "covered": level, "threshold": r["threshold"], "ms_per_view": r["ms_per_view"],
                         **{k: (x["mean"] if isinstance(x, dict) else x) for k, x in v.items()},
                         "top1_low": v["top1"]["ci95"][0], "top1_high": v["top1"]["ci95"][1], "queries": v["top1"]["n"]})
    finish(folder, manifest, result, {"reid": rows})
    print(f"{'':11}{'top-1':>18}{'same video':>12}{'AUROC':>8}{'accept':>8}{'reject':>8}{'ms':>7}{'thr':>7}")
    for r in rows:
        print(f"{r['extractor']:11}{r['covered']:>4} {r['top1']:.3f} [{r['top1_low']:.2f},{r['top1_high']:.2f}]{r['top1_same_video']:>9.3f}{r['auroc_known_unknown']:>9.3f}{r['accepted_when_known']:>8.3f}{r['rejected_when_unknown']:>8.3f}{r['ms_per_view']:>7}{r['threshold']:>7}")
    if "hybrid_weight" in result:
        print(result["hybrid_weight"])
elif args.what == "ablation":
    from .ablation import run

    folder, manifest = new_run(Path(args.out), args.name or "ablation", "Reading out the features: ablation", cfg.features.model_dump(),
                               dataset="DAVIS 2017 train 480p", split="train only")
    result = run(data, hub)
    finish(folder, manifest, result, {"ablation": result["rows"]})
    by = {(r["model"], r["readout"], r["covered"]): r for r in result["rows"]}
    print(f"{'top-1 (AUROC)':26}{'readout':10}{'visible':>16}{'60% covered':>16}")
    for m, o, c in by:
        if c == 0.0:
            a, b = by[m, o, 0.0], by[m, o, 0.6]
            print(f"{m:26}{o:10}{a['top1']:>8.3f} ({a['auroc']:.2f}){b['top1']:>9.3f} ({b['auroc']:.2f})")
else:
    from .sequences import run_davis

    folder = run_davis(data, hub, cfg, sam_model, Path(args.out), args.methods.split(",") if args.methods else None, args.limit)
print(folder)
