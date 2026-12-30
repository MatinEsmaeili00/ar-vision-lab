"""python -m arvl.evaluation reid        which feature recognises an object again
python -m arvl.evaluation ablation    how to read the features out (train videos only)
python -m arvl.evaluation sequences   full pipeline on videos with an inserted occlusion
python -m arvl.evaluation contours    settings of the active contours (train videos only, no GPU)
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
ap.add_argument("what", choices=["reid", "ablation", "sequences", "contours"])
ap.add_argument("--data", default=os.environ.get("ARVL_DAVIS", "data/datasets/DAVIS"))
ap.add_argument("--out", default="research/results")
ap.add_argument("--extractors", default="color_hist,clip,dinov2,diffusion,sam3")
ap.add_argument("--set", action="append", default=[], metavar="features.diffusion_timestep=101")
ap.add_argument("--times", default="1,101,261", help="ablation: noise levels")
ap.add_argument("--blocks", default="0,1,2", help="ablation: UNet decoder blocks")
ap.add_argument("--methods", default="")
ap.add_argument("--limit", type=int, default=0, help="only the first N sequences (quick check, not a result)")
ap.add_argument("--apply", action="store_true", help="reid: use the measured calibration in the app from now on")
ap.add_argument("--split", default="val", choices=["train", "val"], help="sequences: train is for tuning only")
ap.add_argument("--skip-late", action="store_true", help="sequences: without the cases where the tracker restarted")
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
    result = run(data, hub, names, sam_model() if "sam3" in names else None, folder)
    manifest["extractors"] = [hub.get(n).describe() for n in names]
    rows = []
    for n, r in result["extractors"].items():
        for level, v in r["val"].items():
            rows.append({"extractor": n, "covered": level, "threshold": r["threshold"], "ms_per_view": r["ms_per_view"],
                         **{k: (x["mean"] if isinstance(x, dict) else x) for k, x in v.items()},
                         "top1_low": v["top1"]["ci95"][0], "top1_high": v["top1"]["ci95"][1], "queries": v["top1"]["n"]})
    finish(folder, manifest, result, {"reid": rows, "queries": result.pop("queries")})
    print(f"{'':27}{'top-1':>18}{'same video':>12}{'AUROC':>8}{'accept':>8}{'reject':>8}{'ms':>7}{'thr':>7}")
    for r in rows:
        print(f"{r['extractor']:23}{r['covered']:>6} {r['top1']:.3f} [{r['top1_low']:.2f},{r['top1_high']:.2f}]{r['top1_same_video']:>9.3f}{r['auroc_known_unknown']:>9.3f}{r['accepted_when_known']:>8.3f}{r['rejected_when_unknown']:>8.3f}{r['ms_per_view']:>7}{r['threshold']:>7}")
    print("top-1 minus diffusion:", *result["difference_to_diffusion"].items(), sep="\n  ")
    print("on train:", result["single_on_train"], *result["ranking_on_train"][:6], sep="\n  ")
    print("lead on train:", *result["lead"]["train"], "lead on val:", *result["lead"]["val"], sep="\n  ")
    if args.apply:
        import shutil

        for f in ("calibration.json", "centers.npz"):  # into the working copy, not the running snapshot
            shutil.copy(folder / f, Path("backend/arvl/features") / f)
        print("calibration applied")
elif args.what == "ablation":
    from .ablation import run

    folder, manifest = new_run(Path(args.out), args.name or "ablation", "Reading out the features: ablation", cfg.features.model_dump(),
                               dataset="DAVIS 2017 train 480p", split="train only")
    result = run(data, hub, *(tuple(map(int, x.split(","))) for x in (args.times, args.blocks)))
    finish(folder, manifest, result, {"ablation": result["rows"]})
    by = {(r["model"], r["readout"], r["covered"]): r for r in result["rows"]}
    print(f"{'top-1 (AUROC)':50}{'readout':10}{'visible':>15}{'60% covered':>15}{'other light':>15}")
    for m, o, c in by:
        if c == 0.0:
            print(f"{m:50}{o:10}" + "".join(f"{by[m, o, x]['top1']:>8.3f} ({by[m, o, x]['auroc']:.2f})" for x in (0.0, 0.6, "light")))
elif args.what == "contours":
    from .contours import run

    folder, manifest = new_run(Path(args.out), args.name or "contour-settings", "Settings of the active contours", cfg.contour.model_dump(),
                               dataset="DAVIS 2017 train 480p", split="train only")
    result = run(data, cfg)
    finish(folder, manifest, result, {"contours": result["rows"]})
    for r in result["rows"]:
        print(f"{r['method']:12}{r['settings']:62}{r['iou']:.4f} ({r['iou_change']:+.4f})   boundary {r['boundary_f']:.4f} ({r['boundary_change']:+.4f})  {r['ms']:6.1f} ms")
else:
    from .sequences import run_davis

    folder = run_davis(data, hub, cfg, sam_model, Path(args.out), args.methods.split(",") if args.methods else None, args.limit, args.split, args.name, not args.skip_late)
print(folder)
