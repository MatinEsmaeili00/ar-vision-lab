"""Convert the public SAM 3 checkpoint for the streaming tracker, and check every weight.

The official converter (huggingface/transformers, Apache-2.0) expects the key prefixes of Meta's
internal checkpoint: `sam3_model.` and `sam2_predictor.model.`. The public `sam3.pt` uses
`detector.` and `tracker.` instead, so the converter stops with a KeyError. This wrapper renames
the prefixes first, runs the official code, and refuses to finish if any weight has no place.
"""
import argparse
import importlib.util
import logging

import torch

# Present in Meta's checkpoint, but the transformers port has no layers for them: its geometry
# encoder accepts boxes only. Text prompts and clicks (tracker head) do not use them.
KNOWN_UNUSED = "detector_model.geometry_encoder.points_"

RENAME = {"detector.": "sam3_model.", "tracker.": "sam2_predictor.model."}

ap = argparse.ArgumentParser()
ap.add_argument("--tool", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--output", required=True)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("official_converter", args.tool)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def load(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    out = {}
    for key, value in sd.items():
        for old, new in RENAME.items():
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    print(f"{len(out)} tensors read")
    return out


problems = []


class Collect(logging.Handler):
    def emit(self, record):
        text = record.getMessage()
        if text.startswith("  - "):
            problems.append(text[4:])


tool.logger.addHandler(Collect())
tool.load_original_state_dict = load
tool.convert_sam3_checkpoint(checkpoint_path=args.checkpoint, output_path=args.output)
# Rotary tables are computed when the model is built, so they are not in the checkpoint.
real = [p for p in problems if "rotary_emb" not in p and "rope_embeddings" not in p]
unused = [p for p in real if KNOWN_UNUSED in p]
real = [p for p in real if KNOWN_UNUSED not in p]
print(f"\nweights without a match: {len(real)} (plus {len(unused)} known unused, {len(problems) - len(unused) - len(real)} computed tables)")
for p in real:
    print("  ", p)
raise SystemExit(1 if real else 0)
