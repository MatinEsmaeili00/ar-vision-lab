"""SAM 3 as a live tracker.

Uses the *streaming* mode of `Sam3VideoModel` (Hugging Face transformers): detector and
memory-based tracker run together on one new frame at a time, so track IDs come from SAM 3's
own temporal memory. This is not per-frame image segmentation.

What streaming costs (documented by transformers, confirmed in its code):
  * "Hotstart" is off. In offline mode SAM 3 delays its output by 15 frames to remove false or
    duplicate tracks. A live stream cannot wait, so short false tracks can appear.

What this file adds:
  * Bounded memory. The library keeps every frame forever. The tracker only ever reads the last
    `max_object_pointers_in_encoder` (16) frames plus `max_cond_frame_num` (4) conditioning
    frames, so everything older is dropped without changing the result.
  * `add_object_at`: tap to select. A point prompt goes to the SAM 3 tracker head on the same
    backbone features, and the mask is registered as a normal tracked object.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np
import torch

from ..types import Detection, mask_box
from .base import SegmentationModel, SegmentationSession

log = logging.getLogger("arvl.sam3")

TAP_LABEL = "selected object"
TAP_ID = 1_000_000  # prompt slot of tapped objects; the text detector never sees it


def _build_model_class():
    """`Sam3VideoModel` with two small hooks. Imported lazily so tests run without transformers."""
    from transformers import Sam3VideoModel

    class LiveSam3(Sam3VideoModel):
        backbone_tokens = None

        def run_detection(self, inference_session, vision_embeds):
            # Tapped objects have no words to detect. Without any text prompt, only track.
            hidden = inference_session.prompts.pop(TAP_ID, None)
            try:
                if not inference_session.prompts:
                    return {}
                return super().run_detection(inference_session, vision_embeds)
            finally:
                if hidden is not None:
                    inference_session.prompts[TAP_ID] = hidden

        def get_vision_features_for_tracker(self, vision_embeds):
            self.backbone_tokens = vision_embeds.last_hidden_state  # reused as "sam3" feature
            return super().get_vision_features_for_tracker(vision_embeds)

    return LiveSam3


class Sam3Model(SegmentationModel):
    name = "sam3"

    def __init__(self, path: Path, image_size: int = 672, device: str = "cuda",
                 dtype=torch.bfloat16, compile: bool = True):
        self.path, self.image_size, self.device, self.dtype = Path(path), image_size, device, dtype
        self.compile = compile
        self.model = self.processor = None
        self.lock = threading.RLock()

    def load(self) -> None:
        from transformers import Sam3VideoConfig, Sam3VideoProcessor

        if not (self.path / "config.json").exists():
            raise FileNotFoundError(
                f"No converted SAM 3 checkpoint in {self.path}. Run scripts/convert_sam3.sh first."
            )
        config = Sam3VideoConfig.from_pretrained(self.path)
        if self.image_size != config.image_size:
            config.image_size = self.image_size
        self.model = (
            _build_model_class().from_pretrained(self.path, config=config, dtype=self.dtype).to(self.device).eval()
        )
        if self.compile:  # about 17% faster per frame on GB10, costs ~15 s on the first frame
            self.model.detector_model.vision_encoder.backbone.compile()
        self.processor = Sam3VideoProcessor.from_pretrained(self.path)
        log.info("SAM 3 ready: %s, input %d px, %s", self.path, self.image_size, self.dtype)

    def open_session(self) -> "Sam3Session":
        if self.model is None:
            self.load()
        return Sam3Session(self)

    def info(self) -> dict:
        return {
            "name": "SAM 3 (streaming video tracker)",
            "checkpoint": str(self.path),
            "input_size": self.image_size,
            "compiled": self.compile,
            "dtype": str(self.dtype).replace("torch.", ""),
            "parameters": sum(p.numel() for p in self.model.parameters()) if self.model else None,
            "mock": False,
        }


class Sam3Session(SegmentationSession):
    def __init__(self, owner: Sam3Model):
        self.owner = owner
        self.model, self.processor = owner.model, owner.processor
        self.frame_idx = -1
        self.size: tuple[int, int] | None = None
        self.prompts: list[str] = []
        self.detect, self.new_object, self.max_objects = 0.5, 0.6, 12
        self.last_frame: np.ndarray | None = None
        tracker = self.model.config.tracker_config
        self.keep = max(tracker.max_object_pointers_in_encoder, tracker.num_maskmem) + 1
        self.keep_cond = tracker.max_cond_frame_num
        self._new_state()

    # ---- setup -------------------------------------------------------------
    def _new_state(self) -> None:
        self.state = self.processor.init_video_session(
            inference_device=self.owner.device, dtype=self.owner.dtype
        )
        self.frame_idx = -1
        self._tokens = None

    def set_thresholds(self, detect: float, new_object: float, max_objects: int) -> None:
        self.detect, self.new_object, self.max_objects = detect, new_object, max_objects

    def set_prompts(self, prompts: list[str]) -> None:
        """Changing the words starts a new tracker state. Persistent identities live in object
        memory, not here, so they survive this."""
        if prompts == self.prompts and self.frame_idx >= 0:
            return
        self.prompts = list(prompts)
        self._new_state()
        if self.prompts:
            self.processor.add_text_prompt(self.state, self.prompts)

    # ---- frames ------------------------------------------------------------
    def step(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        if self.size is not None and self.size != (h, w):
            # The phone was rotated: the old spatial memory no longer fits.
            prompts, self.prompts = self.prompts, []
            self._new_state()
            self.set_prompts(prompts)
        self.size = (h, w)
        self.last_frame = frame
        if not self.state.prompts:
            return []  # nothing to look for yet: keep the GPU idle
        return self._run(frame)

    @torch.inference_mode()
    def _run(self, frame: np.ndarray) -> list[Detection]:
        h, w = frame.shape[:2]
        with self.owner.lock:
            m = self.model
            m.score_threshold_detection = self.detect
            m.new_det_thresh = self.new_object
            m.max_num_objects = self.max_objects
            inputs = self.processor(
                images=frame, device=self.owner.device, return_tensors="pt",
                size={"height": self.owner.image_size, "width": self.owner.image_size},
            )
            self.frame_idx += 1
            out = m(
                inference_session=self.state,
                frame=inputs.pixel_values[0].to(self.owner.dtype),
                frame_idx=self.frame_idx,
            )
            post = self.processor.postprocess_outputs(self.state, out, original_sizes=[[h, w]])
            self._tokens = m.backbone_tokens
        self._prune()

        label_of = {i: text for text, ids in post["prompt_to_obj_ids"].items() for i in ids}
        tracker_scores = out.obj_id_to_tracker_score or {}
        masks = post["masks"].cpu().numpy().astype(bool)
        dets = []
        for i, obj_id in enumerate(post["object_ids"].tolist()):
            if masks[i].sum() < 25:
                continue
            score = tracker_scores.get(obj_id, float(post["scores"][i]))
            dets.append(Detection(
                track_id=obj_id, label=label_of.get(obj_id, "object"), score=float(score),
                box=mask_box(masks[i]), mask=masks[i],
            ))
        return dets

    def _prune(self) -> None:
        """Drop state the tracker can no longer reach. See the module docstring."""
        s, oldest = self.state, self.frame_idx - self.keep
        for t in [t for t in s.processed_frames if t < self.frame_idx]:
            del s.processed_frames[t]
        for per_obj in s.output_dict_per_obj.values():
            history = per_obj["non_cond_frame_outputs"]
            for t in [t for t in history if t < oldest]:
                del history[t]
            cond = per_obj["cond_frame_outputs"]
            if len(cond) > self.keep_cond:
                # Keep the first sighting and the most recent ones.
                ordered = sorted(cond)
                for t in ordered[1 : len(ordered) - (self.keep_cond - 1)]:
                    if t < oldest:
                        del cond[t]
        for inputs in s.mask_inputs_per_obj.values():
            for t in [t for t in inputs if t < oldest]:
                del inputs[t]
        for inputs in s.point_inputs_per_obj.values():
            for t in [t for t in inputs if t < oldest]:
                del inputs[t]
        for tracked in s.frames_tracked_per_obj.values():
            for t in [t for t in tracked if t < oldest]:
                del tracked[t]
        for table in (s.obj_id_to_tracker_score_frame_wise, s.suppressed_obj_ids):
            for t in [t for t in table if t < oldest]:
                del table[t]
        for table in (s.unmatched_frame_inds, s.overlap_pair_to_frame_inds):
            for key in list(table):
                table[key] = [t for t in table[key] if t >= oldest]

    # ---- tap to select -----------------------------------------------------
    @torch.inference_mode()
    def add_object_at(self, x: float, y: float, label: str = TAP_LABEL) -> int | None:
        if self.last_frame is None:
            return None
        st, h, w = self.state, *self.last_frame.shape[:2]
        with self.owner.lock:
            st.prompts[TAP_ID] = label
            if st.cache.get_vision_features(self.frame_idx) is None:
                self._run(self.last_frame)  # nothing was tracked yet: compute features first
            obj_id = st.max_obj_id + 1
            idx = st.obj_id_to_idx(obj_id)
            size = self.owner.image_size
            st.point_inputs_per_obj[idx][self.frame_idx] = {
                "point_coords": torch.tensor([[[[x / w * size, y / h * size]]]], device=self.owner.device, dtype=self.owner.dtype),
                "point_labels": torch.ones((1, 1, 1), device=self.owner.device, dtype=torch.int32),
            }
            st.obj_with_new_inputs = [obj_id]
            out = self.model.tracker_model(
                inference_session=st, frame_idx=self.frame_idx, run_mem_encoder=True
            )
            # The bookkeeping the detector would have done for a new object:
            st.max_obj_id = obj_id
            st.obj_id_to_prompt_id[obj_id] = TAP_ID
            st.obj_id_to_score[obj_id] = float(out.object_score_logits[idx].float().sigmoid())
            st.obj_first_frame_idx[obj_id] = self.frame_idx
            st.trk_keep_alive[obj_id] = self.model.init_trk_keep_alive
        return obj_id

    def forget_track(self, track_id: int) -> None:
        with self.owner.lock:
            self.state.remove_object(track_id)

    def frame_features(self):
        """SAM 3 backbone grid of the last frame as a C x h x w tensor (left on the GPU)."""
        if self._tokens is None:
            return None
        side = int(self._tokens.shape[1] ** 0.5)
        return self._tokens[0].permute(1, 0).reshape(-1, side, side)

    def stats(self) -> dict:
        s = self.state
        return {
            "frame_idx": self.frame_idx,
            "tracked": len(s.obj_ids),
            "frames_kept": len(s.processed_frames or {}),
            "history_kept": max((len(o["non_cond_frame_outputs"]) for o in s.output_dict_per_obj.values()), default=0),
        }

    def close(self) -> None:
        self.state = None
        torch.cuda.empty_cache()
