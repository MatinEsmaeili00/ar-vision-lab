"""Persistent identity: what happens around an occlusion.

SAM 3 gives each track a temporary `track_id`. This module owns the *persistent* identity and
decides, with stored features, whether something that appears is an object seen before.

    before      visible object      -> store good looks at it
    during      nothing to see      -> keep memory untouched, note the time, predict the place
    after       new track appears   -> compare with memory, vote over several frames
    recovery    clear winner        -> give the old identity back; otherwise say "uncertain"

A missing detection is not called an occlusion unless there is a reason to: leaving the frame,
being covered by another object, and simply not being detected are different states.
"""
from __future__ import annotations

import logging
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import PipelineConfig
from ..features.base import make_crop
from ..features import calibration
from ..features.registry import FeatureHub
from ..memory.store import MemoryStore
from ..tracking.motion import BoxKalman
from ..types import Detection

log = logging.getLogger("arvl.identity")


class State(str, Enum):
    VISIBLE = "visible"
    PARTIAL = "partially_occluded"
    POTENTIAL = "potentially_occluded"  # just went missing, reason not clear yet
    OCCLUDED = "fully_occluded"  # something covered it, or it vanished in mid-view: not observed
    OUT_OF_VIEW = "out_of_view"
    NEW = "new"  # tracked, nothing in memory looks like it
    CANDIDATE = "reappearance_candidate"
    RECOVERED = "recovered"
    LOST = "lost"
    UNCERTAIN = "identity_uncertain"


WHOLE = 0.88  # below this visible share a view is not used to learn looks or motion
DOUBT = 1.0  # this many standard deviations below the border, a track is no longer believed

SEEN = {State.VISIBLE, State.PARTIAL, State.RECOVERED}


@dataclass
class Live:
    """Short-term memory of one persistent object in the running session."""

    oid: str
    label: str
    name: str
    track_id: int | None = None
    state: State = State.VISIBLE
    since: float = 0.0
    last_seen: float = 0.0
    last_box: tuple = (0, 0, 0, 0)
    last_mask: np.ndarray | None = None
    sizes: deque = field(default_factory=lambda: deque(maxlen=30))  # (area, box width, box height)
    missing: int = 0
    reason: str = ""
    kalman: BoxKalman | None = None
    last_ref: float = -1e9
    similarity: float | None = None
    recoveries: int = 0
    switches: int = 0
    pending_frames: int = 0
    returned: float | None = None  # when the track came back after a gap
    saved: float = -1e9
    unsaved: int = 0


@dataclass
class Candidate:
    """A track without a persistent identity yet."""

    track_id: int
    label: str
    born: float
    votes: deque = field(default_factory=lambda: deque(maxlen=30))
    looks: list = field(default_factory=list)
    frames: int = 0
    state: State = State.NEW
    best: list = field(default_factory=list)


class IdentityManager:
    def __init__(self, cfg: PipelineConfig, hub: FeatureHub, store: MemoryStore, session: str = "",
                 namespace: set[str] | None = None):
        self.cfg, self.hub, self.store, self.session = cfg, hub, store, session
        self.live: dict[str, Live] = {}
        self.candidates: dict[int, Candidate] = {}
        self.owner: dict[int, str] = {}  # track_id -> persistent id
        self.timing: dict[str, float] = {}
        self.namespace = namespace  # limit matching to these objects (experiments)
        self._relate_at = 0.0

    # ---- settings ----------------------------------------------------------
    @property
    def deciding(self) -> list[str]:
        """The features that decide. The others are only computed for inspection."""
        f = self.cfg.features
        return list(dict.fromkeys(f.combine)) if f.primary == "combined" else [f.primary]

    @property
    def border(self) -> float:
        return calibration.from_score(self.cfg.recovery.threshold)

    def names(self) -> list[str]:
        return list(dict.fromkeys([*self.deciding, *self.cfg.features.compare]))

    # ---- main step ---------------------------------------------------------
    def update(self, frame: np.ndarray, dets: list[Detection], t: float, frame_grid=None) -> list[dict]:
        self.timing = {}
        h, w = frame.shape[:2]
        by_track = {d.track_id: d for d in dets}

        for tid, oid in list(self.owner.items()):
            obj = self.live.get(oid)
            if obj is None:
                del self.owner[tid]
            elif tid in by_track:
                self._seen(obj, by_track[tid], dets, frame, t, frame_grid)
            elif obj.track_id == tid:
                self._missing(obj, dets, t, (h, w))

        for obj in self.live.values():  # remembered, but no track points at it any more
            if obj.track_id is None and obj.state != State.LOST and t - obj.last_seen > self.cfg.recovery.lost_after_s:
                self._set(obj, State.LOST, t, "not seen for a long time")

        fresh = [d for d in dets if d.track_id not in self.owner]
        for tid in [tid for tid in self.candidates if tid not in by_track]:
            del self.candidates[tid]
        if fresh:
            self._identify(frame, fresh, dets, t, frame_grid)

        visible = {o.oid: o.last_box for o in self.live.values() if o.state in SEEN}
        if len(visible) > 1 and t - self._relate_at > 2.0 and not self.cfg.memory.frozen:
            self._relate_at = t
            self.store.relate(visible)
        return self.report(by_track, t)

    # ---- visible objects ---------------------------------------------------
    def _seen(self, obj: Live, d: Detection, dets, frame, t, grid) -> None:
        gap = t - obj.last_seen
        if obj.state not in SEEN and obj.missing >= self.cfg.recovery.confirm_frames:
            # SAM 3 brought the same track back by itself. Check it before trusting it, but not
            # while only a sliver is showing: a partial view says little about identity.
            if obj.returned is None or t - obj.returned > 5.0:
                obj.returned = t
            if self._visible_share(obj, d) < 0.5 and t - obj.returned < 2.0:
                self._set(obj, State.CANDIDATE, t, "coming back, not enough visible yet")
                return
            score = self._score(self._features(frame, d, grid, self.deciding), obj.oid)
            obj.similarity = _shown(score)
            if self.cfg.recovery.enabled and score is not None and score < self.border - DOUBT:
                obj.pending_frames += 1
                if obj.pending_frames >= self.cfg.recovery.votes:
                    self._detach(obj, d, t, score)
                return  # look again before deciding
            self._set(obj, State.RECOVERED, t, "SAM 3 kept the track")
            obj.recoveries += 1
            self.store.log("recovered", obj.oid, t, self.session, by="sam3", gap_s=round(gap, 2), score=_shown(score))
            obj.pending_frames, obj.returned = 0, None
        obj.missing = 0

        ratio = self._visible_share(obj, d)
        covered = self._touches_other(d, dets)
        edge = self._at_edge(d.box, frame.shape[:2])
        partial = ratio < self.cfg.recovery.partial_ratio and not edge

        if partial:
            self._set(obj, State.PARTIAL, t, f"{ratio:.0%} of its usual area" + (", touching another object" if covered else ""))
        elif obj.state != State.RECOVERED or t - obj.since > 1.0:
            self._set(obj, State.VISIBLE, t, "cut by the frame edge" if edge else "")

        obj.last_seen, obj.last_box, obj.last_mask = t, d.box, d.mask
        whole = ratio >= WHOLE
        if obj.kalman is None:
            obj.kalman = BoxKalman(d.box, t)
        elif whole:  # while something slides over the object its box shrinks: that is not motion
            obj.kalman.update(d.box, t)
        if not partial and not edge:
            obj.sizes.append((d.area, d.box[2] - d.box[0], d.box[3] - d.box[1]))
            if whole:
                self._maybe_store(obj, d, frame, t, grid)
        obj.unsaved += 1
        if t - obj.saved > 1.0:  # the database does not need every frame
            self.store.touch(obj.oid, t, self._norm(d.box, frame.shape), obj.unsaved)
            obj.saved, obj.unsaved = t, 0

    def _maybe_store(self, obj: Live, d: Detection, frame, t, grid) -> None:
        """Memory is only written from clean, new looks. This is what keeps it uncontaminated."""
        m = self.cfg.memory
        if m.frozen or obj.state not in (State.VISIBLE, State.RECOVERED) or t - obj.last_ref < m.refresh_s:
            return
        quality = observation_quality(frame, d)
        if quality < m.min_quality:
            return
        obj.last_ref = t
        vecs = self._features(frame, d, grid)
        score = self._score(vecs, obj.oid)
        obj.similarity = _shown(score)
        if self._familiar(vecs, obj.oid, 1 - m.min_novelty):
            return  # nothing new to learn from this view
        if score is not None and score < self.border - DOUBT:
            # Unlike everything known. Either a bad mask, or the tracker slid onto another object.
            # Never learn from it; look again soon, and let go if it stays that way.
            obj.last_ref = t - m.refresh_s + 0.4
            obj.pending_frames += 1
            if self.cfg.recovery.enabled and obj.pending_frames >= self.cfg.recovery.votes:
                self._detach(obj, d, t, score)
            return
        obj.pending_frames = 0
        self._store(obj, d, frame, t, quality, vecs)

    def _store(self, obj: Live, d: Detection, frame, t, quality, vecs, source="live") -> None:
        crop = make_crop(frame, d.mask, d.box, self.cfg.features.model_copy(update={"mask_background": False, "crop_size": 224}))
        if crop is None or not vecs:
            return
        self.store.add_reference(
            obj.oid, t, quality, self._norm(d.box, frame.shape), crop.image, crop.mask,
            {f.key: f.cells for f in vecs.values()}, source, self.cfg.memory.max_references)
        obj.last_ref = t

    def _detach(self, obj: Live, d: Detection, t: float, score: float) -> None:
        """The track no longer shows this object. Keep the identity, release the track."""
        self.owner.pop(d.track_id, None)
        obj.track_id, obj.pending_frames, obj.missing = None, 0, self.cfg.recovery.confirm_frames
        obj.switches += 1
        self._set(obj, State.OCCLUDED, t, f"its track moved to something else, match {_shown(score):.2f}")
        c = Candidate(d.track_id, d.label, t)
        c.state = State.UNCERTAIN
        self.candidates[d.track_id] = c
        self.store.log("track_rejected", obj.oid, t, self.session, track=d.track_id, score=_shown(score))

    # ---- missing objects ---------------------------------------------------
    def _missing(self, obj: Live, dets, t, shape) -> None:
        obj.missing += 1
        r = self.cfg.recovery
        if obj.state in (State.LOST,):
            return
        if t - obj.last_seen > r.lost_after_s:
            self._set(obj, State.LOST, t, "not seen for a long time")
            return
        if obj.missing < r.confirm_frames:
            self._set(obj, State.POTENTIAL, t, "no detection")
            return
        if obj.state in (State.OCCLUDED, State.OUT_OF_VIEW):
            return
        if self._leaving(obj, shape):
            self._set(obj, State.OUT_OF_VIEW, t, "left through the frame edge")
        else:
            cover = [d.label for d in dets if _overlap(d.box, obj.last_box) > 0.3]
            self._set(obj, State.OCCLUDED, t, f"covered by {cover[0]}" if cover else "not observed, cause unknown")
        self.store.log("disappeared", obj.oid, t, self.session, state=obj.state.value, reason=obj.reason)

    # ---- unknown tracks ----------------------------------------------------
    def _identify(self, frame, fresh, dets, t, grid) -> None:
        r = self.cfg.recovery
        free = self._free_objects()
        cands, table = [], []
        for d in fresh:
            c = self.candidates.setdefault(d.track_id, Candidate(d.track_id, d.label, t))
            c.frames += 1
            quality = observation_quality(frame, d)
            if quality < 0.25 and c.frames < 15:
                continue  # too small or blurred to judge, wait for a better look
            if not free or not r.enabled:
                self._enrol_when_stable(c, d, frame, t, quality, grid)
                continue
            vecs = self._features(frame, d, grid)
            looks = self._match(vecs, d.label, exclude=self._taken(), only=self.namespace)
            hits = {i: z + r.spatial_weight * self._spatial(i, d.box, t, frame.shape[:2]) for i, z in looks.items()}
            c.best = [{"id": i, "score": _shown(z), "looks": _shown(looks[i])} for i, z in sorted(hits.items(), key=lambda kv: -kv[1])[:5]]
            if c.state == State.NEW and len(c.votes) < r.votes and hits:
                c.state = State.CANDIDATE  # there is something to compare with: undecided
            c.looks.append((d, vecs, quality))
            del c.looks[:-3]
            cands.append((c, d, quality))
            table.append(hits)
        if not cands:
            return

        # One stored object can only be one of the candidates: assign them together.
        ids = sorted({i for row in table for i in row})
        choice = {}
        if ids:
            cost = np.array([[-row.get(i, -50.0) for i in ids] for row in table])
            for a, b in zip(*linear_sum_assignment(cost)):
                choice[a] = ids[b]
        for n, (c, d, quality) in enumerate(cands):
            self._vote(c, d, choice.get(n), table[n], frame, t, quality, grid)

    def _vote(self, c: Candidate, d, pick, scores, frame, t, quality, grid) -> None:
        r = self.cfg.recovery
        vote = None
        if pick is not None and scores.get(pick, -50.0) >= self.border:
            rivals = [s for i, s in scores.items() if i != pick]
            vote = pick if not rivals or scores[pick] - max(rivals) >= r.margin else "ambiguous"
        c.votes.append(vote)
        recent = list(c.votes)[-r.vote_window:]
        winner, n = Counter(recent).most_common(1)[0]
        if winner == "ambiguous" and n >= r.votes:
            if c.state != State.UNCERTAIN:
                self.store.log("identity_uncertain", None, t, self.session, track=c.track_id, best=c.best[:3])
            c.state = State.UNCERTAIN  # say so, and keep looking
        elif winner is not None and winner != "ambiguous" and n >= r.votes:
            self._recover(winner, c, d, _shown(scores.get(winner)), frame, t, quality, grid)
        elif winner is None and n >= r.votes:
            c.state = State.NEW
            self._enrol_when_stable(c, d, frame, t, quality, grid)

    def _recover(self, oid, c: Candidate, d, score, frame, t, quality, grid) -> None:
        obj = self.live.get(oid)
        if obj is None:  # known from an earlier session
            row = self.store.get(oid)
            obj = self.live[oid] = Live(oid, row["label"], row["name"], since=t, last_seen=row["last_seen"])
        if obj.track_id is not None and self.owner.get(obj.track_id) == oid:
            del self.owner[obj.track_id]
        gap = max(t - obj.last_seen, 0.0)
        obj.track_id, obj.missing, obj.similarity = c.track_id, 0, score
        obj.recoveries += 1
        obj.kalman = BoxKalman(d.box, t)
        obj.sizes.clear()
        obj.last_seen, obj.last_box, obj.last_mask = t, d.box, d.mask
        self.owner[c.track_id] = oid
        compared = self.compare(c)
        self.candidates.pop(c.track_id, None)
        self._set(obj, State.RECOVERED, t, f"recognised, match {score:.2f}" if score is not None else "recognised")
        self.store.log("recovered", oid, t, self.session, by="+".join(self.deciding), score=score,
                       gap_s=round(gap, 2), delay_s=round(t - c.born, 2), track=c.track_id, ranking=c.best[:3], by_feature=compared)
        self.store.touch(oid, t, self._norm(d.box, frame.shape))

    def compare(self, c: Candidate) -> dict[str, list]:
        """What every feature alone would have said about this candidate. For inspection only."""
        out = {}
        for name, f in (c.looks[-1][1] if c.looks else {}).items():
            hits = self.store.search(f.cells, f.key, c.label, only=self.namespace)
            out[name] = [{"id": i, "score": _shown(calibration.z(name, s)), "similarity": round(s, 4)}
                         for i, s in sorted(hits.items(), key=lambda kv: -kv[1])[:3]]
        return out

    def _enrol_when_stable(self, c: Candidate, d, frame, t, quality, grid) -> None:
        m = self.cfg.memory  # a view cut by the frame edge is a poor first look: wait, but not forever
        if m.auto_remember and not m.frozen and c.frames >= 3 and quality >= min(m.min_quality, 0.45) \
                and (c.frames >= 8 or not self._at_edge(d.box, frame.shape[:2])) and self.store.count() < m.max_objects:
            self.remember(d, frame, t, grid)

    # ---- user actions ------------------------------------------------------
    def remember(self, d: Detection, frame, t, grid=None, name: str | None = None) -> str:
        if d.track_id in self.owner:
            return self.owner[d.track_id]
        oid = self.store.create(d.label, t, name)
        obj = self.live[oid] = Live(
            oid, d.label, self.store.get(oid)["name"], d.track_id, State.VISIBLE, t, t, d.box, d.mask)
        obj.kalman = BoxKalman(d.box, t)
        obj.sizes.append((d.area, d.box[2] - d.box[0], d.box[3] - d.box[1]))
        self.owner[d.track_id] = oid
        self.candidates.pop(d.track_id, None)
        self._store(obj, d, frame, t, observation_quality(frame, d), self._features(frame, d, grid), "enrolment")
        self.store.log("remembered", oid, t, self.session, label=d.label)
        if self.namespace is not None:
            self.namespace.add(oid)
        return oid

    def forget(self, oid: str) -> None:
        self.live.pop(oid, None)
        self.owner = {t: o for t, o in self.owner.items() if o != oid}

    def new_tracker_state(self, t: float) -> None:
        """SAM 3 was restarted (other words, rotated phone): its track IDs no longer mean anything."""
        self.owner.clear()
        self.candidates.clear()
        for obj in self.live.values():
            obj.track_id = None
            if obj.state in SEEN or obj.state == State.POTENTIAL:
                self._set(obj, State.OUT_OF_VIEW, t, "tracker restarted")

    # ---- helpers -----------------------------------------------------------
    def _features(self, frame, d: Detection, grid, names=None) -> dict:
        crop = make_crop(frame, d.mask, d.box, self.cfg.features)
        out = {}
        if crop is None:
            return out
        for name in names or self.names():
            f = self.hub.extract(name, crop, d.mask, grid)
            if f is not None:
                out[name] = f
                self.timing[name] = self.timing.get(name, 0.0) + f.ms
        return out

    def _match(self, vecs: dict, label: str | None = None, exclude=frozenset(), only=None) -> dict[str, float]:
        """Calibrated match (z, see features/calibration.py) with every stored object."""
        names = [n for n in self.deciding if n in vecs]
        if not names:
            return {}
        found = [self.store.search(vecs[n].cells, vecs[n].key, label, exclude, only) for n in names]
        both = set.intersection(*(set(f) for f in found))
        return {i: calibration.combined(names, {n: f[i] for n, f in zip(names, found)}) for i in both}

    def _score(self, vecs: dict, oid: str) -> float | None:
        return self._match(vecs, only={oid}).get(oid)

    def _familiar(self, vecs: dict, oid: str, similarity: float) -> bool:
        """Nearly the same as a stored view, for every deciding feature."""
        own = [self.store.search(vecs[n].cells, vecs[n].key, only={oid}).get(oid) for n in self.deciding if n in vecs]
        return bool(own) and all(s is not None and s > similarity for s in own)

    def _taken(self) -> set[str]:
        """Objects that are on screen now cannot be the one that just appeared."""
        return {o.oid for o in self.live.values() if o.state in SEEN}

    def _free_objects(self) -> bool:
        ids = {o["id"] for o in self.store.objects()}
        if self.namespace is not None:
            ids &= self.namespace
        return bool(ids - self._taken())

    def _spatial(self, oid, box, t, shape) -> float:
        """1 near the predicted place, 0 far away. Worth less the longer the object was gone."""
        obj = self.live.get(oid)
        if obj is None or obj.kalman is None:
            return 0.0
        px0, py0, px1, py1 = obj.kalman.peek(t)
        dist = np.hypot((px0 + px1 - box[0] - box[2]) / 2, (py0 + py1 - box[1] - box[3]) / 2)
        return float(np.exp(-dist / (0.2 * np.hypot(*shape))) * np.exp(-(t - obj.last_seen) / 10.0))

    @staticmethod
    def _visible_share(obj: Live, d: Detection) -> float:
        """Visible area / usual area. Moving nearer or farther scales both sides of the box alike
        and is divided out; being covered usually shortens one side or eats into the shape."""
        if len(obj.sizes) < 5:
            return 1.0
        area, bw, bh = np.percentile(np.array(obj.sizes), 75, axis=0)
        rw, rh = (d.box[2] - d.box[0]) / max(bw, 1), (d.box[3] - d.box[1]) / max(bh, 1)
        scale = rw * rh if abs(np.log(max(rw, 1e-3) / max(rh, 1e-3))) < 0.06 else 1.0
        return float(d.area / (area * scale))

    @staticmethod
    def _touches_other(d: Detection, dets) -> bool:
        if len(dets) < 2:
            return False
        ring = cv2.dilate(d.mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        return any(o is not d and (o.mask & ring).any() for o in dets)

    @staticmethod
    def _at_edge(box, shape, m: int = 3) -> bool:
        return box[0] <= m or box[1] <= m or box[2] >= shape[1] - m or box[3] >= shape[0] - m

    def _leaving(self, obj: Live, shape) -> bool:
        if self._at_edge(obj.last_box, shape):
            return True
        if obj.kalman is None:
            return False
        (x0, y0, x1, y1), (h, w), (vx, vy) = obj.last_box, shape, obj.kalman.velocity
        return ((x0 < 0.05 * w and vx < -0.1 * w) or (x1 > 0.95 * w and vx > 0.1 * w)
                or (y0 < 0.05 * h and vy < -0.1 * h) or (y1 > 0.95 * h and vy > 0.1 * h))

    @staticmethod
    def _norm(box, shape) -> list[float]:
        h, w = shape[:2]
        return [box[0] / w, box[1] / h, box[2] / w, box[3] / h]

    def _set(self, obj: Live, state: State, t: float, reason: str = "") -> None:
        if obj.state != state:
            obj.since = t
        obj.state, obj.reason = state, reason

    # ---- output ------------------------------------------------------------
    def report(self, by_track: dict[int, Detection], t: float) -> list[dict]:
        """One entry per object. `observed` is false for everything that is only predicted."""
        out = []
        for tid in by_track:
            oid = self.owner.get(tid)
            if oid is None:
                c = self.candidates.get(tid)
                out.append({
                    "track_id": tid, "id": None, "name": None, "observed": True,
                    "state": (c.state if c else State.NEW).value,
                    "candidates": c.best[:3] if c else [],
                })
            else:
                o = self.live[oid]
                out.append({
                    "track_id": tid, "id": oid, "name": o.name, "observed": True, "state": o.state.value,
                    "reason": o.reason, "similarity": o.similarity, "recoveries": o.recoveries,
                })
        for o in self.live.values():
            if o.track_id in by_track and self.owner.get(o.track_id) == o.oid:
                continue
            if o.state in (State.LOST,) or not o.last_seen:
                continue
            out.append({
                "track_id": None, "id": o.oid, "name": o.name, "observed": False, "state": o.state.value,
                "reason": o.reason, "missing_s": round(t - o.last_seen, 1), "recoveries": o.recoveries,
                "predicted_box": o.kalman.peek(t) if o.kalman and t - o.last_seen < 20 else None,
            })
        return out


def _shown(z: float | None) -> float | None:
    return None if z is None else round(calibration.to_score(z), 3)


def _overlap(a, b) -> float:
    """Share of box b that is covered by box a."""
    iw = max(min(a[2], b[2]) - max(a[0], b[0]), 0)
    ih = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return iw * ih / max((b[2] - b[0]) * (b[3] - b[1]), 1)


def observation_quality(frame: np.ndarray, d: Detection) -> float:
    """0..1 from size, sharpness, confidence and how solid the mask is."""
    x0, y0, x1, y1 = (int(v) for v in d.box)
    crop = frame[max(y0, 0) : y1, max(x0, 0) : x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return 0.0
    size = np.clip(np.sqrt(d.area) / 90, 0, 1)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    k = 160 / max(gray.shape)
    if k < 1:
        gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    sharp = np.clip(cv2.Laplacian(gray, cv2.CV_64F).var() / 120, 0, 1)
    solid = np.clip(d.area / max((x1 - x0) * (y1 - y0), 1) / 0.35, 0, 1)
    return float(0.35 * size + 0.2 * sharp + 0.3 * np.clip(d.score, 0, 1) + 0.15 * solid)
