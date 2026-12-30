"""The metrics are checked on cases where the right answer is known by hand."""
import numpy as np
import pytest
from conftest import BLUE, RED

from arvl.evaluation import metrics as M
from arvl.evaluation.davis import cover
from arvl.evaluation.sequences import Sequence, Truth, _settled, methods, play, recovery, summarise


def box(x0, y0, x1, y1, shape=(100, 100)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_overlap_metrics():
    a, b = box(0, 0, 10, 10), box(5, 0, 15, 10)
    assert M.iou(a, b) == pytest.approx(50 / 150)
    assert M.dice(a, b) == pytest.approx(100 / 200)
    assert M.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert M.boundary_f(a, a) == 1.0
    assert M.boundary_f(a, box(60, 60, 90, 90)) == 0.0


def test_pure_motion_is_not_jitter():
    assert M.shape_change(box(10, 10, 30, 30), box(40, 25, 60, 45)) == pytest.approx(0, abs=1e-6)
    assert M.shape_change(box(10, 10, 30, 30), box(10, 10, 30, 20)) > 0.3


def test_identity_scores_by_hand():
    perfect = [{"a": 1, "b": 2}] * 10
    assert M.identity_scores(perfect) == {"idf1": 1.0, "id_switches": 0, "found": 1.0}
    # `a` changes its identity half way: 5 of 10 frames can be right
    changed = [{"a": 1}] * 5 + [{"a": 7}] * 5
    s = M.identity_scores(changed)
    assert s["idf1"] == pytest.approx(0.5) and s["id_switches"] == 1
    # not knowing costs recall but is not a switch
    unsure = [{"a": 1}] * 5 + [{"a": None}] * 5
    s = M.identity_scores(unsure)
    assert s["idf1"] == pytest.approx(2 * 5 / 15) and s["id_switches"] == 0


def test_auroc():
    assert M.auroc([3, 4], [1, 2]) == 1.0
    assert M.auroc([1, 2], [3, 4]) == 0.0
    assert M.auroc([1, 1], [1, 1]) == 0.5


def test_bootstrap_weights_queries_and_resamples_videos():
    mean, lo, hi = M.bootstrap({"v1": [1.0, 1.0, 1.0], "v2": [0.0]})
    assert mean == 0.75 and lo == 0.0 and hi == 1.0


@pytest.mark.parametrize("share", [0.3, 0.6])
def test_cover_hides_the_requested_share(share):
    m = box(20, 20, 80, 80)
    for seed in range(8):
        f, left = cover(np.zeros((100, 100, 3), np.uint8), m, share, seed)
        assert 1 - left.sum() / m.sum() == pytest.approx(share, abs=0.03)
        assert not (left & ~m).any() and (f[left] == 0).all()  # what stays visible is untouched


def test_settled_identity():
    assert _settled([1, 1, 2, 2, 2]) == 2
    assert _settled([None, None, None]) is None
    assert _settled([]) is None


def sequence(scene, second_color, kind, track_after):
    """10 frames of a red disc, 10 covered frames, 12 frames with a disc again."""
    draw = lambda i: scene.draw((1, RED, 100, 120, 40)) if i < 10 else scene.draw() if i < 20 else scene.draw((track_after, second_color, 180, 120, 40))
    truth = lambda i: {("a1" if i < 10 or kind == "return" else "b1"): Truth(draw(i)[1][0].box, draw(i)[1][0].mask)} if draw(i)[1] else {}
    seq = Sequence(f"{kind}-test", kind, ["cup"], 32, lambda i: draw(i)[0], truth, (10, 19), "g")
    return seq, [draw(i)[1] for i in range(32)]


def outcome(seq, dets, cfg, hub, plain):
    frames, objects, _ = play(seq, dets, cfg, hub, plain)
    rec = recovery(seq, frames)
    return rec, frames, objects


def test_memory_recovers_what_a_new_track_number_loses(scene, cfg, hub):
    seq, dets = sequence(scene, RED, "return", track_after=5)
    assert outcome(seq, dets, cfg, hub, plain=True)[0][0]["outcome"] == "new_identity"
    rec, frames, objects = outcome(seq, dets, cfg, hub, plain=False)
    assert rec[0]["outcome"] == "recovered" and rec[0]["delay_s"] <= 0.5
    assert all(o["iou"] == 1.0 for o in objects)


def test_a_different_object_with_the_old_track_number_is_a_false_recovery_for_sam_only(scene, cfg, hub):
    seq, dets = sequence(scene, BLUE, "replaced", track_after=1)
    assert outcome(seq, dets, cfg, hub, plain=True)[0][0]["outcome"] == "false_recovery"
    assert outcome(seq, dets, cfg, hub, plain=False)[0][0]["outcome"] != "false_recovery"


def test_summary_has_no_numbers_without_ground_truth(cfg):
    s = summarise([], [], {}, [], {})
    assert s["recovered"] is None and s["iou"] is None and s["idf1"] is None


def test_every_method_differs_only_in_its_own_setting(cfg):
    m = methods(cfg)
    assert m["sam3"][1].recovery.enabled is False and m["sam3"][1].contour.method == "none"
    assert m["clip"][1].features.primary == "clip" and m["clip"][1].recovery.margin == cfg.recovery.margin
    assert m["combined+contour"][1].contour.method == "morph_gac"
    assert m["diffusion+dinov2"][1].features.combine == ["diffusion", "dinov2"]
