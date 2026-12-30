from conftest import BLUE, GREEN, RED

from arvl.reidentification.identity import IdentityManager, State
from arvl.types import mask_box


def run(m, scene, frames, t0=0.0, dt=0.1):
    out = []
    for i, items in enumerate(frames):
        frame, dets = scene.draw(*items)
        out.append(m.update(frame, dets, t0 + i * dt))
    return out, t0 + len(frames) * dt


def only(m):
    assert len(m.live) == 1
    return next(iter(m.live.values()))


def test_same_object_with_new_track_id_gets_its_identity_back(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 100, 120, 40)]] * 15)
    oid = only(m).oid
    _, t = run(m, scene, [[]] * 20, t)
    assert only(m).state == State.OCCLUDED
    out, t = run(m, scene, [[(7, RED, 220, 110, 40)]] * 8, t)
    assert store.count() == 1
    assert m.owner == {7: oid}
    assert only(m).recoveries == 1
    assert [e["type"] for e in store.events(oid)][:1] == ["recovered"]


def test_different_object_is_not_forced_into_an_old_identity(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 100, 120, 40)]] * 15)
    red = only(m).oid
    _, t = run(m, scene, [[]] * 20, t)
    run(m, scene, [[(2, BLUE, 100, 120, 40)]] * 15, t)
    assert m.owner[2] != red
    assert m.live[red].recoveries == 0
    assert store.count() == 2


def test_two_identical_objects_are_reported_as_uncertain(cfg, hub, store, scene):
    cfg.recovery.spatial_weight = 0.0
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 80, 120, 40), (2, RED, 260, 120, 40)]] * 15)
    assert store.count() == 2
    _, t = run(m, scene, [[]] * 20, t)
    out, _ = run(m, scene, [[(9, RED, 170, 120, 40)]] * 10, t)
    assert 9 not in m.owner  # appearance cannot tell them apart, so no identity is claimed
    assert out[-1][0]["state"] == State.UNCERTAIN.value


def test_tracker_returning_on_the_wrong_object_is_rejected(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 100, 120, 40)]] * 15)
    red = only(m).oid
    _, t = run(m, scene, [[]] * 20, t)
    run(m, scene, [[(1, GREEN, 100, 120, 40)]] * 12, t)  # same track ID, other object
    assert m.owner.get(1) != red
    assert "track_rejected" in [e["type"] for e in store.events(red)]


def test_leaving_the_picture_is_not_called_occlusion(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    path = [[(1, RED, 200 + 12 * i, 120, 40)] for i in range(16)]
    _, t = run(m, scene, path)
    run(m, scene, [[]] * 6, t)
    assert only(m).state == State.OUT_OF_VIEW


def test_partial_view_is_flagged_and_not_stored(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 100, 120, 40)]] * 15)
    obj, before = only(m), len(store.references(only(m).oid))
    for i in range(12):
        frame, dets = scene.draw((1, RED, 100, 120, 40))
        dets[0].mask[:, :105] = False  # left part covered
        x0, y0, x1, y1 = dets[0].box
        dets[0].box = (105, y0, x1, y1)
        m.update(frame, dets, t + i * 0.1)
    assert obj.state == State.PARTIAL
    assert len(store.references(obj.oid)) == before


def test_hidden_object_is_reported_as_predicted_not_observed(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 100, 120, 40)]] * 10)
    out, _ = run(m, scene, [[]] * 5, t)
    hidden = out[-1][0]
    assert hidden["observed"] is False and hidden["predicted_box"] is not None


def test_memory_from_an_earlier_session_is_recognised(cfg, hub, store, scene):
    first = IdentityManager(cfg, hub, store, "one")
    run(first, scene, [[(1, RED, 100, 120, 40)]] * 15)
    oid = only(first).oid
    second = IdentityManager(cfg, hub, store, "two")
    run(second, scene, [[(0, RED, 200, 100, 45)]] * 8, 500.0)
    assert second.owner == {0: oid}


def test_frozen_memory_does_not_change(cfg, hub, store, scene):
    cfg.memory.frozen = True
    m = IdentityManager(cfg, hub, store)
    run(m, scene, [[(1, RED, 100, 120, 40)]] * 15)
    assert store.count() == 0


def test_slow_covering_teaches_nothing(cfg, hub, store, scene):
    """A card slides over the object. Neither its looks nor its motion may be learned from that."""
    cfg.memory.refresh_s, cfg.memory.min_novelty = 0.2, 0.0
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 160, 120, 40)]] * 15)
    before = len(store.references(only(m).oid))
    x = only(m).last_box
    for i in range(1, 9):  # the visible part shrinks from the left
        frame, dets = scene.draw((1, RED, 160, 120, 40))
        edge = int(x[0] + (x[2] - x[0]) * i / 9)
        dets[0].mask[:, :edge] = False
        dets[0].box = mask_box(dets[0].mask)
        t += 0.1
        m.update(frame, dets, t)
        if i == 1:
            before = len(store.references(only(m).oid))  # a sliver missing is still a good view
    assert len(store.references(only(m).oid)) == before
    hidden = [o for o in run(m, scene, [[]] * 10, t + 0.1)[0][-1] if not o["observed"]][0]
    center = (hidden["predicted_box"][0] + hidden["predicted_box"][2]) / 2
    assert abs(center - 160) < 8


def test_moving_away_is_not_called_covered(cfg, hub, store, scene):
    m = IdentityManager(cfg, hub, store)
    _, t = run(m, scene, [[(1, RED, 160, 120, 60)]] * 15)
    run(m, scene, [[(1, RED, 160, 120, 60 - 3 * i)] for i in range(12)], t)
    assert only(m).state == State.VISIBLE


def test_color_stays_the_same_from_new_to_recognised_again(scene, cfg, hub):
    from conftest import RED
    from arvl.evaluation.sequences import StoredModel
    from arvl.memory.store import MemoryStore
    from arvl.pipeline import VisionPipeline, to_json

    frames = [scene.draw((1 if i < 10 else 7, RED, 100, 120, 40)) if i < 10 or i >= 20 else scene.draw() for i in range(30)]
    pipe = VisionPipeline(StoredModel([d for _, d in frames]), hub, MemoryStore(":memory:"), cfg)
    out = [to_json(pipe.process(f, i / 8), f.shape[:2]) for i, (f, _) in enumerate(frames)]
    assert out[0]["objects"][0]["id"] is None and out[29]["objects"][0]["id"]  # new at first, known at the end
    assert {o["color"] for m in out[:10] + out[26:] for o in m["objects"]} == {0}
    assert out[15]["hidden"][0]["color"] == 0
