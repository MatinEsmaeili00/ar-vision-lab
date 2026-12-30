import numpy as np
import pytest

from arvl.memory.store import MemoryStore


def unit(*v):
    v = np.array(v, np.float32)
    return v / np.linalg.norm(v)


def add(store, label, key, vec, t=1.0, limit=12):
    oid = store.create(label, t)
    ref(store, oid, key, vec, t, limit)
    return oid


def ref(store, oid, key, vec, t=1.0, limit=12):
    img, mask = np.zeros((32, 32, 3), np.uint8), np.ones((32, 32), bool)
    return store.add_reference(oid, t, 0.9, (0, 0, 1, 1), img, mask, {key: vec}, limit=limit)


def test_search_ranks_and_filters_by_label():
    s = MemoryStore()
    a, b = add(s, "cup", "x@1", unit(1, 0, 0)), add(s, "cup", "x@1", unit(1, 1, 0))
    add(s, "dog", "x@1", unit(1, 0, 0))
    hits = s.search(unit(1, 0.1, 0), "x@1", "cup")
    assert [h["id"] for h in hits] == [a, b]
    assert hits[0]["score"] > 0.99


def test_vectors_of_different_versions_never_meet():
    s = MemoryStore()
    add(s, "cup", "diffusion@old", unit(1, 0, 0))
    assert s.search(unit(1, 0, 0), "diffusion@new", "cup") == []
    with pytest.raises(ValueError):
        s.search(unit(1, 0), "diffusion@old")


def test_metrics_agree_on_the_order():
    s = MemoryStore()
    for v in ((1, 0, 0), (0.7, 0.7, 0), (0, 1, 0)):
        add(s, "cup", "k", unit(*v))
    q = unit(0.9, 0.3, 0.1)
    order = lambda m: [h["id"] for h in s.search(q, "k", metric=m)]  # noqa: E731
    assert order("cosine") == order("euclidean")


def test_reference_limit_keeps_the_first_view():
    s = MemoryStore()
    oid = add(s, "cup", "k", unit(1, 0, 0), 0.0, 4)
    first = s.references(oid)[0]["id"]
    for i in range(8):
        ref(s, oid, "k", unit(1, i / 4, 0), i + 1.0, 4)
    refs = s.references(oid)
    assert len(refs) == 4 and refs[0]["id"] == first


def test_survives_restart_and_export(tmp_path):
    s = MemoryStore(tmp_path / "m.sqlite")
    oid = add(s, "cup", "k", unit(1, 2, 3))
    s.rename(oid, "blue cup")
    data = s.export_zip()
    s.close()
    again = MemoryStore(tmp_path / "m.sqlite")
    assert again.get(oid)["name"] == "blue cup"
    fresh = MemoryStore()
    assert fresh.import_zip(data) == 1 and fresh.import_zip(data) == 0
    assert fresh.search(unit(1, 2, 3), "k")[0]["id"] == oid
    assert fresh.reference_image(fresh.references(oid)[0]["id"])[:2] == b"\xff\xd8"


def test_forget_removes_everything():
    s = MemoryStore()
    oid = add(s, "cup", "k", unit(1, 0, 0))
    assert s.forget(oid)
    assert s.count() == 0 and s.search(unit(1, 0, 0), "k") == []
