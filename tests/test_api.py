import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from arvl.api.app import create_app
from arvl.config import Settings
from arvl.live import pack


def jpeg(x=150):
    img = np.full((240, 320, 3), 128, np.uint8)
    cv2.circle(img, (x, 120), 45, (30, 30, 220), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


@pytest.fixture
def app(tmp_path):
    a = create_app(Settings(data_dir=tmp_path, segmenter="mock", access_token="test-token", _env_file=None))
    a.state.sessions.default.features.primary = "color_hist"
    a.state.sessions.default.features.compare = ["color_hist"]
    return a


@pytest.fixture
def admin(app):
    with TestClient(app) as c:
        assert c.post("/api/login", json={"token": "test-token"}).status_code == 200
        yield c


def phone(app, admin, name="iPhone"):
    pair = admin.post("/api/pair", json={"name": name}).json()
    c = TestClient(app)
    c.portal = admin.portal  # same event loop as the server, like a real second device
    assert c.post("/api/redeem", json={"code": pair["code"]}).status_code == 200
    return c, pair


def test_nothing_is_open_without_signing_in(app):
    with TestClient(app) as c:
        paths = ["/api/sessions", "/api/memory", "/api/clips", "/api/system", "/api/events", "/api/experiments", "/api/memory-export"]
        assert {c.get(p).status_code for p in paths} == {401}
        assert c.post("/api/pair", json={}).status_code == 401
        assert c.post("/api/login", json={"token": "wrong"}).status_code == 401
        for path in ("/ws/view/abc", "/ws/camera/abc"):
            with c.websocket_connect(path) as ws, pytest.raises(WebSocketDisconnect) as e:
                ws.receive_json()
            assert e.value.code == 4401


def test_signed_in_phone_needs_no_pairing(app, admin):
    first = admin.post("/api/camera", json={}).json()["session"]
    assert admin.post("/api/camera", json={"session": first}).json()["session"] == first  # page opened again
    with admin.websocket_connect(f"/ws/camera/{first}") as ws:
        assert ws.receive_json()["type"] == "ready"
        assert admin.post("/api/camera", json={}).json()["session"] != first  # a second phone gets its own
    with TestClient(app) as stranger:
        assert stranger.post("/api/camera", json={}).status_code == 401


def test_login_is_rate_limited(app):
    with TestClient(app) as c:
        codes = [c.post("/api/login", json={"token": "x"}).status_code for _ in range(12)]
    assert codes[-1] == 429


def test_forged_cookie_is_rejected(app, admin):
    good = admin.cookies["arvl"]
    raw, sig = good.rsplit(".", 1)
    c = TestClient(app)
    c.cookies.set("arvl", raw + "." + "0" * len(sig))
    assert c.get("/api/sessions").status_code == 401


def test_pairing_code_works_once_and_only_for_its_session(app, admin):
    c, pair = phone(app, admin)
    assert TestClient(app).post("/api/redeem", json={"code": pair["code"]}).status_code == 401
    assert c.get("/api/memory").status_code == 401  # a phone is not an admin
    other = admin.post("/api/pair", json={"name": "other"}).json()
    with c.websocket_connect(f"/ws/camera/{other['session']}") as ws, pytest.raises(WebSocketDisconnect):
        ws.receive_json()
    with c.websocket_connect(f"/ws/view/{pair['session']}") as ws, pytest.raises(WebSocketDisconnect):
        ws.receive_json()


def test_other_websites_cannot_connect(app, admin):
    c, pair = phone(app, admin)
    with c.websocket_connect(f"/ws/camera/{pair['session']}", headers={"origin": "https://evil.example"}) as ws:
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    r = admin.post("/api/pair", json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def wait_result(ws):
    while True:
        m = ws.receive()
        if m.get("text"):
            import json

            msg = json.loads(m["text"])
            if msg["type"] == "result":
                return msg


def test_phone_streams_and_dashboard_watches(app, admin):
    c, pair = phone(app, admin)
    sid = pair["session"]
    with admin.websocket_connect(f"/ws/view/{sid}") as view, c.websocket_connect(f"/ws/camera/{sid}") as cam:
        assert view.receive_json()["type"] == "ready"
        assert cam.receive_json()["mock"] is True
        cam.send_json({"type": "config", "patch": {"prompts": ["cup"]}})
        msg = None
        for i in range(4):
            cam.send_bytes(pack(i, 1000.0 + i, jpeg(150 + i)))
            msg = wait_result(cam)
        assert msg["frame_id"] == 3 and msg["capture_ts"] == 1003.0 and msg["mock"] is True
        assert msg["objects"][0]["label"] == "cup" and msg["objects"][0]["source"] == "mock"
        while True:
            m = view.receive()
            if m.get("bytes"):
                break
        assert m["bytes"][:4] == b"ARV1"
        assert wait_result(view)["objects"]
        time.sleep(0.05)
    assert admin.get("/api/memory").json()[0]["label"] == "cup"
    stats = admin.get("/api/sessions").json()[0]
    assert stats["frames"] >= 4 and stats["camera_connected"] is False


def test_phone_cannot_change_memory_settings(app, admin):
    c, pair = phone(app, admin)
    with c.websocket_connect(f"/ws/camera/{pair['session']}") as cam:
        cam.receive_json()
        cam.send_json({"type": "config", "patch": {"prompts": ["a"], "memory": {"frozen": True}}})
        while (m := cam.receive_json())["type"] != "config":
            pass
    assert m["config"]["prompts"] == ["a"] and m["config"]["memory"]["frozen"] is False


def test_garbage_frames_do_not_stop_the_session(app, admin):
    c, pair = phone(app, admin)
    with c.websocket_connect(f"/ws/camera/{pair['session']}") as cam:
        cam.receive_json()
        cam.send_bytes(b"hello")
        while cam.receive_json()["type"] != "error":
            pass
        cam.send_bytes(pack(1, 0, b"\xff\xd8 not a jpeg"))
        while cam.receive_json()["type"] != "error":
            pass
        cam.send_bytes(pack(2, 0, jpeg()))
        assert wait_result(cam)["frame_id"] == 2


def test_upload_annotate_and_replay(app, admin, tmp_path):
    path = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for i in range(12):
        out.write(cv2.imdecode(np.frombuffer(jpeg(100 + 5 * i), np.uint8), 1))
    out.release()
    clip = admin.post("/api/clips", files={"file": ("my cup.avi", path.read_bytes())}).json()
    assert clip["frames"] == 12
    ann = {"objects": [{"id": "A", "label": "cup"}], "intervals": [{"object": "A", "state": "occluded", "from": 3, "to": 5}],
           "boxes": {"0": {"A": [0.1, 0.1, 0.5, 0.5]}}}
    assert admin.put(f"/api/clips/{clip['id']}/annotations", json=ann).status_code == 200
    ann["intervals"][0]["to"] = 99
    assert admin.put(f"/api/clips/{clip['id']}/annotations", json=ann).status_code == 422
    r = admin.post(f"/api/clips/{clip['id']}/play", json={"prompts": ["cup"], "every_frame": True}).json()
    for _ in range(100):
        st = next(x for x in admin.get("/api/sessions").json() if x["id"] == r["session"])
        if st["frames"] == 12:
            break
        time.sleep(0.05)
    assert st["frames"] == 12 and st["dropped"] == 0
    assert admin.post("/api/clips", files={"file": ("x.mp4", b"not a video")}).status_code == 400
    assert admin.get("/api/clips/..%2F..%2Fetc/annotations").status_code == 404


def test_no_experiment_with_mock_results(app, admin):
    r = admin.post("/api/experiments", json={"clips": ["x"], "methods": ["sam3"]})
    assert r.status_code == 409 and "MOCK" in r.json()["detail"]
    assert "combined" in [m["id"] for m in admin.get("/api/experiments").json()["methods"]]
    for bad in ("..%2F..%2Fdata", "a..b", ".hidden", "a%2Fb"):
        assert admin.get(f"/api/experiments/{bad}").status_code in (404, 405), bad


def test_experiment_names_with_a_dot_and_interrupted_runs(app, admin, tmp_path):
    import json

    for name in ("20260101-000000-tuning-doubt-0.5", "20260101-000001-clips"):
        (tmp_path / "experiments" / name).mkdir(parents=True)
        (tmp_path / "experiments" / name / "manifest.json").write_text(json.dumps({"id": name, "created": 1, "status": "running", "title": "t"}))
        assert admin.get(f"/api/experiments/{name}").status_code == 200
        assert admin.get(f"/api/experiments/{name}/manifest.json").status_code == 200
    create_app(Settings(data_dir=tmp_path, segmenter="mock", access_token="test-token", _env_file=None))  # the server starts again
    runs = {r["id"]: r["status"] for r in admin.get("/api/experiments").json()["runs"]}
    assert runs["20260101-000001-clips"] == "stopped"
