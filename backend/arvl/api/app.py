"""HTTP and WebSocket API. Serves the two web pages as well."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import tempfile
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from .. import __version__
from ..config import PipelineConfig, Settings, get_settings
from ..evaluation.clips import ExperimentRunner
from ..evaluation.sequences import methods
from ..features import calibration
from ..features.registry import FeatureHub
from ..live import GPU, SessionManager, pack
from ..media import MediaLibrary
from ..memory.store import MemoryStore
from ..monitoring import system
from .auth import COOKIE, Auth

log = logging.getLogger("arvl.api")


class Login(BaseModel):
    token: str = Field(max_length=200)


class Redeem(BaseModel):
    code: str = Field(max_length=20)


class NewSession(BaseModel):
    name: str = Field("Camera", max_length=60)
    source: str = Field("phone", pattern="^(phone|webcam)$")


class OwnCamera(BaseModel):
    session: str = Field("", max_length=60)


class Tap(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Remember(BaseModel):
    track_id: int
    name: str | None = Field(None, max_length=80)


class NewExperiment(BaseModel):
    clips: list[str] = Field(min_length=1, max_length=50)
    methods: list[str] = Field(min_length=1, max_length=20)
    title: str = Field("", max_length=80)


class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class Play(BaseModel):
    prompts: list[str] = Field(default_factory=list, max_length=8)
    speed: float = Field(1.0, gt=0, le=8)
    every_frame: bool = False  # wait for the GPU instead of dropping frames
    loop: bool = False


def build_model(s: Settings):
    if s.segmenter == "mock":
        from ..segmentation.mock import MockModel

        return MockModel()
    from ..segmentation.sam3 import Sam3Model

    return Sam3Model(s.sam3_path, image_size=s.sam3_input, compile=s.sam3_compile)


def _has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def create_app(settings: Settings | None = None, model=None) -> FastAPI:
    s = settings or get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    auth = Auth(s)
    model = model or build_model(s)
    store = MemoryStore(s.data_dir / "memory.sqlite")
    hub = FeatureHub(PipelineConfig().features)
    sessions = SessionManager(s, model, hub, store)
    if model.is_mock and not _has_gpu():  # the learned features need one; say so instead of failing on every frame
        log.warning("MOCK mode without a GPU: identity uses the color histogram only")
        sessions.default.features.primary = "color_hist"
    media = MediaLibrary(s.data_dir / "clips")
    own_runs = s.data_dir / "experiments"
    experiments = ExperimentRunner(media, hub, model, [own_runs, Path("research/results")], own_runs)
    players: dict[str, asyncio.Task] = {}
    state = {"ready": False, "error": None}

    async def warm_up():
        """Load the big model at start, so the first phone does not wait for it."""
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(GPU, model.load)
            if not model.is_mock:
                def warm():
                    import numpy as np

                    session = model.open_session()
                    session.set_prompts(["object"])
                    for i in range(4):  # compiles the encoder, then runs the tracker once
                        frame = np.full((540, 960, 3), 127, np.uint8)
                        frame[200:340, 400 + i * 5 : 560 + i * 5] = (200, 60, 40)
                        session.step(frame)
                        if i == 0:
                            session.add_object_at(480, 270)
                    session.close()
                    features = sessions.default.features
                    deciding = features.combine if features.primary == "combined" else [features.primary]
                    for name in dict.fromkeys([*deciding, *features.compare]):
                        hub.get(name)
                await loop.run_in_executor(GPU, warm)
            state["ready"] = True
            log.info("ready")
        except Exception as exc:
            log.exception("model did not load")
            state["error"] = str(exc)[:300]

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        if auth.generated:
            log.warning("Dashboard access token is in %s", s.data_dir / "access_token.txt")
        tasks = [asyncio.create_task(warm_up()), asyncio.create_task(sessions.janitor())]
        yield
        for t in [*tasks, *players.values()]:
            t.cancel()
        for sid in list(sessions.sessions):
            await sessions.end(sid)
        store.close()

    app = FastAPI(title="AR Vision Lab", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.auth, app.state.sessions, app.state.media, app.state.store = auth, sessions, media, store
    admin = Depends(auth.admin)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["X-Frame-Options"] = "DENY"
        r.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
        r.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
        return r

    def client(request: Request) -> str:
        # Behind the Cloudflare tunnel every visitor has the tunnel's address. Count them apart.
        return request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "?")

    def is_https(request: Request) -> bool:
        return request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"

    def set_cookie(request: Request, response: Response, value: str) -> None:
        response.set_cookie(COOKIE, value, max_age=s.login_ttl_s, httponly=True, samesite="strict", secure=is_https(request))

    def session_or_404(sid: str):
        if sid not in sessions.sessions:
            raise HTTPException(404, "This session has ended.")
        return sessions.sessions[sid]

    # ---- sign in and pairing ------------------------------------------------
    @app.get("/api/health")
    def health():
        return {"ok": True, "ready": state["ready"], "error": state["error"], "mock": model.is_mock, "version": __version__}

    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response):
        auth.limit("login", client(request), 10, 60)
        if not auth.check_token(body.token.strip()):
            raise HTTPException(401, "That token is not right.")
        set_cookie(request, response, auth.issue("admin"))
        return {"role": "admin"}

    @app.post("/api/logout")
    def logout(response: Response):
        response.delete_cookie(COOKIE)
        return {"ok": True}

    @app.get("/api/me")
    def me(request: Request):
        who = auth.read(request.cookies.get(COOKIE))
        if who is None:
            return {"role": None}
        return {"role": who["role"], "session": who["sid"] or None,
                "alive": who["sid"] in sessions.sessions if who["sid"] else None}

    @app.post("/api/pair", dependencies=[admin])
    async def pair(body: NewSession):
        try:
            session = sessions.create(body.name, body.source)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        code, expires = auth.new_code(session.id)
        return {"session": session.id, "code": code, "expires": expires}

    @app.post("/api/redeem")
    def redeem(body: Redeem, request: Request, response: Response):
        auth.limit("redeem", client(request), 12, 60)
        sid = auth.redeem(body.code)
        if not sid or sid not in sessions.sessions:
            raise HTTPException(401, "This code is wrong, used or too old. Make a new one in the dashboard.")
        set_cookie(request, response, auth.issue("camera", sid))
        return {"role": "camera", "session": sid}

    # ---- sessions -----------------------------------------------------------
    @app.get("/api/sessions", dependencies=[admin])
    def list_sessions():
        return [x.stats() for x in sessions.sessions.values()]

    @app.post("/api/sessions", dependencies=[admin])
    async def new_session(body: NewSession):
        try:
            return {"session": sessions.create(body.name, body.source).id}
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/camera", dependencies=[admin])
    async def own_camera(body: OwnCamera):
        """A phone that is signed in with the key link needs no pairing. It gets its last session back
        if that still runs, else one whose phone is gone, else a new one."""
        phones = [x for x in sessions.sessions.values() if x.source == "phone"]
        x = next((x for x in phones if x.id == body.session), None) or next((x for x in phones if x.camera is None), None)
        try:
            x = x or sessions.create("iPhone", "phone")
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        x.touched = time.time()
        return {"session": x.id}

    @app.delete("/api/sessions/{sid}", dependencies=[admin])
    async def end_session(sid: str):
        if sid in players:
            players.pop(sid).cancel()
        await sessions.end(sid)
        return {"ok": True}

    @app.patch("/api/sessions/{sid}/config", dependencies=[admin])
    async def configure(sid: str, patch: dict):
        try:
            return (await session_or_404(sid).configure(patch)).model_dump()
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc

    @app.post("/api/sessions/{sid}/tap", dependencies=[admin])
    async def tap(sid: str, body: Tap):
        return await session_or_404(sid).tap(body.x, body.y)

    @app.post("/api/sessions/{sid}/remember", dependencies=[admin])
    async def remember(sid: str, body: Remember):
        oid = await session_or_404(sid).remember(body.track_id, body.name)
        if oid is None:
            raise HTTPException(404, "This object is not in the picture any more.")
        return {"id": oid}

    @app.post("/api/sessions/{sid}/record", dependencies=[admin])
    async def record(sid: str, on: bool, name: str = "recording"):
        x = session_or_404(sid)
        if on and not x.recorder:
            x.recorder = media.record(name[:60], source=x.source, kind="recording", prompts=x.cfg.prompts,
                                      model=model.info(), config=x.cfg.model_dump())
        elif not on and x.recorder:
            done, x.recorder = x.recorder, None
            result = done.stop()
            await x.broadcast({"type": "recording", "on": False})
            return {"recording": False, "clip": result}
        await x.broadcast({"type": "recording", "on": bool(x.recorder)})
        return {"recording": bool(x.recorder)}

    # ---- live sockets -------------------------------------------------------
    @app.websocket("/ws/camera/{sid}")
    async def camera(ws: WebSocket, sid: str):
        """The camera sends frames and settings, and gets results back."""
        who = auth.socket(ws, sid, ("camera", "admin"))
        x = sessions.sessions.get(sid)
        await ws.accept()
        if who is None or x is None:
            await ws.close(4401 if who is None else 4404)
            return
        lock = asyncio.Lock()

        async def send(msg: dict):
            async with lock:
                await ws.send_json(msg)

        x.camera = send
        await send({"type": "ready", "session": sid, "config": x.cfg.model_dump(), "mock": model.is_mock,
                    "loaded": state["ready"], "recording": bool(x.recorder)})
        await x.broadcast({"type": "camera", "connected": True})
        try:
            while True:
                m = await ws.receive()
                if m["type"] == "websocket.disconnect":
                    break
                try:
                    if m.get("bytes") is not None:
                        x.push(m["bytes"])
                    elif m.get("text"):
                        cmd = json.loads(m["text"][:20000])
                        kind = cmd.get("type")
                        if kind == "ping":
                            x.client = {k: float(v) for k, v in cmd.get("stats", {}).items()
                                        if k in ("rtt", "latency", "camera_fps", "sent_fps", "display_fps") and isinstance(v, (int, float))}
                            await send({"type": "pong", "t": cmd.get("t")})
                        elif kind == "config":
                            # The phone may change what it looks for, not where things are stored.
                            await x.configure({k: v for k, v in cmd.get("patch", {}).items()
                                               if k in ("prompts", "detect_threshold", "sam_every_n", "contour", "occlusion_mode")})
                        elif kind == "tap":
                            t = Tap(**{k: cmd.get(k) for k in ("x", "y")})
                            await x.tap(t.x, t.y)
                except (ValueError, ValidationError, TypeError) as exc:
                    await send({"type": "error", "message": str(exc)[:200]})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            if x.camera is send:
                x.camera = None
            x.touched = time.time()
            await x.broadcast({"type": "camera", "connected": False})

    @app.websocket("/ws/view/{sid}")
    async def view(ws: WebSocket, sid: str):
        """The dashboard gets each processed frame together with its result."""
        who, x = auth.socket(ws, sid), sessions.sessions.get(sid)
        await ws.accept()
        if who is None or x is None:
            await ws.close(4401 if who is None else 4404)
            return
        q: asyncio.Queue = asyncio.Queue(2)
        x.viewers[ws] = q
        await ws.send_json({"type": "ready", "session": sid, "config": x.cfg.model_dump(), "mock": model.is_mock,
                            "loaded": state["ready"], "recording": bool(x.recorder)})

        async def listen():
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass

        gone = asyncio.create_task(listen())
        try:
            while True:
                nxt = asyncio.create_task(q.get())
                await asyncio.wait({nxt, gone}, return_when=asyncio.FIRST_COMPLETED)
                if gone.done():
                    nxt.cancel()
                    break
                frame, msg = nxt.result()
                if frame is not None:
                    await ws.send_bytes(frame)
                await ws.send_json(msg)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            gone.cancel()
            x.viewers.pop(ws, None)

    # ---- object memory ------------------------------------------------------
    def current() -> dict[str, dict]:
        """What the running sessions know about each object right now."""
        now = {}
        for x in sessions.sessions.values():
            if x.pipeline:
                for o in list(x.pipeline.identity.live.values()):
                    if o.oid not in now or o.last_seen > now[o.oid]["seen"]:
                        now[o.oid] = {"seen": o.last_seen, "state": o.state.value, "reason": o.reason, "track_id": o.track_id,
                                      "similarity": o.similarity, "switches": o.switches, "session": x.id}
        return now

    @app.get("/api/memory", dependencies=[admin])
    def memory():
        now = current()
        return [{**o, "now": now.get(o["id"])} for o in store.objects()]

    @app.get("/api/memory/{oid}", dependencies=[admin])
    def memory_one(oid: str):
        o = store.get(oid)
        if o is None:
            raise HTTPException(404, "Not in memory.")
        return {**o, "now": current().get(oid), "references": store.references(oid), "events": store.events(oid, 60), "relations": store.relations(oid)}

    @app.get("/api/memory/ref/{rid}", dependencies=[admin])
    def memory_image(rid: str, what: str = "crop"):
        data = store.reference_image(rid, what)
        if data is None:
            raise HTTPException(404)
        return Response(data, media_type="image/png" if what == "mask" else "image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.patch("/api/memory/{oid}", dependencies=[admin])
    def rename(oid: str, body: Rename):
        store.rename(oid, body.name)
        for x in sessions.sessions.values():
            if x.pipeline and oid in x.pipeline.identity.live:
                x.pipeline.identity.live[oid].name = body.name
        return {"ok": True}

    def forget_live(oid: str | None) -> None:
        for x in sessions.sessions.values():
            if x.pipeline:
                for i in ([oid] if oid else list(x.pipeline.identity.live)):
                    x.pipeline.identity.forget(i)

    @app.delete("/api/memory/{oid}", dependencies=[admin])
    async def forget(oid: str):
        def work():
            forget_live(oid)
            return store.forget(oid)
        return {"ok": await asyncio.get_running_loop().run_in_executor(GPU, work)}

    @app.delete("/api/memory", dependencies=[admin])
    async def clear():
        def work():
            forget_live(None)
            store.clear()
        await asyncio.get_running_loop().run_in_executor(GPU, work)
        return {"ok": True}

    @app.get("/api/memory-export", dependencies=[admin])
    def export():
        return Response(store.export_zip(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="memory-{time.strftime("%Y%m%d-%H%M")}.zip"'})

    async def save_upload(file: UploadFile, limit_mb: int) -> Path:
        size = 0
        with tempfile.NamedTemporaryFile(delete=False, dir=s.data_dir, prefix=".upload-") as out:
            path = Path(out.name)
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit_mb * 1_000_000:
                    out.close()
                    path.unlink()
                    raise HTTPException(413, f"Larger than {limit_mb} MB.")
                out.write(chunk)
        return path

    @app.post("/api/memory-import", dependencies=[admin])
    async def import_(file: UploadFile = File(...)):
        path = await save_upload(file, s.max_upload_mb)
        try:
            return {"added": await asyncio.to_thread(lambda: store.import_zip(path.read_bytes()))}
        except Exception as exc:
            raise HTTPException(400, f"Not a valid memory export: {str(exc)[:100]}") from exc
        finally:
            path.unlink(missing_ok=True)

    @app.get("/api/events", dependencies=[admin])
    def events(limit: int = 60):
        return store.events(None, min(max(limit, 1), 500))

    # ---- clips --------------------------------------------------------------
    def clip_or_404(fn, *args):
        try:
            return fn(*args)
        except KeyError:
            raise HTTPException(404, "No such clip.") from None

    @app.get("/api/clips", dependencies=[admin])
    def clips():
        return media.list()

    @app.post("/api/clips", dependencies=[admin])
    async def upload(request: Request, file: UploadFile = File(...)):
        auth.limit("upload", client(request), 30, 60)
        path = await save_upload(file, s.max_upload_mb)
        try:
            return await asyncio.to_thread(media.add_file, path, Path(file.filename or "clip").stem)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            path.unlink(missing_ok=True)

    @app.delete("/api/clips/{mid}", dependencies=[admin])
    def delete_clip(mid: str):
        clip_or_404(media.delete, mid)
        return {"ok": True}

    @app.get("/api/clips/{mid}/frames/{i}", dependencies=[admin])
    def clip_frame(mid: str, i: int):
        f = clip_or_404(media.frame, mid, i)
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/clips/{mid}/annotations", dependencies=[admin])
    def get_annotations(mid: str):
        return clip_or_404(media.annotations, mid)

    @app.put("/api/clips/{mid}/annotations", dependencies=[admin])
    def put_annotations(mid: str, body: dict):
        try:
            return clip_or_404(media.annotate, mid, body)
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(422, str(exc)[:200]) from exc

    @app.post("/api/clips/{mid}/play", dependencies=[admin])
    async def play(mid: str, body: Play):
        """Replay a clip through the live pipeline, as if a camera were sending it."""
        meta, times = clip_or_404(media.get, mid), clip_or_404(media.times, mid)
        try:
            cfg = sessions.default.model_copy(deep=True)
            cfg = PipelineConfig.model_validate({**cfg.model_dump(), "prompts": body.prompts or meta.get("prompts", [])})
            x = sessions.create(meta["name"], "replay", cfg)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

        async def run():
            first = True
            n = 0
            while first or body.loop:
                first, start = False, time.perf_counter()
                for i, t in enumerate(times):
                    if body.every_frame:
                        while x.slot is not None:
                            await asyncio.sleep(0.005)
                    else:
                        wait = (t - times[0]) / body.speed - (time.perf_counter() - start)
                        if wait > 0:
                            await asyncio.sleep(wait)
                    x.push(pack(n, t * 1000, media.frame(mid, i).read_bytes()))
                    n += 1
                if meta["frames"] == 1:
                    break
            while x.slot is not None or x.frames + x.dropped + x.failed < n:
                await asyncio.sleep(0.05)
            await x.broadcast({"type": "replay_done"})

        players[x.id] = task = asyncio.create_task(run())
        task.add_done_callback(lambda _t: players.pop(x.id, None))
        return {"session": x.id}

    # ---- experiments --------------------------------------------------------
    @app.get("/api/experiments", dependencies=[admin])
    def experiment_list():
        return {"runs": experiments.list(), "now": experiments.now,
                "methods": [{"id": k, "title": t} for k, (t, _) in methods(sessions.default).items()]}

    @app.post("/api/experiments", dependencies=[admin])
    def experiment_start(body: NewExperiment):
        try:
            return {"id": experiments.start(body.clips, body.methods, sessions.default.model_copy(deep=True), body.title)}
        except KeyError as exc:
            raise HTTPException(404, "No such clip.") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/experiments/{rid}", dependencies=[admin])
    def experiment(rid: str):
        try:
            return experiments.get(rid)
        except KeyError as exc:
            raise HTTPException(404, "No such experiment.") from exc

    @app.get("/api/experiments/{rid}/{name}", dependencies=[admin])
    def experiment_file(rid: str, name: str):
        try:
            if name not in experiments.get(rid)["files"]:
                raise KeyError(name)
        except KeyError as exc:
            raise HTTPException(404) from exc
        return FileResponse(experiments.folder(rid) / name, filename=f"{rid}-{name}")

    # ---- system -------------------------------------------------------------
    @app.get("/api/system", dependencies=[admin])
    def system_info():
        return {**system.snapshot(s.data_dir), "ready": state["ready"], "error": state["error"], "model": model.info(),
                "extractors": hub.loaded(), "calibration": calibration.table(),
                "storage": {"data": str(s.data_dir), "nas": s.nas_dir or None, "clips": system.folder_size(media.root)}}

    @app.get("/api/config/default", dependencies=[admin])
    def default_config():
        return sessions.default.model_dump()

    @app.patch("/api/config/default", dependencies=[admin])
    def set_default(patch: dict):
        from ..live import merge

        try:
            sessions.default = merge(sessions.default, patch)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False, include_input=False)) from exc
        return sessions.default.model_dump()

    # ---- web pages ----------------------------------------------------------
    root = s.frontend_dir.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def page(path: str):
        if path.startswith(("api/", "ws/")):
            return JSONResponse({"detail": "Not found"}, 404)
        f = (root / path).resolve()
        if path and f.is_relative_to(root) and f.is_file():
            return FileResponse(f)
        index = root / "index.html"
        if index.exists():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        return JSONResponse({"detail": "The web pages are not built yet."}, 404)

    return app
