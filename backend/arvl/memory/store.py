"""Long-term and contextual object memory. SQLite for facts, exact vector search for similarity.

Survives restarts. Every vector carries the `key` of the representation that made it, and search
only ever looks at vectors with the same key, so features of different models can never be
compared by accident.

A stored view is a set of cells, see features/base.py. Search is exact: with a few hundred objects
there is no reason to accept approximate neighbours.
"""
from __future__ import annotations

import io
import json
import sqlite3
import threading
import time
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, label TEXT NOT NULL, created REAL NOT NULL,
  last_seen REAL NOT NULL, observations INTEGER NOT NULL DEFAULT 0, last_box TEXT,
  context TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS refs(
  id TEXT PRIMARY KEY, object_id TEXT NOT NULL REFERENCES objects(id) ON DELETE CASCADE,
  ts REAL NOT NULL, quality REAL NOT NULL, box TEXT, crop BLOB, mask BLOB, source TEXT);
CREATE TABLE IF NOT EXISTS vectors(
  ref_id TEXT NOT NULL REFERENCES refs(id) ON DELETE CASCADE, object_id TEXT NOT NULL,
  key TEXT NOT NULL, dim INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY(ref_id, key));
CREATE INDEX IF NOT EXISTS vectors_key ON vectors(key);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, object_id TEXT, session TEXT,
  type TEXT NOT NULL, data TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS events_object ON events(object_id, ts);
CREATE TABLE IF NOT EXISTS relations(
  a TEXT NOT NULL, b TEXT NOT NULL, seen INTEGER NOT NULL, dx REAL, dy REAL, PRIMARY KEY(a, b));
"""
FORMAT = "ar-vision-lab-memory/2"
CELLS_KEPT = 64  # per stored view; enough to find partners, a quarter of the space


def thin(cells: np.ndarray, most: int = CELLS_KEPT) -> np.ndarray:
    """At most `most` rows, evenly picked over the object."""
    return cells if len(cells) <= most else cells[np.linspace(0, len(cells) - 1, most).round().astype(int)]


def _cells(row) -> np.ndarray:
    return np.frombuffer(row["data"], np.float16).reshape(-1, row["dim"]).astype(np.float32)


class _Bank:
    """All stored cells of one representation, grouped by object."""

    def __init__(self, rows):
        self.dim = rows[0]["dim"]
        parts, self.spans, at = [], {}, 0
        for r in rows:
            c = _cells(r)
            start = self.spans.get(r["object_id"], (at, at))[0]
            at += len(c)
            self.spans[r["object_id"]] = (start, at)
            parts.append(c)
        self.cells = np.concatenate(parts)

    def compare(self, q: np.ndarray, oid: str) -> float:
        a, b = self.spans[oid]
        return float((q @ self.cells[a:b].T).max(1).mean())


class MemoryStore:
    def __init__(self, path: Path | str = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()
        self._banks: dict[str, _Bank | None] = {}

    # ---- objects -----------------------------------------------------------
    def create(self, label: str, ts: float, name: str | None = None) -> str:
        with self.lock, self.db:
            oid = "OBJ-" + uuid.uuid4().hex[:6].upper()
            n = self.db.execute("SELECT COUNT(*) FROM objects WHERE label=?", (label,)).fetchone()[0]
            self.db.execute(
                "INSERT INTO objects(id,name,label,created,last_seen) VALUES(?,?,?,?,?)",
                (oid, name or f"{label} {n + 1}", label, ts, ts),
            )
        return oid

    def rename(self, oid: str, name: str) -> None:
        with self.lock, self.db:
            self.db.execute("UPDATE objects SET name=? WHERE id=?", (name.strip()[:80], oid))

    def set_context(self, oid: str, **values) -> None:
        with self.lock, self.db:
            row = self.db.execute("SELECT context FROM objects WHERE id=?", (oid,)).fetchone()
            if row:
                ctx = {**json.loads(row["context"]), **values}
                self.db.execute("UPDATE objects SET context=? WHERE id=?", (json.dumps(ctx), oid))

    def touch(self, oid: str, ts: float, box, frames: int = 1) -> None:
        with self.lock, self.db:
            self.db.execute(
                "UPDATE objects SET last_seen=?, last_box=?, observations=observations+? WHERE id=?",
                (ts, json.dumps([round(float(v), 4) for v in box]), frames, oid),
            )

    def forget(self, oid: str) -> bool:
        with self.lock, self.db:
            gone = self.db.execute("DELETE FROM objects WHERE id=?", (oid,)).rowcount
            self.db.execute("DELETE FROM relations WHERE a=? OR b=?", (oid, oid))
            self._banks.clear()
        return bool(gone)

    def clear(self) -> None:
        with self.lock, self.db:
            for table in ("vectors", "refs", "objects", "events", "relations"):
                self.db.execute(f"DELETE FROM {table}")
            self._banks.clear()

    def count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM objects").fetchone()[0]

    def objects(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT o.*, (SELECT COUNT(*) FROM refs r WHERE r.object_id=o.id) AS n_refs "
                "FROM objects o ORDER BY last_seen DESC"
            ).fetchall()
            keys = self.db.execute("SELECT DISTINCT object_id, key FROM vectors").fetchall()
        by_obj: dict[str, list[str]] = {}
        for k in keys:
            by_obj.setdefault(k["object_id"], []).append(k["key"])
        return [
            {**dict(r), "last_box": json.loads(r["last_box"] or "null"),
             "context": json.loads(r["context"]), "representations": sorted(by_obj.get(r["id"], []))}
            for r in rows
        ]

    def get(self, oid: str) -> dict | None:
        return next((o for o in self.objects() if o["id"] == oid), None)

    # ---- references --------------------------------------------------------
    def add_reference(self, oid, ts, quality, box, crop, mask, vectors, source="live", limit=12) -> str:
        """Store one good look at an object. The weakest, most redundant reference makes room."""
        rid = uuid.uuid4().hex[:12]
        jpg = cv2.imencode(".jpg", crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        png = cv2.imencode(".png", mask.astype(np.uint8) * 255)[1].tobytes()
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO refs VALUES(?,?,?,?,?,?,?,?)",
                (rid, oid, ts, quality, json.dumps([float(v) for v in box]), jpg, png, source),
            )
            for key, cells in vectors.items():
                v = thin(np.atleast_2d(cells)).astype(np.float16)
                self.db.execute("INSERT INTO vectors VALUES(?,?,?,?,?)", (rid, oid, key, v.shape[1], v.tobytes()))
            extra = self.db.execute(
                "SELECT id FROM refs WHERE object_id=? ORDER BY ts", (oid,)
            ).fetchall()
            if len(extra) > limit:
                self._drop_one(oid, [r["id"] for r in extra])
            self._banks.clear()
        return rid

    def _drop_one(self, oid: str, ids: list[str]) -> None:
        """Remove the reference most similar to another one; never the first (the enrolment view)."""
        key = self.db.execute(
            "SELECT key FROM vectors WHERE object_id=? GROUP BY key ORDER BY COUNT(*) DESC LIMIT 1", (oid,)
        ).fetchone()
        drop = ids[1]
        if key:
            rows = self.db.execute(
                "SELECT ref_id, dim, data FROM vectors WHERE object_id=? AND key=?", (oid, key["key"])
            ).fetchall()
            names = [r["ref_id"] for r in rows]
            views = [_cells(r) for r in rows]
            sim = np.array([[(a @ b.T).max(1).mean() for b in views] for a in views])
            np.fill_diagonal(sim, -1)
            for i in np.argsort(-sim.max(1)):
                if names[i] not in (ids[0], ids[-1]):
                    drop = names[i]
                    break
        self.db.execute("DELETE FROM refs WHERE id=?", (drop,))

    def references(self, oid: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id, ts, quality, box, source FROM refs WHERE object_id=? ORDER BY ts", (oid,)
            ).fetchall()
        return [{**dict(r), "box": json.loads(r["box"] or "null")} for r in rows]

    def reference_image(self, rid: str, what: str = "crop") -> bytes | None:
        column = "mask" if what == "mask" else "crop"
        with self.lock:
            row = self.db.execute(f"SELECT {column} AS d FROM refs WHERE id=?", (rid,)).fetchone()
        return row["d"] if row else None

    # ---- search ------------------------------------------------------------
    def _bank_of(self, key: str) -> "_Bank | None":
        if key not in self._banks:
            rows = self.db.execute("SELECT object_id, dim, data FROM vectors WHERE key=? ORDER BY object_id", (key,)).fetchall()
            self._banks[key] = _Bank(rows) if rows else None
        return self._banks[key]

    def search(self, cells: np.ndarray, key: str, label: str | None = None, exclude: set[str] = frozenset(),
               only: set[str] | None = None) -> dict[str, float]:
        """Similarity of a look (n x C cells of length 1) to every stored object.

        Each cell looks for its best partner among all stored views of an object; the similarity is
        the average. With one cell per view this is the usual "best cosine over all views".
        """
        with self.lock:
            bank = self._bank_of(key)
            labels = dict(self.db.execute("SELECT id, label FROM objects").fetchall())
        if bank is None:
            return {}
        q = np.atleast_2d(np.asarray(cells, np.float32))
        if q.shape[1] != bank.dim:
            raise ValueError(f"cells have {q.shape[1]} dimensions, {key} stores {bank.dim}")
        return {o: bank.compare(q, o) for o in bank.spans
                if o not in exclude and (only is None or o in only) and (label is None or labels.get(o) == label)}

    # ---- events and relations ----------------------------------------------
    def log(self, type_: str, object_id: str | None, ts: float, session: str = "", **data) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO events(ts,object_id,session,type,data) VALUES(?,?,?,?,?)",
                (ts, object_id, session, type_, json.dumps(data)),
            )

    def events(self, oid: str | None = None, limit: int = 100) -> list[dict]:
        q, args = "SELECT * FROM events", ()
        if oid:
            q, args = q + " WHERE object_id=?", (oid,)
        with self.lock:
            rows = self.db.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [{**dict(r), "data": json.loads(r["data"])} for r in rows]

    def relate(self, boxes: dict[str, tuple]) -> None:
        """Contextual memory: which objects appear together, and in what direction."""
        ids = sorted(boxes)
        with self.lock, self.db:
            for i, a in enumerate(ids):
                for b in ids[i + 1 :]:
                    dx = (boxes[b][0] + boxes[b][2] - boxes[a][0] - boxes[a][2]) / 2
                    dy = (boxes[b][1] + boxes[b][3] - boxes[a][1] - boxes[a][3]) / 2
                    self.db.execute(
                        "INSERT INTO relations VALUES(?,?,1,?,?) ON CONFLICT(a,b) DO UPDATE SET "
                        "seen=seen+1, dx=0.9*dx+0.1*excluded.dx, dy=0.9*dy+0.1*excluded.dy", (a, b, dx, dy),
                    )

    def relations(self, oid: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM relations WHERE a=? OR b=? ORDER BY seen DESC", (oid, oid)).fetchall()
        return [{"with": r["b"] if r["a"] == oid else r["a"], "seen": r["seen"]} for r in rows]

    # ---- export / import ---------------------------------------------------
    def export_zip(self) -> bytes:
        buf = io.BytesIO()
        with self.lock, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            dump = {"format": FORMAT, "exported": time.time()}
            for table, cols in (("objects", "*"), ("refs", "id,object_id,ts,quality,box,source"),
                                ("events", "ts,object_id,session,type,data"), ("relations", "*")):
                dump[table] = [dict(r) for r in self.db.execute(f"SELECT {cols} FROM {table}")]
            vecs = self.db.execute("SELECT * FROM vectors").fetchall()
            dump["vectors"] = [{**{k: r[k] for k in ("ref_id", "object_id", "key", "dim")}, "bytes": len(r["data"])} for r in vecs]
            z.writestr("memory.json", json.dumps(dump, indent=1))
            z.writestr("vectors.bin", b"".join(r["data"] for r in vecs))
            for r in self.db.execute("SELECT id, crop, mask FROM refs"):
                z.writestr(f"refs/{r['id']}.jpg", r["crop"])
                z.writestr(f"refs/{r['id']}.png", r["mask"])
        return buf.getvalue()

    def import_zip(self, data: bytes) -> int:
        """Add the objects of an export. Objects that already exist are left alone."""
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist()) > 2_000_000_000:
                raise ValueError("memory export is too large")
            dump = json.loads(z.read("memory.json"))
            if dump.get("format") != FORMAT:
                raise ValueError("not an AR Vision Lab memory export")
            blob = z.read("vectors.bin")
            with self.lock, self.db:
                have = {r[0] for r in self.db.execute("SELECT id FROM objects")}
                new = {o["id"] for o in dump["objects"]} - have
                for o in dump["objects"]:
                    if o["id"] in new:
                        self.db.execute(
                            "INSERT INTO objects VALUES(:id,:name,:label,:created,:last_seen,:observations,:last_box,:context)", o)
                for r in dump["refs"]:
                    if r["object_id"] in new and str(r["id"]).isalnum():
                        self.db.execute("INSERT INTO refs VALUES(?,?,?,?,?,?,?,?)", (
                            r["id"], r["object_id"], r["ts"], r["quality"], r["box"],
                            z.read(f"refs/{r['id']}.jpg"), z.read(f"refs/{r['id']}.png"), r["source"]))
                at = 0
                for v in dump["vectors"]:
                    size = int(v["bytes"])
                    if v["object_id"] in new:
                        self.db.execute("INSERT INTO vectors VALUES(?,?,?,?,?)", (
                            v["ref_id"], v["object_id"], v["key"], v["dim"], blob[at : at + size]))
                    at += size
                self._banks.clear()
        return len(new)

    def close(self) -> None:
        self.db.close()
