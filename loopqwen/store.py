"""Durable content-addressed store for native research artifacts.

Layout under the configured root (outside the checkout)::

    blobs/ab/<sha256>            immutable file contents
    manifests/<name>/<sha>.json  versioned complete file maps
    refs/<name>.json             atomic lineage references
    index.sqlite                 rebuildable lookup index
    locks/writer.lock            stable single-writer lock
    locks/maintenance.lock       exclusive maintenance lock
    leases/<token>.json          explicit reader leases
    staging/                     incomplete publications only
    quarantine/                  same-volume renamed deletions
    journal/events.jsonl         durable action journal
    working/                     disposable materialized working artifacts
    exports/                     disposable materialized standalone bundles

Publication order is complete blobs, then the verified manifest, then the reference.
Every mutation is restricted to a managed root owned by this store.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import struct
import subprocess
import threading
import time
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = 1
CHUNK = 8 * 1024 * 1024
CONFIG_PATH = Path("research/diagnostics/loopqwen-v21/store.json")
DEFAULT_ROOT = Path("~/Library/Application Support/LoopQwen/store-v21")
DEFAULT_CONFIG = {
    "schema": SCHEMA,
    "root": str(DEFAULT_ROOT),
    "working_soft_bytes": 16 * 2**30,
    "working_hard_bytes": 24 * 2**30,
    "free_space_trigger_bytes": 32 * 2**30,
    "worker_floor_bytes": 24 * 2**30,
    "verbose_log_days": 14,
    "generations_per_lineage": 2,
    "materialized_exports": 1,
    "restic": {
        "configured": False,
        "retention": {"daily": 7, "weekly": 4, "monthly": 3},
        "independent_copy_required_for_unique_eviction": True,
    },
}
DISPOSABLE_KINDS = frozenset(
    {"cache", "working", "feature", "activation", "prefill", "export", "transport"}
)
PROTECTED_KINDS = frozenset(
    {"evidence", "weights", "optimizer", "generation", "source", "sealed", "log"}
)
F_FULLFSYNC = 51
# Darwin sys/attr.h. FSOPT_ATTR_CMN_EXTENDED and ATTR_CMNEXT_PRIVATESIZE.
_ATTR_REQUEST = struct.pack("=HHIIIII", 5, 0, 0, 0, 0, 0, 8)


class StoreError(RuntimeError):
    pass


class SpaceError(StoreError):
    pass


class LeaseConflict(StoreError):
    pass


def utc():
    return datetime.now(UTC).isoformat()


def expand(path):
    return Path(path).expanduser()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def full_fsync(stream):
    stream.flush()
    try:
        os.fsync(stream.fileno())
    except OSError:
        return


def _fullfsync_fd(fd):
    try:
        fcntl.fcntl(fd, F_FULLFSYNC)
    except OSError:
        try:
            os.fsync(fd)
        except OSError:
            pass


def fsync_dir(path):
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        _fullfsync_fd(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write(path, data, mode=0o644):
    """Write bytes or text to a sibling temporary then replace and sync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = data.encode() if isinstance(data, str) else data
    temp = path.parent / ("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    with open(temp, "wb") as stream:
        stream.write(payload)
        full_fsync(stream)
    os.chmod(temp, mode)
    os.replace(temp, path)
    fsync_dir(path.parent)


def atomic_json(path, value):
    atomic_write(path, json.dumps(value, sort_keys=True, indent=1) + "\n")


def clonefile(source, destination):
    """APFS clone when the destination volume supports it. Returns True on success."""
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "clonefile"):
        return False
    if libc.clonefile(os.fsencode(source), os.fsencode(destination), 0) == 0:
        return True
    code = ctypes.get_errno()
    if code in (errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
        return False
    raise OSError(code, os.strerror(code), str(destination))


def clone_or_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if clonefile(source, destination):
        return "clone"
    shutil.copyfile(source, destination)
    with open(destination, "rb+") as stream:
        full_fsync(stream)
    return "copy"


def apfs_private_bytes(path):
    """Private regular-file allocation for one path, or None when unavailable."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        out = ctypes.create_string_buffer(12)
        st = os.lstat(path)
        if not stat.S_ISREG(st.st_mode):
            return 0
        if libc.getattrlist(os.fsencode(path), _ATTR_REQUEST, out, len(out), 0x20):
            return None
        size, amount = struct.unpack("=IQ", out.raw)
        if size != 12:
            return None
        return amount
    except (OSError, AttributeError):
        return None


def allocated_bytes(path):
    return os.lstat(path).st_blocks * 512


def publish_due(step, *, cadence=16, boundary=False):
    """Bounded checkpoint publication: every ``cadence`` updates or at a boundary."""
    return bool(boundary) or (cadence > 0 and step % cadence == 0)


def merge_config(config=None):
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    if config:
        for key, value in config.items():
            if key == "restic" and isinstance(value, dict):
                merged["restic"].update(value)
            else:
                merged[key] = value
    return merged


def load_config(path=CONFIG_PATH):
    path = Path(path)
    if not path.is_file():
        return merge_config()
    return merge_config(json.loads(path.read_text()))


class Store:
    def __init__(self, root=None, config=None, *, create=True):
        self.config = merge_config(config)
        self.root = expand(root or self.config["root"]).resolve()
        if create:
            self._layout()
        self._lock = threading.RLock()
        self._writer = None
        self._writer_depth = 0
        self._maintenance = None
        self._maintenance_depth = 0
        self._db = None
        self._fault = None
        if create:
            self._open_index()
            self._recover_staging_on_open()

    # ---------------------------------------------------------------- layout
    def _layout(self):
        for name in (
            "blobs",
            "manifests",
            "refs",
            "locks",
            "leases",
            "staging",
            "quarantine",
            "journal",
            "working",
            "exports",
        ):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        meta = self.root / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        if not (meta / "store.json").is_file():
            atomic_json(meta / "store.json", self.config)

    def _recover_staging_on_open(self):
        """Clear only provably abandoned staging files, and only when no writer is active."""
        try:
            with self.writer():
                cutoff = time.time() - 3600
                for leftover in self._path("staging").iterdir():
                    with contextlib.suppress(OSError):
                        if leftover.stat().st_mtime < cutoff:
                            if leftover.is_dir():
                                shutil.rmtree(leftover)
                            else:
                                leftover.unlink()
        except StoreError:
            return

    def _path(self, *parts):
        return self.root.joinpath(*parts)

    def _blob_path(self, sha):
        return self._path("blobs", sha[:2], sha)

    def _manifest_path(self, name, sha):
        safe = name.replace("/", "__")
        return self._path("manifests", safe, sha + ".json")

    def _ref_path(self, name):
        if name.startswith("/") or ".." in Path(name).parts:
            raise StoreError("Refusing ref outside the store: " + name)
        return self._path("refs", *(name.split("/")[:-1] + [name.split("/")[-1] + ".json"]))

    def require_owned(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(self.root):
            raise StoreError(f"Mutation outside the owned store root: {path}")
        return path

    # ------------------------------------------------------------ index/locks
    def _open_index(self):
        path = self._path("index.sqlite")
        fresh = not path.exists()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS blobs(
              sha TEXT PRIMARY KEY, bytes INTEGER NOT NULL, kind TEXT NOT NULL,
              recipe TEXT, protected INTEGER NOT NULL DEFAULT 0,
              created REAL NOT NULL, last_used REAL NOT NULL, last_lease REAL);
            CREATE TABLE IF NOT EXISTS manifests(
              sha TEXT PRIMARY KEY, name TEXT NOT NULL, created REAL NOT NULL,
              meta TEXT NOT NULL, bytes INTEGER NOT NULL, protected INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS manifest_files(
              manifest TEXT NOT NULL, path TEXT NOT NULL, sha TEXT NOT NULL,
              PRIMARY KEY(manifest, path));
            CREATE TABLE IF NOT EXISTS refs(
              name TEXT PRIMARY KEY, manifest TEXT NOT NULL, updated REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS leases(
              token TEXT PRIMARY KEY, pid INTEGER NOT NULL, created REAL NOT NULL,
              expires REAL NOT NULL, shas TEXT NOT NULL, note TEXT);
            CREATE TABLE IF NOT EXISTS events(
              id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
              kind TEXT NOT NULL, detail TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS backup_copies(
              manifest TEXT NOT NULL, sha TEXT NOT NULL, repo TEXT NOT NULL,
              snapshot TEXT NOT NULL, qualifying INTEGER NOT NULL,
              verified REAL NOT NULL, PRIMARY KEY(sha, repo, snapshot));
            """
        )
        self._db.commit()
        if fresh:
            self.rebuild_index(quiet=True)

    @property
    def db(self):
        if self._db is None:
            self._open_index()
        return self._db

    def _event(self, kind, detail):
        payload = {"ts": utc(), "kind": kind, "detail": detail}
        with self._lock:
            self.db.execute(
                "INSERT INTO events(ts, kind, detail) VALUES(?,?,?)",
                (time.time(), kind, json.dumps(detail, sort_keys=True)),
            )
            self.db.commit()
        journal = self._path("journal", "events.jsonl")
        with open(journal, "a") as stream:
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
            full_fsync(stream)

    @contextlib.contextmanager
    def _flock(self, which):
        attr = "_" + which
        depth_attr = "_" + which + "_depth"
        with self._lock:
            if getattr(self, depth_attr) == 0:
                path = self._path("locks", which + ".lock")
                path.parent.mkdir(parents=True, exist_ok=True)
                handle = path.open("a+")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.seek(0)
                    owner = handle.read().strip()
                    handle.close()
                    raise StoreError(
                        f"Another process holds the {which} lock ({owner or 'unknown'})"
                    ) from None
                handle.seek(0)
                handle.truncate()
                handle.write(f"pid={os.getpid()} time={utc()}")
                handle.flush()
                full_fsync(handle)
                setattr(self, attr, handle)
            setattr(self, depth_attr, getattr(self, depth_attr) + 1)
        try:
            yield
        finally:
            with self._lock:
                depth = getattr(self, depth_attr) - 1
                setattr(self, depth_attr, depth)
                if depth == 0:
                    handle = getattr(self, attr)
                    fcntl.flock(handle, fcntl.LOCK_UN)
                    handle.close()
                    setattr(self, attr, None)

    def writer(self):
        return self._flock("writer")

    def maintenance(self):
        return self._flock("maintenance")

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    # ------------------------------------------------------------------ blobs
    def publish_blob(self, source, kind, *, recipe=None, protected=False, verify=True):
        source = Path(source)
        if not source.is_file():
            raise StoreError("Missing blob source " + str(source))
        with self._lock:
            sha = self._sha_for(source)
            destination = self._blob_path(sha)
            size = source.stat().st_size
            if destination.exists():
                if destination.stat().st_size != size:
                    raise StoreError("Existing blob has a different size: " + sha)
                self._index_blob(sha, size, kind, recipe, protected)
                return sha
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = self._path("staging", uuid.uuid4().hex + ".blob")
            clone_or_copy(source, staged)
            if verify:
                actual = sha256_file(staged)
                if actual != sha:
                    staged.unlink(missing_ok=True)
                    raise StoreError(
                        f"Staged content {actual} differs from expected {sha}"
                    )
            fsync_dir(staged.parent)
            if self._fault == "staged":
                os._exit(9)
            os.replace(staged, destination)
            fsync_dir(destination.parent)
            self._index_blob(sha, size, kind, recipe, protected)
            return sha

    def publish_bytes(self, data, kind, *, recipe=None, protected=False):
        payload = data.encode() if isinstance(data, str) else data
        sha = sha256_bytes(payload)
        with self._lock:
            destination = self._blob_path(sha)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                staged = self._path("staging", uuid.uuid4().hex + ".blob")
                with open(staged, "wb") as stream:
                    stream.write(payload)
                    full_fsync(stream)
                os.replace(staged, destination)
                fsync_dir(destination.parent)
            self._index_blob(sha, len(payload), kind, recipe, protected)
            return sha

    def _sha_for(self, path):
        return sha256_file(path)

    def _index_blob(self, sha, size, kind, recipe, protected):
        now = time.time()
        with self._lock:
            row = self.db.execute("SELECT sha FROM blobs WHERE sha=?", (sha,)).fetchone()
            if row is None:
                self.db.execute(
                    "INSERT INTO blobs(sha, bytes, kind, recipe, protected, created, last_used)"
                    " VALUES(?,?,?,?,?,?,?)",
                    (sha, size, kind, recipe, 1 if protected else 0, now, now),
                )
            else:
                self.db.execute(
                    "UPDATE blobs SET kind=?, recipe=COALESCE(?, recipe),"
                    " protected=MAX(protected, ?), last_used=MAX(last_used, ?) WHERE sha=?",
                    (kind, recipe, 1 if protected else 0, now, sha),
                )
            self.db.commit()

    def blob_info(self, sha):
        row = self.db.execute("SELECT * FROM blobs WHERE sha=?", (sha,)).fetchone()
        return dict(row) if row else None

    def touch(self, shas):
        now = time.time()
        with self._lock:
            self.db.executemany(
                "UPDATE blobs SET last_used=? WHERE sha=?",
                [(now, sha) for sha in shas],
            )
            self.db.commit()

    # -------------------------------------------------------------- manifests
    def publish_manifest(self, name, files, meta=None, *, protected=False):
        """Verify every referenced blob, then publish an immutable manifest."""
        with self._lock:
            for sha in files.values():
                info = self.blob_info(sha)
                if info is None:
                    raise StoreError(f"Manifest {name} references an unindexed blob {sha}")
                if not self._blob_path(sha).is_file():
                    raise StoreError(f"Manifest {name} references a missing blob {sha}")
            body = {
                "schema": SCHEMA,
                "name": name,
                "files": dict(sorted(files.items())),
                "meta": meta or {},
                "bytes": sum(self.blob_info(s)["bytes"] for s in set(files.values())),
            }
            payload = json.dumps(body, sort_keys=True, indent=1) + "\n"
            sha = sha256_bytes(payload.encode())
            path = self._manifest_path(name, sha)
            if not path.exists():
                atomic_write(path, payload)
            self.db.execute(
                "INSERT OR REPLACE INTO manifests(sha, name, created, meta, bytes, protected)"
                " VALUES(?,?,?,?,?,?)",
                (
                    sha,
                    name,
                    time.time(),
                    json.dumps(body["meta"], sort_keys=True),
                    body["bytes"],
                    1 if protected else 0,
                ),
            )
            self.db.executemany(
                "INSERT OR REPLACE INTO manifest_files(manifest, path, sha) VALUES(?,?,?)",
                [(sha, rel, value) for rel, value in files.items()],
            )
            self.db.commit()
            self._event("manifest", {"name": name, "sha": sha, "files": len(files)})
            return sha

    def read_manifest(self, sha):
        row = self.db.execute("SELECT * FROM manifests WHERE sha=?", (sha,)).fetchone()
        if row is None:
            raise StoreError("Unknown manifest " + sha)
        files = {
            r["path"]: r["sha"]
            for r in self.db.execute(
                "SELECT path, sha FROM manifest_files WHERE manifest=?", (sha,)
            )
        }
        return {
            "sha": sha,
            "name": row["name"],
            "created": row["created"],
            "meta": json.loads(row["meta"]),
            "bytes": row["bytes"],
            "files": files,
        }

    def find_manifest(self, name):
        rows = self.db.execute(
            "SELECT sha FROM manifests WHERE name=? ORDER BY created DESC", (name,)
        ).fetchall()
        return [r["sha"] for r in rows]

    # ------------------------------------------------------------------- refs
    def set_ref(self, name, manifest, *, expected=None):
        with self.writer():
            if not self.db.execute(
                "SELECT sha FROM manifests WHERE sha=?", (manifest,)
            ).fetchone():
                raise StoreError("Refusing to point a ref at an unknown manifest")
            current = self.get_ref(name)
            if expected is not None and (current or {}).get("manifest") != expected:
                raise StoreError(f"Ref {name} moved from its expected value")
            body = {
                "manifest": manifest,
                "previous": (current or {}).get("manifest"),
                "updated": utc(),
            }
            atomic_json(self._ref_path(name), body)
            self.db.execute(
                "INSERT OR REPLACE INTO refs(name, manifest, updated) VALUES(?,?,?)",
                (name, manifest, time.time()),
            )
            self.db.commit()
            self._event("ref", {"name": name, "manifest": manifest, "previous": body["previous"]})
            return body

    def get_ref(self, name):
        path = self._ref_path(name)
        if not path.is_file():
            return None
        body = json.loads(path.read_text())
        self._ensure_manifest(body.get("manifest"))
        return body

    def _ensure_manifest(self, sha):
        """Index one manifest from disk after an index loss or external write."""
        if not sha:
            return
        if self.db.execute("SELECT sha FROM manifests WHERE sha=?", (sha,)).fetchone():
            return
        matches = list(self._path("manifests").glob("*/" + sha + ".json"))
        if not matches:
            raise StoreError("Reference points at a manifest missing from disk: " + sha)
        body = json.loads(matches[0].read_text())
        with self._lock:
            self.db.execute(
                "INSERT OR REPLACE INTO manifests(sha, name, created, meta, bytes, protected)"
                " VALUES(?,?,?,?,?,0)",
                (
                    sha,
                    body["name"],
                    matches[0].stat().st_mtime,
                    json.dumps(body.get("meta", {}), sort_keys=True),
                    body.get("bytes", 0),
                ),
            )
            self.db.executemany(
                "INSERT OR REPLACE INTO manifest_files(manifest, path, sha) VALUES(?,?,?)",
                [(sha, rel, value) for rel, value in body["files"].items()],
            )
            self.db.commit()

    # ---------------------------------------------------------------- verify
    def verify(self, manifest, *, contents=True):
        body = self.read_manifest(manifest)
        results = {}
        for rel, sha in body["files"].items():
            path = self._blob_path(sha)
            if not path.is_file():
                results[rel] = {"ok": False, "reason": "missing blob", "sha": sha}
                continue
            if contents:
                actual = sha256_file(path)
                results[rel] = {
                    "ok": actual == sha,
                    "sha": sha,
                    "actual": actual,
                    "bytes": path.stat().st_size,
                }
            else:
                results[rel] = {
                    "ok": self.blob_info(sha) is not None
                    and self.blob_info(sha)["bytes"] == path.stat().st_size,
                    "sha": sha,
                    "bytes": path.stat().st_size,
                }
        return {
            "manifest": manifest,
            "name": body["name"],
            "files": results,
            "ok": all(v["ok"] for v in results.values()),
        }

    def verify_all_refs(self, *, contents=True):
        receipt = {}
        for row in self.db.execute("SELECT name, manifest FROM refs ORDER BY name"):
            receipt[row["name"]] = self.verify(row["manifest"], contents=contents)
        return receipt

    # ------------------------------------------------------------- space/lease
    def space(self):
        usage = shutil.disk_usage(self.root)
        return {
            "total": usage.total,
            "used": usage.used,
            "free": usage.free,
            "working_soft": self.config["working_soft_bytes"],
            "working_hard": self.config["working_hard_bytes"],
            "free_trigger": self.config["free_space_trigger_bytes"],
            "worker_floor": self.config["worker_floor_bytes"],
        }

    def working_bytes(self):
        total = 0
        for base in (self._path("working"), self._path("staging"), self._path("quarantine"), self._path("exports")):
            if not base.exists():
                continue
            for root, _, files in os.walk(base):
                for name in files:
                    with contextlib.suppress(FileNotFoundError):
                        total += allocated_bytes(Path(root) / name)
        with contextlib.suppress(Exception):
            kinds = tuple(DISPOSABLE_KINDS)
            marks = ",".join("?" * len(kinds))
            for row in self.db.execute(
                f"SELECT sha, kind FROM blobs WHERE kind IN ({marks})", kinds
            ):
                path = self._blob_path(row["sha"])
                with contextlib.suppress(FileNotFoundError):
                    total += allocated_bytes(path)
        return total

    def preflight(self, destination, missing_bytes, *, overhead=0.10):
        destination = Path(destination)
        free = shutil.disk_usage(destination if destination.exists() else destination.parent).free
        need = int(missing_bytes * (1 + overhead))
        if free < need + self.config["worker_floor_bytes"]:
            raise SpaceError(
                f"Restoring {missing_bytes} bytes needs {need} plus the worker floor,"
                f" but {destination} has {free} free"
            )
        return {"destination": str(destination), "need": need, "free": free}

    def missing_bytes(self, manifest, destination):
        body = self.read_manifest(manifest)
        destination = Path(destination)
        total = 0
        for rel, sha in body["files"].items():
            target = destination / rel
            if not target.is_file() or sha256_file(target) != sha:
                total += self.blob_info(sha)["bytes"] if self.blob_info(sha) else 0
        return total

    @contextlib.contextmanager
    def lease(self, *, manifests=(), shas=(), note="reader", ttl=1800, verify=True):
        """Explicit reader lease. Cleanup refuses leased blobs until release."""
        token = uuid.uuid4().hex
        claimed = set(shas)
        for manifest in manifests:
            body = self.read_manifest(manifest)
            claimed.update(body["files"].values())
            claimed.add(manifest)
        if verify:
            for manifest in manifests:
                for rel, sha in self.read_manifest(manifest)["files"].items():
                    if sha256_file(self._blob_path(sha)) != sha:
                        raise StoreError(f"Leased content changed: {manifest}:{rel}")
        now = time.time()
        body = {
            "token": token,
            "pid": os.getpid(),
            "created": now,
            "expires": now + ttl,
            "shas": sorted(claimed),
            "note": note,
        }
        path = self._path("leases", token + ".json")
        atomic_json(path, body)
        with self._lock:
            self.db.execute(
                "INSERT INTO leases(token, pid, created, expires, shas, note) VALUES(?,?,?,?,?,?)",
                (token, os.getpid(), now, now + ttl, json.dumps(sorted(claimed)), note),
            )
            if claimed:
                marks = ",".join("?" * len(claimed))
                self.db.execute(
                    f"UPDATE blobs SET last_lease=? WHERE sha IN ({marks})",
                    [now, *sorted(claimed)],
                )
            self.db.commit()
        try:
            yield token
        finally:
            path.unlink(missing_ok=True)
            with self._lock:
                self.db.execute("DELETE FROM leases WHERE token=?", (token,))
                self.db.commit()

    def active_leases(self):
        now = time.time()
        active = {}
        for path in self._path("leases").glob("*.json"):
            try:
                body = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if body.get("expires", 0) < now or not _pid_alive(body.get("pid")):
                path.unlink(missing_ok=True)
                with self._lock:
                    self.db.execute("DELETE FROM leases WHERE token=?", (body["token"],))
                    self.db.commit()
                continue
            active[body["token"]] = body
        return active

    def leased_shas(self):
        shas = set()
        for body in self.active_leases().values():
            shas.update(body["shas"])
        return shas

    # ------------------------------------------------------------ materialize
    def materialize(self, manifest, destination, *, verify=True, replace=False):
        destination = Path(destination)
        body = self.read_manifest(manifest)
        if destination.exists():
            if not replace:
                raise StoreError("Destination exists: " + str(destination))
            self.require_owned(destination)
            shutil.rmtree(destination)
        missing = self.missing_bytes(manifest, destination)
        preflight = self.preflight(destination.parent, missing)
        temp = destination.parent / ("." + destination.name + "." + uuid.uuid4().hex)
        temp.mkdir(parents=True)
        methods = Counter()
        try:
            for rel, sha in body["files"].items():
                target = temp / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                methods[clone_or_copy(self._blob_path(sha), target)] += 1
                if verify and sha256_file(target) != sha:
                    raise StoreError(f"Materialized content differs at {rel}")
            for rel in body["files"]:
                if not (temp / rel).is_file():
                    raise StoreError("Incomplete materialization at " + rel)
            fsync_dir(temp)
            os.replace(temp, destination)
            fsync_dir(destination.parent)
        except BaseException:
            shutil.rmtree(temp, ignore_errors=True)
            raise
        self.touch(body["files"].values())
        self._event(
            "materialize",
            {
                "manifest": manifest,
                "destination": str(destination),
                "files": len(body["files"]),
                "methods": dict(methods),
                "preflight": preflight,
            },
        )
        return {
            "manifest": manifest,
            "destination": str(destination),
            "files": len(body["files"]),
            "methods": dict(methods),
            "preflight": preflight,
        }

    # ------------------------------------------------------------- generations
    def publish_generation(self, lineage, step, files, meta, *, keep=2, pin=None):
        """Publish one complete optimizer generation and advance the lineage ref."""
        with self.writer():
            ref = f"lineages/{lineage}/latest"
            previous = self.get_ref(ref)
            payload = dict(meta)
            payload["lineage"] = lineage
            payload["step"] = step
            payload["previous_manifest"] = (previous or {}).get("manifest")
            shas = {}
            for name, path in files.items():
                shas[name] = self.publish_blob(
                    path,
                    "generation",
                    recipe=f"generation:{lineage}:{step}:{name}",
                    protected=False,
                )
            manifest = self.publish_manifest(
                f"generations/{lineage}/{step}", shas, meta=payload, protected=True
            )
            if previous and previous.get("manifest") == manifest:
                return {"manifest": manifest, "step": step, "unchanged": True}
            body = self.set_ref(ref, manifest, expected=(previous or {}).get("manifest"))
            if pin:
                self.set_ref(f"pins/{pin}", manifest)
            self._event(
                "generation",
                {
                    "lineage": lineage,
                    "step": step,
                    "manifest": manifest,
                    "previous": body["previous"],
                },
            )
            self._retain_generations(lineage, keep=keep)
            return {"manifest": manifest, "step": step, "previous": body["previous"]}

    def generations(self, lineage):
        prefix = f"generations/{lineage}/"
        rows = self.db.execute(
            "SELECT sha, name, created, meta FROM manifests WHERE name LIKE ?"
            " ORDER BY created DESC",
            (prefix + "%",),
        ).fetchall()
        return [
            {
                "sha": r["sha"],
                "manifest": r["sha"],
                "name": r["name"],
                "step": json.loads(r["meta"]).get("step"),
                "created": r["created"],
            }
            for r in rows
        ]

    def _retain_generations(self, lineage, keep):
        pinned = {
            r["manifest"]
            for r in self.db.execute(
                "SELECT manifest FROM refs WHERE name LIKE 'pins/%'"
            ).fetchall()
        }
        retired = []
        for item in self.generations(lineage)[keep:]:
            if item["sha"] in pinned:
                continue
            files = {}
            try:
                files = self.read_manifest(item["sha"])["files"]
            except StoreError:
                files = {}
            with self._lock:
                self.db.execute("DELETE FROM manifests WHERE sha=?", (item["sha"],))
                self.db.execute(
                    "DELETE FROM manifest_files WHERE manifest=?", (item["sha"],)
                )
                self.db.commit()
            path = self._manifest_path(item["name"], item["sha"])
            path.unlink(missing_ok=True)
            self._event("generation_retired", {"lineage": lineage, "manifest": item["sha"]})
            retired.append(
                self.retire_generation_files(
                    item["sha"], files, reason=f"retained rotation in {lineage}"
                )
            )
        return retired

    def retire_generation_files(self, manifest, files, *, reason=""):
        """Release the tensors of one retired generation, after every safety check.

        A blob is released only when no live reference reaches it, no manifest still
        lists it, no reader lease names it, it is not marked protected evidence, and
        its kind is a generation. Anything else is reported as blocked and kept.
        """
        reason = reason or "retired generation"
        reachable = self._reachable()[1]
        leased = self.leased_shas()
        released = []
        blocked = []
        with self.writer():
            for name, sha in sorted(files.items()):
                row = self.blob_info(sha)
                path = self._blob_path(sha)
                if row is None:
                    blocked.append({"sha": sha, "reason": "absent from the index"})
                    continue
                if row["protected"]:
                    blocked.append({"sha": sha, "reason": "protected"})
                    continue
                if row["kind"] != "generation":
                    blocked.append({"sha": sha, "reason": "kind " + str(row["kind"])})
                    continue
                if sha in leased:
                    blocked.append({"sha": sha, "reason": "leased"})
                    continue
                if sha in reachable:
                    blocked.append({"sha": sha, "reason": "reachable from a live ref"})
                    continue
                shared = self.db.execute(
                    "SELECT COUNT(*) c FROM manifest_files WHERE sha=?", (sha,)
                ).fetchone()["c"]
                if shared:
                    blocked.append({"sha": sha, "reason": "listed by a live manifest"})
                    continue
                if not path.is_file():
                    continue
                target = self._path("quarantine", f"{sha}.{uuid.uuid4().hex[:12]}")
                self._event(
                    "generation_release",
                    {"manifest": manifest, "sha": sha, "path": str(target), "reason": reason},
                )
                os.replace(path, target)
                fsync_dir(path.parent)
                try:
                    target.unlink()
                except OSError:
                    pass
                with self._lock:
                    self.db.execute("DELETE FROM blobs WHERE sha=?", (sha,))
                    self.db.commit()
                released.append({"path": name, "sha": sha, "bytes": row["bytes"]})
        if released:
            self._event(
                "generation_released",
                {
                    "manifest": manifest,
                    "reason": reason,
                    "blobs": len(released),
                    "bytes": sum(item["bytes"] for item in released),
                },
            )
        return {
            "manifest": manifest,
            "reason": reason,
            "released": released,
            "blocked": blocked,
            "bytes": sum(item["bytes"] for item in released),
        }

    def quarantine_corrupt(self, manifest):
        """Move bytes that no longer match their manifest hash out of the live store."""
        body = self.read_manifest(manifest)
        moved = []
        with self.writer():
            for rel, sha in body["files"].items():
                path = self._blob_path(sha)
                if not path.is_file():
                    continue
                if sha256_file(path) == sha:
                    continue
                target = self._path("quarantine", f"{sha}.corrupt.{uuid.uuid4().hex[:12]}")
                self._event(
                    "quarantine_corrupt",
                    {"manifest": manifest, "path": rel, "sha": sha, "target": str(target)},
                )
                os.replace(path, target)
                fsync_dir(path.parent)
                with self._lock:
                    self.db.execute("DELETE FROM blobs WHERE sha=?", (sha,))
                    self.db.commit()
                moved.append({"path": rel, "sha": sha, "quarantine": str(target)})
        return moved

    def resume_generation(self, lineage, validate, workdir, *, attempts=2):
        """Validate newest, fall back to the previous verified generation."""
        ref = self.get_ref(f"lineages/{lineage}/latest")
        if not ref:
            raise StoreError(f"Lineage {lineage} has no latest generation")
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        history = []
        candidate = ref["manifest"]
        for _ in range(attempts):
            destination = workdir / ("gen-" + candidate[:16])
            try:
                receipt = self.materialize(candidate, destination)
                result = validate(destination)
                history.append(
                    {"manifest": candidate, "ok": True, "destination": str(destination)}
                )
                if history[:-1]:
                    self.set_ref(f"lineages/{lineage}/latest", candidate)
                    self._event(
                        "resume_rollback_ref",
                        {
                            "lineage": lineage,
                            "recovered": candidate,
                            "failed": [item["manifest"] for item in history[:-1] if not item["ok"]],
                        },
                    )
                self._event(
                    "resume",
                    {"lineage": lineage, "manifest": candidate, "history": history},
                )
                return {
                    "manifest": candidate,
                    "directory": destination,
                    "rolled_back": bool(history[:-1]),
                    "history": history,
                    "result": result,
                    "receipt": receipt,
                }
            except Exception as error:  # noqa: BLE001 - any validation failure must fall back
                history.append(
                    {
                        "manifest": candidate,
                        "ok": False,
                        "error": repr(error),
                        "destination": str(destination),
                    }
                )
                shutil.rmtree(destination, ignore_errors=True)
                body = self.read_manifest(candidate)
                corrupted = self.quarantine_corrupt(candidate)
                if corrupted:
                    history[-1]["quarantined"] = corrupted
                candidate = body["meta"].get("previous_manifest")
                if not candidate:
                    break
        self._event("resume_failed", {"lineage": lineage, "history": history})
        raise StoreError(f"Every generation of {lineage} failed validation: {history}")

    def record_rollback(self, lineage, failed, recovered, *, replayed=None, reason=""):
        payload = {
            "lineage": lineage,
            "failed": failed,
            "recovered": recovered,
            "replayed": replayed,
            "reason": reason,
            "at": utc(),
        }
        self._event("rollback", payload)
        return payload

    # -------------------------------------------------------------- retention
    def _generation_recipe(self, recipe):
        if not recipe or not recipe.startswith("generation:"):
            return None
        parts = recipe.split(":")
        if len(parts) < 4:
            return None
        return {
            "lineage": ":".join(parts[1:-2]),
            "step": parts[-2],
            "name": parts[-1],
        }

    def retained_generations(self):
        """Verified generations still reachable from a ref, grouped by lineage."""
        manifests, _ = self._reachable()
        grouped = {}
        for sha in manifests:
            try:
                body = self.read_manifest(sha)
            except StoreError:
                continue
            lineage = body["meta"].get("lineage")
            if lineage and body["name"].startswith("generations/"):
                grouped.setdefault(lineage, set()).add(sha)
        return {lineage: sorted(items) for lineage, items in grouped.items()}

    def legacy_orphans(self, *, keep=None, reachable=None, leased=None, retained=None):
        """Generation tensors that are otherwise reclaimable but still carry the old
        permanent protection. One definition, shared by the plan and the reclassify.

        A legacy orphan satisfies every release condition of ``retention_apply``
        except the protection flag: unreachable, unleased, not listed by a surviving
        manifest, of kind ``generation``, with a lineage that still retains the keep
        floor.
        """
        keep = self.config["generations_per_lineage"] if keep is None else keep
        reachable = self._reachable()[1] if reachable is None else reachable
        leased = self.leased_shas() if leased is None else leased
        retained = self.retained_generations() if retained is None else retained
        found = []
        for row in self.db.execute("SELECT * FROM blobs ORDER BY bytes DESC"):
            if row["kind"] != "generation" or not row["protected"]:
                continue
            sha = row["sha"]
            if sha in reachable or sha in leased:
                continue
            parsed = self._generation_recipe(row["recipe"])
            if parsed is None:
                continue
            if len(retained.get(parsed["lineage"], [])) < keep:
                continue
            shared = self.db.execute(
                "SELECT COUNT(*) c FROM manifest_files WHERE sha=?", (sha,)
            ).fetchone()["c"]
            if shared:
                continue
            if not self._blob_path(sha).is_file():
                continue
            found.append(
                {
                    "sha": sha,
                    "bytes": row["bytes"],
                    "lineage": parsed["lineage"],
                    "step": parsed["step"],
                }
            )
        return found

    def retention_reclassify(self, expected=None, *, reason="legacy protection reclassification"):
        """Clear the permanent protection on proven legacy orphan tensors only.

        The caller passes the dry-run plan it is acting on. The proof set is
        recomputed under the writer and maintenance locks and must match that plan
        exactly, so a reference, lease or manifest that appeared after the dry run
        refuses the whole operation. The retained generation of every affected
        lineage is verified by content before anything changes.
        """
        with self.writer(), self.maintenance():
            keep = self.config["generations_per_lineage"]
            reachable = self._reachable()[1]
            leased = self.leased_shas()
            retained = self.retained_generations()
            orphans = self.legacy_orphans(
                keep=keep, reachable=reachable, leased=leased, retained=retained
            )
            total = sum(item["bytes"] for item in orphans)
            if expected is not None:
                want_count = expected.get("legacy_protected_orphans")
                want_bytes = expected.get("legacy_protected_bytes")
                if want_count != len(orphans) or want_bytes != total:
                    raise StoreError(
                        "reclassification drifted from its plan: plan "
                        f"({want_count}, {want_bytes}) vs now ({len(orphans)}, {total})"
                    )
            lineages = sorted({item["lineage"] for item in orphans})
            verified = {}
            for lineage in lineages:
                holds = retained.get(lineage, [])
                if len(holds) < keep:
                    raise StoreError(
                        f"lineage {lineage} retains {len(holds)} of {keep} generations"
                    )
                for manifest in holds:
                    check = self.verify(manifest)
                    if not check["ok"]:
                        raise StoreError(
                            f"retained generation {manifest} of {lineage} does not verify"
                        )
                verified[lineage] = list(holds)
            proof = []
            for item in orphans:
                proof.append(
                    {
                        **item,
                        "reachable": False,
                        "leased": False,
                        "listed_by_manifest": False,
                        "protected_before": True,
                        "retained_manifests": verified[item["lineage"]],
                    }
                )
            with self._lock:
                for item in orphans:
                    self.db.execute(
                        "UPDATE blobs SET protected=0 WHERE sha=? AND kind='generation'",
                        (item["sha"],),
                    )
                self.db.commit()
            receipt = {
                "at": utc(),
                "reason": reason,
                "protocol": "retention-reclassify-1",
                "keep": keep,
                "cleared": len(proof),
                "bytes": total,
                "lineages": verified,
                "proof": proof,
                "space": self.space(),
            }
            self._event("retention_reclassify", receipt)
            return receipt

    def retention_plan(self, *, keep=None):
        """Propose orphaned generation tensors that may be reclaimed. Never mutates."""
        keep = self.config["generations_per_lineage"] if keep is None else keep
        _, reachable = self._reachable()
        leased = self.leased_shas()
        retained = self.retained_generations()
        legacy = self.legacy_orphans(
            keep=keep, reachable=reachable, leased=leased, retained=retained
        )
        legacy_shas = {item["sha"] for item in legacy}
        candidates = []
        blocked = []
        generations = 0
        for row in self.db.execute("SELECT * FROM blobs ORDER BY bytes DESC"):
            if row["kind"] != "generation":
                continue
            generations += 1
            sha = row["sha"]
            path = self._blob_path(sha)
            parsed = self._generation_recipe(row["recipe"])
            held = retained.get(parsed["lineage"], []) if parsed else []
            if sha in legacy_shas:
                continue
            if sha in reachable:
                blocked.append({"sha": sha, "reason": "reachable from a live ref"})
                continue
            if row["protected"]:
                blocked.append({"sha": sha, "reason": "protected"})
                continue
            if sha in leased:
                blocked.append({"sha": sha, "reason": "leased"})
                continue
            shared = self.db.execute(
                "SELECT COUNT(*) c FROM manifest_files WHERE sha=?", (sha,)
            ).fetchone()["c"]
            if shared:
                blocked.append({"sha": sha, "reason": "listed by a live manifest"})
                continue
            if parsed is None:
                blocked.append({"sha": sha, "reason": "no recorded lineage"})
                continue
            if len(held) < keep:
                blocked.append(
                    {
                        "sha": sha,
                        "reason": (
                            f"lineage {parsed['lineage']} retains {len(held)} of"
                            f" {keep} generations"
                        ),
                    }
                )
                continue
            if not path.is_file():
                continue
            candidates.append(
                {
                    "sha": sha,
                    "bytes": row["bytes"],
                    "allocated": allocated_bytes(path),
                    "lineage": parsed["lineage"],
                    "step": parsed["step"],
                    "recipe": row["recipe"],
                }
            )
        by_lineage = {}
        for item in candidates:
            entry = by_lineage.setdefault(
                item["lineage"], {"blobs": 0, "bytes": 0, "steps": set()}
            )
            entry["blobs"] += 1
            entry["bytes"] += item["bytes"]
            entry["steps"].add(item["step"])
        for entry in by_lineage.values():
            entry["steps"] = sorted(entry["steps"], key=lambda value: int(value))
        return {
            "at": utc(),
            "keep": keep,
            "generation_blobs": generations,
            "candidates": candidates,
            "candidate_bytes": sum(item["bytes"] for item in candidates),
            "candidate_allocated": sum(item["allocated"] for item in candidates),
            "legacy_protected": legacy[:400],
            "legacy_protected_orphans": len(legacy),
            "legacy_protected_bytes": sum(item["bytes"] for item in legacy),
            "legacy_protected_steps": {
                lineage: sorted(
                    {item["step"] for item in legacy if item["lineage"] == lineage},
                    key=int,
                )
                for lineage in {item["lineage"] for item in legacy}
            },
            "by_lineage": by_lineage,
            "blocked": blocked[:200],
            "blocked_count": len(blocked),
            "retained_generations": {
                lineage: len(items) for lineage, items in retained.items()
            },
            "space": self.space(),
        }

    def retention_apply(self, plan):
        """Reclaim proposed orphan tensors. Journals every step; safe to interrupt."""
        with self.writer(), self.maintenance():
            reachable = self._reachable()[1]
            leased = self.leased_shas()
            retained = self.retained_generations()
            keep = plan.get("keep", self.config["generations_per_lineage"])
            applied = []
            refused = []
            for candidate in plan["candidates"]:
                sha = candidate["sha"]
                row = self.blob_info(sha)
                if row is None:
                    continue
                parsed = self._generation_recipe(row["recipe"])
                reasons = []
                if sha in reachable:
                    reasons.append("reachable from a live ref")
                if row["protected"]:
                    reasons.append("protected")
                if row["kind"] != "generation":
                    reasons.append("kind " + str(row["kind"]))
                if sha in leased:
                    reasons.append("leased")
                if self.db.execute(
                    "SELECT COUNT(*) c FROM manifest_files WHERE sha=?", (sha,)
                ).fetchone()["c"]:
                    reasons.append("listed by a live manifest")
                if parsed is None:
                    reasons.append("no recorded lineage")
                elif len(retained.get(parsed["lineage"], [])) < keep:
                    reasons.append("lineage retains too few generations")
                if reasons:
                    refused.append({"sha": sha, "reason": ", ".join(reasons)})
                    continue
                path = self._blob_path(sha)
                if not path.is_file():
                    continue
                target = self._path("quarantine", f"{sha}.{uuid.uuid4().hex[:12]}")
                self.require_owned(path)
                self._event("retention_quarantine", {"sha": sha, "path": str(target)})
                os.replace(path, target)
                fsync_dir(path.parent)
                if self._fault == "cleanup":
                    os._exit(9)
                try:
                    target.unlink()
                except OSError:
                    pass
                with self._lock:
                    self.db.execute("DELETE FROM blobs WHERE sha=?", (sha,))
                    self.db.commit()
                applied.append({"sha": sha, "bytes": candidate["bytes"]})
            receipt = {
                "at": utc(),
                "applied": applied,
                "bytes": sum(item["bytes"] for item in applied),
                "refused": refused,
                "space": self.space(),
            }
            self._event("retention", receipt)
            return receipt

    # ------------------------------------------------------------------ import
    def import_tree(self, source, name, *, kind="import", include=None, exclude=None,
                    recipe=None, protected=True, verify=True):
        """Import a directory as one manifest, cloning where the volume allows."""
        source = Path(source)
        if not source.is_dir():
            raise StoreError("Import source is not a directory: " + str(source))
        files = {}
        skipped = []
        for root, dirs, names in os.walk(source):
            dirs[:] = sorted(d for d in dirs if d != ".git")
            for item in sorted(names):
                path = Path(root) / item
                rel = str(path.relative_to(source))
                if include and not any(Path(rel).match(pattern) for pattern in include):
                    skipped.append(rel)
                    continue
                if exclude and any(Path(rel).match(pattern) for pattern in exclude):
                    skipped.append(rel)
                    continue
                if not path.is_file():
                    continue
                with contextlib.suppress(OSError):
                    files[rel] = self.publish_blob(
                        path,
                        kind,
                        recipe=recipe or f"import:{source}",
                        protected=protected,
                        verify=verify,
                    )
        manifest = self.publish_manifest(
            name,
            files,
            meta={"source": str(source), "skipped": len(skipped), "kind": kind},
            protected=protected,
        )
        return {"manifest": manifest, "files": len(files), "skipped": skipped}

    # ------------------------------------------------------------ inventory
    def inventory(self, *, include_private=True):
        """Logical, allocated and APFS-private bytes for the managed store."""
        logical = allocated = private = 0
        seen = set()
        files = 0
        for root, _, names in os.walk(self.root):
            for item in names:
                path = Path(root) / item
                with contextlib.suppress(OSError):
                    st = path.lstat()
                    if not stat.S_ISREG(st.st_mode):
                        continue
                    files += 1
                    logical += st.st_size
                    key = (st.st_dev, st.st_ino)
                    if key in seen:
                        continue
                    seen.add(key)
                    allocated += st.st_blocks * 512
                    if include_private:
                        value = apfs_private_bytes(path)
                        if value is not None:
                            private += value
        return {
            "root": str(self.root),
            "files": files,
            "logical_bytes": logical,
            "allocated_bytes_unique_inode": allocated,
            "apfs_private_bytes": private if include_private else None,
            "space": self.space(),
            "working_bytes": self.working_bytes(),
            "index": {
                "blobs": self.db.execute("SELECT COUNT(*) c FROM blobs").fetchone()["c"],
                "manifests": self.db.execute(
                    "SELECT COUNT(*) c FROM manifests"
                ).fetchone()["c"],
                "refs": self.db.execute("SELECT COUNT(*) c FROM refs").fetchone()["c"],
                "leases": len(self.active_leases()),
            },
        }

    def rebuild_index(self, *, quiet=False):
        """Reconstruct the SQLite lookup index from durable files."""
        with self._lock:
            self.db.executescript(
                """
                DELETE FROM blobs; DELETE FROM manifests; DELETE FROM manifest_files;
                DELETE FROM refs; DELETE FROM leases;
                """
            )
            now = time.time()
            for folder in self._path("blobs").glob("*"):
                if not folder.is_dir():
                    continue
                for blob in folder.iterdir():
                    if not blob.is_file():
                        continue
                    self.db.execute(
                        "INSERT OR REPLACE INTO blobs(sha, bytes, kind, recipe, protected, created, last_used)"
                        " VALUES(?,?,?,?,?,?,?)",
                        (
                            blob.name,
                            blob.stat().st_size,
                            "recovered",
                            None,
                            0,
                            blob.stat().st_mtime,
                            now,
                        ),
                    )
            for folder in self._path("manifests").glob("*"):
                if not folder.is_dir():
                    continue
                for manifest in folder.glob("*.json"):
                    body = json.loads(manifest.read_text())
                    self.db.execute(
                        "INSERT OR REPLACE INTO manifests(sha, name, created, meta, bytes, protected)"
                        " VALUES(?,?,?,?,?,?)",
                        (
                            manifest.stem,
                            body["name"],
                            manifest.stat().st_mtime,
                            json.dumps(body.get("meta", {}), sort_keys=True),
                            body.get("bytes", 0),
                            0,
                        ),
                    )
                    self.db.executemany(
                        "INSERT OR REPLACE INTO manifest_files(manifest, path, sha) VALUES(?,?,?)",
                        [
                            (manifest.stem, rel, sha)
                            for rel, sha in body["files"].items()
                        ],
                    )
            for ref in self._path("refs").rglob("*.json"):
                name = str(ref.relative_to(self._path("refs"))).removesuffix(".json")
                body = json.loads(ref.read_text())
                self.db.execute(
                    "INSERT OR REPLACE INTO refs(name, manifest, updated) VALUES(?,?,?)",
                    (name, body["manifest"], ref.stat().st_mtime),
                )
            for lease in self._path("leases").glob("*.json"):
                with contextlib.suppress(ValueError):
                    body = json.loads(lease.read_text())
                    self.db.execute(
                        "INSERT OR REPLACE INTO leases(token, pid, created, expires, shas, note)"
                        " VALUES(?,?,?,?,?,?)",
                        (
                            body["token"],
                            body["pid"],
                            body["created"],
                            body["expires"],
                            json.dumps(body["shas"]),
                            body.get("note"),
                        ),
                    )
            self.db.commit()
        if not quiet:
            self._event("index_rebuilt", self.inventory(include_private=False)["index"])
        return self.inventory(include_private=False)

    # ---------------------------------------------------------------- cleanup
    def _reachable(self):
        manifests = set()
        shas = set()
        for row in self.db.execute("SELECT manifest FROM refs"):
            pending = [row["manifest"]]
            while pending:
                manifest = pending.pop()
                if manifest in manifests:
                    continue
                try:
                    body = self.read_manifest(manifest)
                except StoreError:
                    continue
                manifests.add(manifest)
                shas.update(body["files"].values())
                previous = body["meta"].get("previous_manifest")
                if previous:
                    pending.append(previous)
        return manifests, shas

    def cleanup_plan(self, *, now=None, verbose_days=None):
        """Propose eligible eviction. Never mutates."""
        now = time.time() if now is None else now
        verbose_days = self.config["verbose_log_days"] if verbose_days is None else verbose_days
        _, reachable = self._reachable()
        leased = self.leased_shas()
        working = self.working_bytes()
        candidates = []
        blocked = []
        for row in self.db.execute("SELECT * FROM blobs ORDER BY last_used"):
            sha = row["sha"]
            if sha in reachable:
                blocked.append({"sha": sha, "reason": "referenced"})
                continue
            if row["protected"]:
                blocked.append({"sha": sha, "reason": "protected"})
                continue
            if sha in leased:
                blocked.append({"sha": sha, "reason": "leased"})
                continue
            if row["kind"] not in DISPOSABLE_KINDS:
                blocked.append({"sha": sha, "reason": "not disposable: " + row["kind"]})
                continue
            if row["kind"] == "log" and now - row["created"] < verbose_days * 86400:
                blocked.append({"sha": sha, "reason": "verbose log retention"})
                continue
            if not row["recipe"]:
                blocked.append({"sha": sha, "reason": "no verified reconstruction route"})
                continue
            path = self._blob_path(sha)
            if not path.is_file():
                continue
            candidates.append(
                {
                    "sha": sha,
                    "bytes": row["bytes"],
                    "allocated": allocated_bytes(path),
                    "kind": row["kind"],
                    "recipe": row["recipe"],
                    "last_used": row["last_used"],
                }
            )
        over_hard = working > self.config["working_hard_bytes"]
        over_soft = working > self.config["working_soft_bytes"]
        protected = [
            {
                "sha": row["sha"],
                "bytes": row["bytes"],
                "kind": row["kind"],
                "independent_copies": self.independent_copies(row["sha"]),
            }
            for row in self.db.execute(
                "SELECT sha, bytes, kind FROM blobs WHERE protected=1"
            ).fetchall()
        ]
        return {
            "at": utc(),
            "working_bytes": working,
            "soft": self.config["working_soft_bytes"],
            "hard": self.config["working_hard_bytes"],
            "over_soft": over_soft,
            "over_hard": over_hard,
            "candidates": candidates,
            "candidate_bytes": sum(c["bytes"] for c in candidates),
            "blocked": blocked[:200],
            "blocked_count": len(blocked),
            "protected_evidence": protected[:200],
            "protected_evidence_count": len(protected),
            "protected_bytes": sum(item["bytes"] for item in protected),
            "space": self.space(),
            "restic_configured": bool(self.config["restic"].get("configured")),
        }

    def cleanup_apply(self, plan):
        """Journal, quarantine by rename, then unlink. Recoverable at any step."""
        with self.writer(), self.maintenance():
            leased = self.leased_shas()
            reachable = self._reachable()[1]
            applied = []
            for candidate in plan["candidates"]:
                sha = candidate["sha"]
                path = self._blob_path(sha)
                row = self.db.execute("SELECT * FROM blobs WHERE sha=?", (sha,)).fetchone()
                if row is None:
                    continue
                if (
                    sha in leased
                    or sha in reachable
                    or row["protected"]
                    or row["kind"] not in DISPOSABLE_KINDS
                    or not row["recipe"]
                ):
                    continue
                if not path.is_file():
                    continue
                target = self._path("quarantine", f"{sha}.{uuid.uuid4().hex[:12]}")
                self.require_owned(path)
                self._event("quarantine", {"sha": sha, "path": str(target)})
                os.replace(path, target)
                fsync_dir(path.parent)
                if self._fault == "cleanup":
                    os._exit(9)
                try:
                    target.unlink()
                    self._event("unlink", {"sha": sha, "path": str(target)})
                except OSError:
                    pass
                with self._lock:
                    self.db.execute("DELETE FROM blobs WHERE sha=?", (sha,))
                    self.db.commit()
                applied.append({"sha": sha, "bytes": candidate["bytes"]})
            receipt = {
                "at": utc(),
                "applied": applied,
                "bytes": sum(a["bytes"] for a in applied),
                "space": self.space(),
            }
            self._event("cleanup", receipt)
            return receipt

    def recover_cleanup(self):
        """Resolve interrupted cleanup: restore referenced quarantines, drop the rest."""
        _, reachable = self._reachable()
        restored, dropped = [], []
        for target in list(self._path("quarantine").iterdir()):
            if not target.is_file():
                continue
            sha = target.name.split(".")[0]
            if sha in reachable:
                destination = self._blob_path(sha)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, destination)
                fsync_dir(destination.parent)
                restored.append(sha)
            else:
                target.unlink()
                with self._lock:
                    self.db.execute("DELETE FROM blobs WHERE sha=?", (sha,))
                    self.db.commit()
                dropped.append(sha)
        receipt = {"restored": restored, "dropped": len(dropped)}
        self._event("cleanup_recovered", receipt)
        return receipt

    def clear_staging(self, *, force=False):
        """Discard incomplete publications. Never touches published blobs or refs."""
        with self.writer():
            cutoff = 0 if force else time.time() - 3600
            removed = []
            for leftover in list(self._path("staging").iterdir()):
                with contextlib.suppress(OSError):
                    if not force and leftover.stat().st_mtime >= cutoff:
                        continue
                    if leftover.is_dir():
                        shutil.rmtree(leftover)
                    else:
                        leftover.unlink()
                    removed.append(leftover.name)
            if removed:
                self._event("staging_cleared", {"files": removed, "force": force})
            return {"removed": removed, "force": force}

    def check_quota(self):
        working = self.working_bytes()
        if working > self.config["working_hard_bytes"]:
            raise SpaceError(
                f"Working artifacts use {working} bytes, above the hard cap"
            )
        return {"working_bytes": working, "over_soft": working > self.config["working_soft_bytes"]}

    # ----------------------------------------------------------------- restic
    def _restic(self, *args, repo, password_file, check=True):
        binary = shutil.which("restic")
        if not binary:
            raise StoreError("restic is not installed")
        env = dict(os.environ, RESTIC_REPOSITORY=str(repo), RESTIC_PASSWORD_FILE=str(password_file))
        result = subprocess.run(
            [binary, *args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if check and result.returncode != 0:
            raise StoreError(f"restic {' '.join(args)} failed: {result.stderr.strip()}")
        return result

    def restic_backup(self, paths, repo, *, tags=(), password=None, qualifying=False):
        """Back up materialized paths. `qualifying` must reflect a separate physical volume."""
        repo = Path(repo)
        repo.mkdir(parents=True, exist_ok=True)
        password_file = self._path("meta", "restic-password")
        if password is None:
            password = uuid.uuid4().hex
        if not password_file.is_file():
            atomic_write(password_file, password + "\n", mode=0o600)
        self._restic("init", repo=repo, password_file=password_file, check=False)
        command = ["backup", "--json", *[str(Path(p)) for p in paths]]
        for tag in tags:
            command += ["--tag", tag]
        result = self._restic(*command, repo=repo, password_file=password_file)
        snapshot = json.loads(result.stdout.strip().splitlines()[-1])
        receipt = {
            "at": utc(),
            "repo": str(repo),
            "qualifying_physical_separation": bool(qualifying),
            "snapshot": snapshot.get("snapshot_id"),
            "files_new": snapshot.get("files_new"),
            "bytes_added": snapshot.get("data_added"),
            "tags": list(tags),
        }
        self._event("restic_backup", receipt)
        return receipt

    def restic_verify(self, repo, snapshot, expected, destination, *, manifest=None, qualifying=False):
        """Restore into an empty directory and match every manifest hash."""
        destination = Path(destination)
        if destination.exists() and any(destination.iterdir()):
            raise StoreError("Backup verification destination is not empty")
        destination.mkdir(parents=True, exist_ok=True)
        password_file = self._path("meta", "restic-password")
        self._restic(
            "restore", snapshot, "--target", str(destination),
            repo=repo, password_file=password_file,
        )
        matches = {}
        index = {}
        for path in destination.rglob("*"):
            if path.is_file():
                index[str(path.relative_to(destination))] = path
                index.setdefault(path.name, path)
        for rel, sha in expected.items():
            path = index.get(rel) or index.get(Path(rel).name)
            matches[rel] = path is not None and sha256_file(path) == sha
        receipt = {
            "at": utc(),
            "repo": str(repo),
            "snapshot": snapshot,
            "manifest": manifest,
            "qualifying_physical_separation": bool(qualifying),
            "files": len(expected),
            "matches": matches,
            "ok": all(matches.values()),
        }
        if receipt["ok"] and qualifying:
            with self._lock:
                self.db.executemany(
                    "INSERT OR REPLACE INTO backup_copies"
                    "(manifest, sha, repo, snapshot, qualifying, verified)"
                    " VALUES(?,?,?,?,?,?)",
                    [
                        (manifest or "", sha, str(repo), snapshot, 1, time.time())
                        for sha in set(expected.values())
                    ],
                )
                self.db.commit()
        self._event("restic_verify", receipt)
        if not receipt["ok"]:
            raise StoreError("Restored backup differs from the manifest")
        return receipt

    def independent_copies(self, sha):
        row = self.db.execute(
            "SELECT COUNT(DISTINCT repo || ':' || snapshot) c FROM backup_copies"
            " WHERE sha=? AND qualifying=1",
            (sha,),
        ).fetchone()
        return row["c"] if row else 0

    def restic_forget(self, repo, *, keep_tags=("published", "pinned")):
        password_file = self._path("meta", "restic-password")
        retention = self.config["restic"]["retention"]
        command = [
            "forget",
            "--keep-daily", str(retention["daily"]),
            "--keep-weekly", str(retention["weekly"]),
            "--keep-monthly", str(retention["monthly"]),
        ]
        for tag in keep_tags:
            command += ["--keep-tag", tag]
        result = self._restic(*command, repo=repo, password_file=password_file)
        self._event("restic_forget", {"repo": str(repo), "output": result.stdout[-2000:]})
        return result.stdout


def body_name(path, sha):
    """Recover a manifest name from its on-disk path during index loss."""
    return path.parent.name.replace("__", "/")


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def inventory_tree(root, *, include_private=True, skip=()):
    """Logical, allocated, APFS-private and free-space receipt for an arbitrary tree."""
    root = Path(root)
    skip = tuple(Path(s) for s in skip)
    logical = 0
    allocated = 0
    private = 0
    files = 0
    seen = set()
    per_top = Counter()
    private_top = Counter()
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if (Path(base) / d) not in skip and d != ".git"]
        for item in names:
            path = Path(base) / item
            try:
                st = path.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            files += 1
            logical += st.st_size
            key = (st.st_dev, st.st_ino)
            if key not in seen:
                seen.add(key)
                allocated += st.st_blocks * 512
                if include_private:
                    value = apfs_private_bytes(path)
                    if value is not None:
                        private += value
                        private_top[path.relative_to(root).parts[0]] += value
            try:
                per_top[path.relative_to(root).parts[0]] += st.st_size
            except (ValueError, IndexError):
                pass
    usage = shutil.disk_usage(root)
    return {
        "root": str(root),
        "as_of": utc(),
        "files": files,
        "logical_bytes": logical,
        "allocated_bytes_unique_inode": allocated,
        "apfs_private_bytes": private if include_private else None,
        "top_level_logical": dict(per_top.most_common()),
        "top_level_apfs_private": dict(private_top.most_common()) if include_private else None,
        "free_bytes": usage.free,
        "volume_total_bytes": usage.total,
        "interpretation": (
            "Logical bytes count file contents once per name. Allocated bytes count each "
            "inode once. APFS private allocation excludes shared clone extents and can "
            "include inodes hard-linked outside the tree. None of the three is an exact "
            "deletion forecast; free space is the observed volume value."
        ),
    }
