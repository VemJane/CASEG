"""Profile-scoped raw-turn KV and provenance manifests, separate from the graph."""
from __future__ import annotations

from hashlib import sha256
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


class SourceArchive:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS turns(profile_id TEXT,turn_id TEXT,payload TEXT NOT NULL,PRIMARY KEY(profile_id,turn_id))")
            db.execute("CREATE TABLE IF NOT EXISTS tombstones(profile_id TEXT,source_id TEXT,PRIMARY KEY(profile_id,source_id))")
            db.execute("CREATE TABLE IF NOT EXISTS bundles(profile_id TEXT,bundle_id TEXT,payload TEXT NOT NULL,PRIMARY KEY(profile_id,bundle_id))")
            db.execute("CREATE TABLE IF NOT EXISTS processed(profile_id TEXT,turn_id TEXT,PRIMARY KEY(profile_id,turn_id))")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                yield db
        finally:
            db.close()

    def capture(self, profile_id, session_id, event, created_at):
        """Archive one permitted final transcript or the confirmed portion of playback."""
        user = event["speaker"] == "user"
        if user:
            if event["status"] != "final":
                return None
        elif event["speaker"] != "agent" or event["status"] not in {"played_partial", "played_complete"}:
            return None
        if event.get("_waiting_feedback") or not event["text"].strip():
            return None
        key = "capture-" + sha256((session_id + event["event_id"]).encode()).hexdigest()[:28]
        if self.blocked(profile_id, key):
            return None
        message = dict(id=event["event_id"], profileId=profile_id, sessionId=session_id,
                       turnId=key, role="user" if user else "assistant", text=event["text"],
                       source="voice", createdAt=created_at, textSource=event.get("text_source"),
                       contextEventId=event["event_id"], contextEventSeq=event["event_seq"],
                       playbackStatus=event["status"])
        empty = dict(message, id="empty-" + key, text="", role="assistant" if user else "user")
        self.put(profile_id, key, dict(sessionId=session_id, userMessage=message if user else empty,
                                       assistantMessage=empty if user else message))
        return key

    def put(self, profile_id: str, turn_id: str, payload: dict) -> None:
        with self.connect() as db:
            if db.execute("SELECT 1 FROM tombstones WHERE profile_id=? AND source_id IN (?, '*')", (profile_id, turn_id)).fetchone():
                return
            existing = db.execute("SELECT payload FROM turns WHERE profile_id=? AND turn_id=?", (profile_id, turn_id)).fetchone()
            text = json.dumps(payload, ensure_ascii=False)
            if existing and existing[0] != text:
                previous = json.loads(existing[0])
                comparable = json.loads(text)
                for name in ("userMessage", "assistantMessage"):
                    # Old archives lack per-message sessionId. Accept only this
                    # additive metadata migration; dialogue text stays immutable.
                    if "sessionId" not in previous.get(name, {}):
                        comparable.get(name, {}).pop("sessionId", None)
                if previous != comparable:
                    raise ValueError("turnId already identifies different archived content")
                db.execute("UPDATE turns SET payload=? WHERE profile_id=? AND turn_id=?", (text, profile_id, turn_id))
            db.execute("INSERT OR IGNORE INTO turns VALUES(?,?,?)", (profile_id, turn_id, text))

    def get(self, profile_id: str, turn_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM turns WHERE profile_id=? AND turn_id=?", (profile_id, turn_id)).fetchone()
            processed = bool(db.execute("SELECT 1 FROM processed WHERE profile_id=? AND turn_id=?", (profile_id, turn_id)).fetchone())
        return {**json.loads(row[0]), "processed": processed} if row else None

    def mark_processed(self, profile_id: str, turn_id: str) -> None:
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO processed VALUES(?,?)", (profile_id, turn_id))

    def visible_turns(self, profile_id: str, session_id: str | None = None, limit: int | None = None) -> list[dict]:
        """Read complete conversation history, scoped and tombstone filtered."""
        with self.connect() as db:
            sql = "SELECT t.turn_id,t.payload FROM turns t WHERE t.profile_id=? AND NOT EXISTS (SELECT 1 FROM tombstones x WHERE x.profile_id=t.profile_id AND x.source_id IN (t.turn_id,'*'))"
            params = [profile_id]
            if session_id is not None:
                sql += " AND json_extract(t.payload,'$.sessionId')=?"
                params.append(session_id)
            sql += " ORDER BY t.rowid" + (" DESC LIMIT ?" if limit is not None else "")
            if limit is not None:
                params.append(max(1, min(limit, 100)))
            rows = db.execute(sql, params).fetchall()
        return [{"turnId": row[0], **json.loads(row[1])} for row in rows]

    def forget(self, profile_id: str, turn_ids: list[str], *, delete_raw: bool = False) -> None:
        with self.connect() as db:
            db.executemany("INSERT OR IGNORE INTO tombstones VALUES(?,?)", [(profile_id, x) for x in turn_ids])
            if delete_raw:
                db.executemany("DELETE FROM turns WHERE profile_id=? AND turn_id=?", [(profile_id, x) for x in turn_ids])

    def blocked(self, profile_id: str, turn_id: str) -> bool:
        with self.connect() as db:
            return bool(db.execute("SELECT 1 FROM tombstones WHERE profile_id=? AND source_id IN (?, '*')", (profile_id, turn_id)).fetchone())

    def clear(self, profile_id: str) -> None:
        with self.connect() as db:
            ids = [row[0] for row in db.execute("SELECT turn_id FROM turns WHERE profile_id=?", (profile_id,))]
            db.executemany("INSERT OR IGNORE INTO tombstones VALUES(?,?)", [(profile_id, x) for x in ids])
            db.execute("DELETE FROM turns WHERE profile_id=?", (profile_id,))
            db.execute("DELETE FROM bundles WHERE profile_id=?", (profile_id,))

    def put_bundle(self, profile_id: str, bundle_id: str, turn_ids: list[str], parent_bundle_ids: list[str] | None = None) -> None:
        payload = {"sourceTurnIds": sorted(set(turn_ids)), "parentBundleIds": sorted(set(parent_bundle_ids or []))}
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO bundles VALUES(?,?,?)", (profile_id, bundle_id, json.dumps(payload)))

    def get_bundle(self, profile_id: str, bundle_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM bundles WHERE profile_id=? AND bundle_id=?", (profile_id, bundle_id)).fetchone()
        return {"id": bundle_id, **json.loads(row[0])} if row else None

    def bundle_turn_ids(self, profile_id: str, bundle_id: str) -> list[str]:
        visited, turns, queue = set(), set(), [bundle_id]
        while queue:
            key = queue.pop()
            if key in visited:
                continue
            visited.add(key)
            bundle = self.get_bundle(profile_id, key)
            if bundle:
                turns.update(bundle["sourceTurnIds"])
                queue.extend(bundle["parentBundleIds"])
        return sorted(turns)

    def count(self, profile_id: str) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM turns WHERE profile_id=?", (profile_id,)).fetchone()[0]
