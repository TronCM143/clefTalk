"""Personalised speech memory for ClefTalk V3.

Stores user-confirmed recordings (and reproducible augmentation recipes) together with
their Wav2Vec2 embeddings in SQLite, and scores a new utterance against them with
nearest-neighbour cosine similarity.

Learning safeguard: rows are only ever added through `add_confirmed()`, which the app
calls when the user or caregiver explicitly confirms or types the intended expression.
Predictions themselves are never stored as labels.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from speech_recognizer import category_for, normalize

# Subtracted from an augmented copy's similarity (0 = treated like a real recording). The evaluation
# showed any discount comparable to the right-vs-wrong similarity gap simply switches augmentation off.
AUGMENTED_PENALTY = 0.0
# Open-set memory scoring (calibrated by evaluate_personalization.py on centred embeddings):
# BACKGROUND is the similarity a recording of a *different* expression typically reaches. Expressions the
# user has not taught yet receive this background credit instead of zero, so a not-yet-taught word is not
# drowned out by the nearest taught one; memory only takes over when a match clearly beats the background.
MEMORY_BACKGROUND = 0.66
MEMORY_TEMPERATURE = 0.06
CONFIDENCE_SCALE = 0.03          # only for the displayed/logged confidence value


def now():
    return datetime.now(timezone.utc).isoformat()


def to_blob(v):
    return np.asarray(v, dtype=np.float16).tobytes()


def from_blob(b):
    return np.frombuffer(b, dtype=np.float16).astype(np.float32)


# --------------------------------------------------------------------------- scoring
@dataclass
class MemoryResult:
    best_similarity: np.ndarray   # per requested expression, nan when it has no examples
    relative: np.ndarray          # [0,1] memory support per expression (untaught -> background credit)
    confidence: float             # how clearly the nearest memory beats the background (0..1)
    nearest_expression: int | None
    active: bool = False          # False when the memory is empty (fusion then ignores it)


class MemoryIndex:
    """Immutable in-RAM matrix of embeddings; rebuilt whenever the memory changes."""

    def __init__(self, expression_ids, embeddings, augmented):
        self.expression_ids = np.asarray(expression_ids, dtype=np.int64)
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.embeddings = embeddings.reshape(len(self.expression_ids), -1) if len(self.expression_ids) else embeddings.reshape(0, 0)
        self.penalty = np.where(np.asarray(augmented, dtype=bool), AUGMENTED_PENALTY, 0.0).astype(np.float32)

    def __len__(self):
        return len(self.expression_ids)

    def score(self, query, expression_ids):
        expression_ids = np.asarray(expression_ids, dtype=np.int64)
        best = np.full(len(expression_ids), np.nan, dtype=np.float32)
        if len(self) and len(expression_ids):
            sims = (self.embeddings @ np.asarray(query, dtype=np.float32)) - self.penalty
            position = {int(e): i for i, e in enumerate(expression_ids)}
            for e, s in zip(self.expression_ids, sims):
                i = position.get(int(e))
                if i is not None and not (best[i] >= s):
                    best[i] = s
        return memory_result(best, expression_ids)


def memory_result(best, expression_ids=None, temperature=None, background=None, scale=None, open_set=True):
    """Turn per-expression best similarities into memory support in [0, 1].

    open_set=True: untaught expressions are scored as if their best match were `background`.
    open_set=False: untaught expressions get 0 (kept only for the evaluation's comparison)."""
    temperature = MEMORY_TEMPERATURE if temperature is None else temperature
    background = MEMORY_BACKGROUND if background is None else background
    scale = CONFIDENCE_SCALE if scale is None else scale
    best = np.asarray(best, dtype=np.float32)
    has = np.isfinite(best)
    relative = np.zeros_like(best)
    if not has.any():
        return MemoryResult(best, relative, 0.0, None, False)
    top = float(best[has].max())
    anchor = max(top, background) if open_set else top
    relative[has] = np.exp((best[has] - anchor) / temperature)
    if open_set:
        relative[~has] = np.exp((background - anchor) / temperature)
    confidence = float(1 / (1 + np.exp(-(top - background) / scale)))
    nearest = int(np.nanargmax(best))
    return MemoryResult(best, relative, confidence,
                        int(expression_ids[nearest]) if expression_ids is not None else nearest, True)


# --------------------------------------------------------------------------- storage
class SpeechMemory:
    def __init__(self, db_file, audio_dir):
        self.db_file = Path(db_file)
        self.audio_dir = Path(audio_dir)
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self._index = None
        self._index_tag = None
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript("""
                CREATE TABLE IF NOT EXISTS expressions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL UNIQUE,
                    display TEXT NOT NULL,
                    category TEXT NOT NULL,
                    source TEXT NOT NULL CHECK (source IN ('base','user')),
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    expression_id INTEGER NOT NULL REFERENCES expressions(id) ON DELETE CASCADE,
                    parent_id INTEGER REFERENCES examples(id) ON DELETE CASCADE,
                    audio_file TEXT,
                    recipe_json TEXT,
                    history_id INTEGER,
                    how TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    model_tag TEXT,
                    embedding BLOB,
                    quality REAL,
                    augmented_at TEXT
                );
                CREATE INDEX IF NOT EXISTS examples_expression ON examples (expression_id);
                CREATE INDEX IF NOT EXISTS examples_parent ON examples (parent_id);
                CREATE UNIQUE INDEX IF NOT EXISTS examples_history ON examples (history_id)
                    WHERE history_id IS NOT NULL AND parent_id IS NULL;
                CREATE TABLE IF NOT EXISTS outcomes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    history_id INTEGER UNIQUE,
                    created_at TEXT NOT NULL,
                    expression_id INTEGER,
                    rank INTEGER,
                    status TEXT,
                    in_vocabulary INTEGER NOT NULL,
                    memory_examples INTEGER NOT NULL
                );
            """)

    def connect(self):
        c = sqlite3.connect(self.db_file, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        return c

    def _changed(self):
        self._index = None

    # ---------------- vocabulary ----------------
    def seed_base(self, labels):
        """Insert the original vocabulary once; never re-activates expressions the user removed."""
        with self.lock, self.connect() as c:
            t = now()
            for category, text in labels:
                c.execute("""INSERT OR IGNORE INTO expressions (text, display, category, source, created_at, updated_at)
                             VALUES (?, ?, ?, 'base', ?, ?)""", (normalize(text), normalize(text), category, t, t))

    def expressions(self, include_inactive=False):
        with self.connect() as c:
            rows = c.execute(f"""
                SELECT e.*,
                  (SELECT COUNT(*) FROM examples x WHERE x.expression_id=e.id AND x.parent_id IS NULL) AS recordings,
                  (SELECT COUNT(*) FROM examples x WHERE x.expression_id=e.id AND x.parent_id IS NOT NULL) AS augmented
                FROM expressions e {'' if include_inactive else 'WHERE e.active=1'}
                ORDER BY e.category, e.text""").fetchall()
        return [dict(r) for r in rows]

    def expression(self, expression_id=None, text=None):
        with self.connect() as c:
            if expression_id is not None:
                row = c.execute("SELECT * FROM expressions WHERE id=?", (expression_id,)).fetchone()
            else:
                row = c.execute("SELECT * FROM expressions WHERE text=?", (normalize(text),)).fetchone()
        return dict(row) if row else None

    def add_expression(self, display, category=None):
        """Add (or re-activate) an expression. Returns (row, created)."""
        display = ' '.join(str(display).split())
        text = normalize(display)
        if any(ch.isdigit() for ch in display):
            raise ValueError('Spell numbers as words (for example "two" instead of "2")')
        if not text or len(display) > 120:
            raise ValueError('Enter a word or phrase (letters only, up to 120 characters)')
        with self.lock, self.connect() as c:
            row = c.execute("SELECT * FROM expressions WHERE text=?", (text,)).fetchone()
            t = now()
            if row:
                if not row['active']:
                    c.execute("UPDATE expressions SET active=1, updated_at=? WHERE id=?", (t, row['id']))
                    self._changed()
                return dict(c.execute("SELECT * FROM expressions WHERE id=?", (row['id'],)).fetchone()), False
            cur = c.execute("""INSERT INTO expressions (text, display, category, source, created_at, updated_at)
                               VALUES (?, ?, ?, 'user', ?, ?)""",
                            (text, display, category or category_for(text), t, t))
            self._changed()
            return dict(c.execute("SELECT * FROM expressions WHERE id=?", (cur.lastrowid,)).fetchone()), True

    def set_active(self, expression_id, active):
        with self.lock, self.connect() as c:
            n = c.execute("UPDATE expressions SET active=?, updated_at=? WHERE id=?",
                          (int(bool(active)), now(), expression_id)).rowcount
            self._changed()
        if not n:
            raise KeyError('Expression not found')

    def delete_expression(self, expression_id):
        """User expressions are deleted with their recordings; base ones are only hidden."""
        row = self.expression(expression_id)
        if not row:
            raise KeyError('Expression not found')
        if row['source'] == 'base':
            self.set_active(expression_id, False)
            return 'hidden'
        files = self._audio_files("expression_id=?", (expression_id,))
        with self.lock, self.connect() as c:
            c.execute("DELETE FROM expressions WHERE id=?", (expression_id,))
            self._changed()
        self._unlink(files)
        return 'deleted'

    # ---------------- examples ----------------
    def add_confirmed(self, expression_id, source_audio, embedding, model_tag, history_id=None, how='confirmed'):
        """Store a user-confirmed recording. Re-confirming the same history item relabels it instead."""
        if how not in ('confirmed', 'corrected', 'typed', 'imported'):
            raise ValueError('Invalid confirmation type')
        with self.lock, self.connect() as c:
            if history_id is not None:
                old = c.execute("SELECT id FROM examples WHERE history_id=? AND parent_id IS NULL",
                                (history_id,)).fetchone()
                if old:
                    self.relabel(old['id'], expression_id, how=how)
                    return old['id'], False
            name = f"{uuid.uuid4().hex}.wav"
            shutil.copyfile(source_audio, self.audio_dir / name)
            cur = c.execute("""INSERT INTO examples (expression_id, audio_file, history_id, how, created_at, model_tag, embedding)
                               VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (expression_id, name, history_id, how, now(), model_tag, to_blob(embedding)))
            c.execute("UPDATE expressions SET active=1, updated_at=? WHERE id=?", (now(), expression_id))
            self._changed()
            return cur.lastrowid, True

    def relabel(self, example_id, expression_id, how='corrected'):
        """Move a learned recording (and its augmentations) to a different expression."""
        with self.lock, self.connect() as c:
            n = c.execute("UPDATE examples SET expression_id=?, how=? WHERE id=? AND parent_id IS NULL",
                          (expression_id, how, example_id)).rowcount
            if not n:
                raise KeyError('Recording not found')
            c.execute("UPDATE examples SET expression_id=? WHERE parent_id=?", (expression_id, example_id))
            self._changed()

    def delete_example(self, example_id):
        files = self._audio_files("id=? AND parent_id IS NULL", (example_id,))
        with self.lock, self.connect() as c:
            n = c.execute("DELETE FROM examples WHERE id=? AND parent_id IS NULL", (example_id,)).rowcount
            self._changed()
        if not n:
            raise KeyError('Recording not found')
        self._unlink(files)

    def examples(self, expression_id):
        with self.connect() as c:
            rows = c.execute("""
                SELECT x.id, x.how, x.created_at, x.history_id, x.augmented_at,
                  (SELECT COUNT(*) FROM examples a WHERE a.parent_id=x.id) AS augmented
                FROM examples x WHERE x.expression_id=? AND x.parent_id IS NULL ORDER BY x.id DESC""",
                             (expression_id,)).fetchall()
        return [dict(r) for r in rows]

    def example_audio(self, example_id):
        with self.connect() as c:
            row = c.execute("SELECT audio_file FROM examples WHERE id=? AND parent_id IS NULL",
                            (example_id,)).fetchone()
        if not row or not row['audio_file'] or Path(row['audio_file']).name != row['audio_file']:
            raise KeyError('Recording not found')
        path = self.audio_dir / row['audio_file']
        if not path.is_file():
            raise KeyError('Recording audio is missing')
        return path

    def example_history_id(self, example_id):
        with self.connect() as c:
            row = c.execute("SELECT history_id FROM examples WHERE id=? AND parent_id IS NULL", (example_id,)).fetchone()
        return row["history_id"] if row else None

    def history_example(self, history_id):
        with self.connect() as c:
            row = c.execute("""SELECT x.id, x.expression_id, e.text, e.display FROM examples x
                               JOIN expressions e ON e.id=x.expression_id
                               WHERE x.history_id=? AND x.parent_id IS NULL""", (history_id,)).fetchone()
        return dict(row) if row else None

    def _audio_files(self, where, args):
        with self.connect() as c:
            return [r[0] for r in c.execute(f"SELECT audio_file FROM examples WHERE {where} AND audio_file IS NOT NULL", args)]

    def _unlink(self, files):
        for name in files:
            if Path(name).name == name:
                try:
                    (self.audio_dir / name).unlink(missing_ok=True)
                except OSError:
                    pass   # still open (e.g. being played); sweep_orphans() removes it later

    def sweep_orphans(self):
        """Delete learned audio files no longer referenced by any example."""
        with self.connect() as c:
            used = {r[0] for r in c.execute("SELECT audio_file FROM examples WHERE audio_file IS NOT NULL")}
        removed = 0
        for f in self.audio_dir.glob("*.wav"):
            if f.name not in used:
                try:
                    f.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    # ---------------- resets (Vocabulary > Settings) ----------------
    def clear_learning(self):
        """Forget every learned recording, its variants and the accuracy log. Vocabulary is kept.
        Returns the history ids that were learned (so the app can clear their confirmations)."""
        files = self._audio_files("1=1", ())
        with self.lock, self.connect() as c:
            history_ids = [r[0] for r in c.execute(
                "SELECT history_id FROM examples WHERE parent_id IS NULL AND history_id IS NOT NULL")]
            n = len(history_ids) + c.execute(
                "SELECT COUNT(*) FROM examples WHERE parent_id IS NULL AND history_id IS NULL").fetchone()[0]
            c.execute("DELETE FROM examples")      # recordings and their variants
            c.execute("DELETE FROM outcomes")
            self._changed()
        self._unlink(files)
        self.sweep_orphans()
        return n, history_ids

    def clear_augmented(self):
        """Delete augmented variants; the background worker regenerates them while idle."""
        with self.lock, self.connect() as c:
            n = c.execute("DELETE FROM examples WHERE parent_id IS NOT NULL").rowcount
            c.execute("UPDATE examples SET augmented_at=NULL WHERE parent_id IS NULL")
            self._changed()
        return n

    def clear_outcomes(self):
        with self.lock, self.connect() as c:
            n = c.execute("DELETE FROM outcomes").rowcount
        return n

    def detach_history(self, history_ids=None):
        """The history list was cleared: learned recordings keep their own audio copy."""
        with self.lock, self.connect() as c:
            if history_ids is None:
                c.execute("UPDATE examples SET history_id=NULL")
            else:
                c.executemany("UPDATE examples SET history_id=NULL WHERE history_id=?",
                              [(h,) for h in history_ids])

    def reset_vocabulary(self):
        """Delete user-added expressions (with their learned recordings) and restore hidden base ones.
        Returns (deleted, restored, history ids whose confirmation was removed)."""
        files = self._audio_files("expression_id IN (SELECT id FROM expressions WHERE source='user')", ())
        with self.lock, self.connect() as c:
            history_ids = [r[0] for r in c.execute("""
                SELECT history_id FROM examples WHERE parent_id IS NULL AND history_id IS NOT NULL
                  AND expression_id IN (SELECT id FROM expressions WHERE source='user')""")]
            c.execute("DELETE FROM outcomes WHERE expression_id IN (SELECT id FROM expressions WHERE source='user')")
            deleted = c.execute("DELETE FROM expressions WHERE source='user'").rowcount
            restored = c.execute("UPDATE expressions SET active=1, updated_at=? WHERE active=0", (now(),)).rowcount
            self._changed()
        self._unlink(files)
        return deleted, restored, history_ids

    def storage(self):
        with self.connect() as c:
            q = lambda sql: c.execute(sql).fetchone()[0]
            info = dict(
                learned_recordings=q("SELECT COUNT(*) FROM examples WHERE parent_id IS NULL"),
                augmented=q("SELECT COUNT(*) FROM examples WHERE parent_id IS NOT NULL"),
                outcomes=q("SELECT COUNT(*) FROM outcomes"),
                user_expressions=q("SELECT COUNT(*) FROM expressions WHERE source='user'"),
                hidden_expressions=q("SELECT COUNT(*) FROM expressions WHERE active=0"),
            )
        info["learned_bytes"] = sum(f.stat().st_size for f in self.audio_dir.glob("*.wav") if f.is_file())
        return info

    # ---------------- background work queue ----------------
    def next_to_augment(self):
        with self.connect() as c:
            row = c.execute("""SELECT x.id, x.expression_id, x.audio_file, x.embedding FROM examples x
                               WHERE x.parent_id IS NULL AND x.augmented_at IS NULL ORDER BY x.id LIMIT 1""").fetchone()
        return dict(row) if row else None

    def add_augmented(self, parent_id, recipe, embedding, model_tag, quality):
        with self.lock, self.connect() as c:
            parent = c.execute("SELECT expression_id FROM examples WHERE id=? AND parent_id IS NULL", (parent_id,)).fetchone()
            if not parent:
                return None      # parent was deleted while we were working
            cur = c.execute("""INSERT INTO examples (expression_id, parent_id, recipe_json, how, created_at, model_tag, embedding, quality)
                               VALUES (?, ?, ?, 'augmented', ?, ?, ?, ?)""",
                            (parent['expression_id'], parent_id, json.dumps(recipe), now(), model_tag,
                             to_blob(embedding), float(quality)))
            self._changed()
            return cur.lastrowid

    def mark_augmented(self, parent_id):
        with self.lock, self.connect() as c:
            c.execute("UPDATE examples SET augmented_at=? WHERE id=?", (now(), parent_id))

    def stale(self, model_tag, limit=1):
        """Examples embedded by a different model (e.g. after deploying a new fine-tune)."""
        with self.connect() as c:
            rows = c.execute("""SELECT x.id, x.parent_id, x.audio_file, x.recipe_json,
                                  (SELECT p.audio_file FROM examples p WHERE p.id=x.parent_id) AS parent_audio
                                FROM examples x WHERE x.model_tag IS NOT ? AND x.model_tag IS NOT 'unusable'
                                ORDER BY x.parent_id IS NOT NULL, x.id LIMIT ?""",
                             (model_tag, limit)).fetchall()
        return [dict(r) for r in rows]

    def update_embedding(self, example_id, embedding, model_tag):
        with self.lock, self.connect() as c:
            c.execute("UPDATE examples SET embedding=?, model_tag=? WHERE id=?", (to_blob(embedding), model_tag, example_id))
            self._changed()

    # ---------------- outcomes (prequential accuracy) ----------------
    def log_outcome(self, history_id, expression_id, rank, status, in_vocabulary, memory_examples):
        with self.lock, self.connect() as c:
            c.execute("""INSERT INTO outcomes (history_id, created_at, expression_id, rank, status, in_vocabulary, memory_examples)
                         VALUES (?, ?, ?, ?, ?, ?, ?)
                         ON CONFLICT(history_id) DO UPDATE SET expression_id=excluded.expression_id, rank=excluded.rank,
                           in_vocabulary=excluded.in_vocabulary, memory_examples=excluded.memory_examples""",
                      (history_id, now(), expression_id, rank, status, int(in_vocabulary), int(memory_examples)))

    def count_examples(self, expression_id, model_tag=None):
        with self.connect() as c:
            return c.execute("SELECT COUNT(*) FROM examples WHERE expression_id=? AND parent_id IS NULL",
                             (expression_id,)).fetchone()[0]

    def stats(self, model_tag):
        with self.connect() as c:
            q = lambda sql, *a: c.execute(sql, a).fetchone()[0]
            outcomes = [dict(r) for r in c.execute("SELECT rank, in_vocabulary, memory_examples FROM outcomes ORDER BY id")]
            return dict(
                expressions=q("SELECT COUNT(*) FROM expressions WHERE active=1"),
                user_expressions=q("SELECT COUNT(*) FROM expressions WHERE active=1 AND source='user'"),
                learned_expressions=q("SELECT COUNT(DISTINCT expression_id) FROM examples WHERE parent_id IS NULL"),
                recordings=q("SELECT COUNT(*) FROM examples WHERE parent_id IS NULL"),
                augmented=q("SELECT COUNT(*) FROM examples WHERE parent_id IS NOT NULL"),
                pending_augmentation=q("SELECT COUNT(*) FROM examples WHERE parent_id IS NULL AND augmented_at IS NULL"),
                stale_embeddings=q("SELECT COUNT(*) FROM examples WHERE model_tag IS NOT ? AND model_tag IS NOT 'unusable'", model_tag),
                unusable=q("SELECT COUNT(*) FROM examples WHERE model_tag = 'unusable'"),
                outcomes=outcomes,
            )

    # ---------------- index ----------------
    def index(self, model_tag):
        with self.lock:
            if self._index is not None and self._index_tag == model_tag:
                return self._index
            with self.connect() as c:
                rows = c.execute("""SELECT x.expression_id, x.embedding, x.parent_id FROM examples x
                                    JOIN expressions e ON e.id=x.expression_id
                                    WHERE e.active=1 AND x.model_tag=? AND x.embedding IS NOT NULL""",
                                 (model_tag,)).fetchall()
            if rows:
                idx = MemoryIndex([r[0] for r in rows], np.stack([from_blob(r[1]) for r in rows]),
                                  [r[2] is not None for r in rows])
            else:
                idx = MemoryIndex([], np.zeros((0, 0), np.float32), [])
            self._index, self._index_tag = idx, model_tag
            return idx
