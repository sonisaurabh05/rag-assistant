"""Local dense index: fastembed embeddings + SQLite storage, no external services.

Same interface as the Pinecone VectorStore. Vectors are scoped per tenant and filtered
with the same metadata filter ($and / $eq / $in), evaluated in-process with numpy.
"""

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import EMBED_BATCH_SIZE, LOCAL_EMBED_MODEL, LOCAL_VECTOR_DB as VECTOR_DB_URL


def _matches(meta: Dict[str, Any], flt: Optional[Dict[str, Any]]) -> bool:
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(_matches(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(_matches(meta, c) for c in cond):
                return False
        else:
            value = meta.get(key)
            if isinstance(cond, dict):
                for op, arg in cond.items():
                    if op == "$eq" and value != arg:
                        return False
                    if op == "$in" and value not in arg:
                        return False
                    if op == "$ne" and value == arg:
                        return False
            elif value != cond:
                return False
    return True


class LocalVectorStore:
    def __init__(self):
        from fastembed import TextEmbedding  # lazy import

        self._embedder = TextEmbedding(LOCAL_EMBED_MODEL)
        self._embed_lock = threading.Lock()
        self._lock = threading.Lock()
        self._pg = VECTOR_DB_URL.startswith(("postgres://", "postgresql://"))
        if self._pg:  # durable: vectors live in the same PostgreSQL as everything else
            import psycopg

            self._ph = "%s"
            self._db = psycopg.connect(VECTOR_DB_URL, autocommit=True)
            ddl = ("CREATE TABLE IF NOT EXISTS vectors (tenant_id INTEGER NOT NULL, id TEXT NOT NULL, "
                   "vec BYTEA NOT NULL, meta TEXT NOT NULL, PRIMARY KEY (tenant_id, id))")
        else:
            Path(VECTOR_DB_URL).parent.mkdir(parents=True, exist_ok=True)
            self._ph = "?"
            self._db = sqlite3.connect(VECTOR_DB_URL, check_same_thread=False)
            self._db.execute("PRAGMA journal_mode=WAL")
            ddl = ("CREATE TABLE IF NOT EXISTS vectors (tenant_id INTEGER NOT NULL, id TEXT NOT NULL, "
                   "vec BLOB NOT NULL, meta TEXT NOT NULL, PRIMARY KEY (tenant_id, id))")
        with self._lock:
            self._exec(ddl)

    def _exec(self, sql, params=(), many=False):
        sql = sql.replace("?", self._ph)
        cur = self._db.cursor()
        try:
            (cur.executemany if many else cur.execute)(sql, params)
            rows = cur.fetchall() if cur.description else []
        finally:
            cur.close()
        if not self._pg:
            self._db.commit()
        return rows

    # -- embeddings ---------------------------------------------------------
    def _embed(self, texts: List[str]) -> List[List[float]]:
        with self._embed_lock:
            return [v.astype(float).tolist() for v in self._embedder.embed(texts)]

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._embed(texts[i:i + EMBED_BATCH_SIZE]))
        return vectors

    # -- writes -------------------------------------------------------------
    def upsert(self, tenant_id: int, vectors: List[Dict[str, Any]]) -> None:
        rows = [
            (tenant_id, v["id"], np.asarray(v["values"], dtype=np.float32).tobytes(), json.dumps(v.get("metadata") or {}))
            for v in vectors
        ]
        with self._lock:
            self._exec("INSERT INTO vectors (tenant_id, id, vec, meta) VALUES (?, ?, ?, ?) "
                       "ON CONFLICT (tenant_id, id) DO UPDATE SET vec = EXCLUDED.vec, meta = EXCLUDED.meta"
                       if self._pg else
                       "INSERT OR REPLACE INTO vectors (tenant_id, id, vec, meta) VALUES (?, ?, ?, ?)", rows, many=True)

    def delete_ids(self, tenant_id: int, ids: List[str]) -> None:
        with self._lock:
            self._exec("DELETE FROM vectors WHERE tenant_id = ? AND id = ?", [(tenant_id, i) for i in ids], many=True)

    # -- reads --------------------------------------------------------------
    def query(self, tenant_id: int, vector: List[float], top_k: int,
              metadata_filter: Optional[Dict[str, Any]]) -> List[Tuple[str, float, Dict[str, Any]]]:
        with self._lock:
            rows = self._exec("SELECT id, vec, meta FROM vectors WHERE tenant_id = ?", (tenant_id,))
        kept = []
        for cid, blob, meta_json in rows:
            meta = json.loads(meta_json)
            if _matches(meta, metadata_filter):
                kept.append((cid, np.frombuffer(bytes(blob), dtype=np.float32), meta))
        if not kept:
            return []
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        mat = np.vstack([k[1] for k in kept])
        mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        scores = mat @ q
        order = np.argsort(-scores)[:top_k]
        return [(kept[i][0], float(scores[i]), kept[i][2]) for i in order]

    def count(self) -> int:
        with self._lock:
            return self._exec("SELECT COUNT(*) FROM vectors")[0][0]
