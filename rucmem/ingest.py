"""Build phase (design doc §4): raw store ingestion. Zero API tokens by construction."""
from __future__ import annotations

import sys
import time

from psycopg.rows import tuple_row

from .chunker import chunk_session
from .config import CFG
from .dataset import load_raw
from .db import connect


def ingest() -> None:
    data = load_raw()
    t0 = time.time()
    with connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT session_id FROM rawstore.sessions")
        known = {r[0] for r in cur.fetchall()}
        cur.execute("SELECT question_id FROM rawstore.questions")
        known_q = {r[0] for r in cur.fetchall()}

        n_sessions = n_msgs = n_chunks = 0
        for qi, item in enumerate(data):
            qid = item["question_id"]
            if qid not in known_q:
                cur.execute(
                    "INSERT INTO rawstore.questions VALUES (%s,%s,%s,%s,%s,%s)",
                    (
                        qid,
                        item["question_type"],
                        item["question"],
                        str(item["answer"]),
                        item["question_date"],
                        item.get("answer_session_ids", []),
                    ),
                )
            # haystack rows are inserted after their sessions exist (FK order)

            for sid, date, sess in zip(
                item["haystack_session_ids"], item["haystack_dates"], item["haystack_sessions"]
            ):
                if sid in known:
                    continue
                known.add(sid)
                n_sessions += 1
                cur.execute(
                    "INSERT INTO rawstore.sessions (session_id, n_turns) VALUES (%s,%s)",
                    (sid, len(sess)),
                )
                cur.executemany(
                    "INSERT INTO rawstore.messages (session_id, turn_idx, role, content)"
                    " VALUES (%s,%s,%s,%s)",
                    [(sid, i, t["role"], t["content"]) for i, t in enumerate(sess)],
                )
                n_msgs += len(sess)
                rows = chunk_session(sess)
                cur.executemany(
                    "INSERT INTO rawstore.chunks (session_id, turn_start, turn_end, content)"
                    " VALUES (%s,%s,%s,%s)",
                    [(sid, a, b, c) for a, b, c in rows],
                )
                n_chunks += len(rows)

            if qid not in known_q:
                cur.executemany(
                    "INSERT INTO rawstore.haystacks (question_id, position, session_id, session_date)"
                    " VALUES (%s,%s,%s,%s)",
                    [
                        (qid, pos, sid, date)
                        for pos, (sid, date) in enumerate(
                            zip(item["haystack_session_ids"], item["haystack_dates"])
                        )
                    ],
                )
                known_q.add(qid)

            if (qi + 1) % 25 == 0:
                conn.commit()
                print(
                    f"ingest: {qi + 1}/{len(data)} questions | +{n_sessions} sessions"
                    f" +{n_msgs} msgs +{n_chunks} chunks | {time.time() - t0:.0f}s",
                    flush=True,
                )
        conn.commit()
    print(f"ingest done: +{n_sessions} sessions, +{n_msgs} messages, +{n_chunks} chunks")


def embed_missing(kind: str, batch: int = 2048) -> None:
    """Fill embeddings for rows where embedding IS NULL. Resumable.

    Write-back uses COPY into a temp table + one UPDATE...FROM per batch, which
    is an order of magnitude faster than per-row UPDATEs at this scale.
    """
    from .config import CFG
    from .embedder import embed_passages

    table = {"messages": "rawstore.messages", "chunks": "rawstore.chunks"}[kind]
    done = 0
    t0 = time.time()
    with connect() as conn:
        conn.row_factory = tuple_row
        conn.execute(
            f"CREATE TEMP TABLE _emb (id BIGINT PRIMARY KEY, v vector({CFG.embed_dim}))"
        )
        while True:
            cur = conn.execute(
                f"SELECT id, content FROM {table} WHERE embedding IS NULL ORDER BY id LIMIT %s",
                (batch,),
            )
            rows = cur.fetchall()
            if not rows:
                break
            vecs = embed_passages([r[1] for r in rows], batch_size=256)
            with conn.cursor() as cu:
                cu.execute("TRUNCATE _emb")
                with cu.copy("COPY _emb (id, v) FROM STDIN") as copy:
                    for (rid, _), v in zip(rows, vecs):
                        copy.write_row((rid, str(list(map(float, v)))))
                cu.execute(f"UPDATE {table} t SET embedding = e.v FROM _emb e WHERE t.id = e.id")
            conn.commit()
            done += len(rows)
            rate = done / max(time.time() - t0, 1e-9)
            print(f"embed {kind}: {done} rows ({rate:.0f}/s)", flush=True)
    print(f"embed {kind} complete: {done} rows in {time.time() - t0:.0f}s")


def stats() -> None:
    with connect() as conn:
        for label, sql in [
            ("questions", "SELECT count(*) FROM rawstore.questions"),
            ("sessions", "SELECT count(*) FROM rawstore.sessions"),
            ("messages", "SELECT count(*) FROM rawstore.messages"),
            ("messages embedded", "SELECT count(*) FROM rawstore.messages WHERE embedding IS NOT NULL"),
            ("chunks", "SELECT count(*) FROM rawstore.chunks"),
            ("chunks embedded", "SELECT count(*) FROM rawstore.chunks WHERE embedding IS NOT NULL"),
        ]:
            print(f"{label:22s} {conn.execute(sql).fetchone()[0]}")


if __name__ == "__main__":
    ingest() if len(sys.argv) < 2 else embed_missing(sys.argv[1])
