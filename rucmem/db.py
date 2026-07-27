"""PostgreSQL access + schema DDL (design doc §5, adapted to LongMemEval scale)."""
from __future__ import annotations

import psycopg

from .config import CFG

DDL = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rawstore;
CREATE SCHEMA IF NOT EXISTS memos;

CREATE TABLE IF NOT EXISTS rawstore.sessions (
    session_id TEXT PRIMARY KEY,
    n_turns    INT NOT NULL
);

CREATE TABLE IF NOT EXISTS rawstore.messages (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES rawstore.sessions(session_id),
    turn_idx   INT  NOT NULL,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, left(content, 60000))) STORED,
    embedding  vector({CFG.embed_dim}),
    UNIQUE (session_id, turn_idx)
);
CREATE INDEX IF NOT EXISTS messages_session_idx ON rawstore.messages (session_id);
CREATE INDEX IF NOT EXISTS messages_tsv_idx ON rawstore.messages USING gin (tsv);

CREATE TABLE IF NOT EXISTS rawstore.chunks (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES rawstore.sessions(session_id),
    turn_start INT NOT NULL,
    turn_end   INT NOT NULL,
    content    TEXT NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, left(content, 60000))) STORED,
    embedding  vector({CFG.embed_dim})
);
CREATE INDEX IF NOT EXISTS chunks_session_idx ON rawstore.chunks (session_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON rawstore.chunks USING gin (tsv);

CREATE TABLE IF NOT EXISTS rawstore.questions (
    question_id        TEXT PRIMARY KEY,
    question_type      TEXT NOT NULL,
    question           TEXT NOT NULL,
    answer             TEXT NOT NULL,
    question_date      TEXT NOT NULL,
    answer_session_ids TEXT[] NOT NULL
);

CREATE TABLE IF NOT EXISTS rawstore.haystacks (
    question_id  TEXT NOT NULL REFERENCES rawstore.questions(question_id),
    position     INT  NOT NULL,
    session_id   TEXT NOT NULL REFERENCES rawstore.sessions(session_id),
    session_date TEXT NOT NULL,
    PRIMARY KEY (question_id, position)
);
CREATE INDEX IF NOT EXISTS haystacks_session_idx ON rawstore.haystacks (session_id);

-- MemOS postgres-backend-compatible tables (memory layer, optional profile).
CREATE TABLE IF NOT EXISTS memos.memories (
    id         UUID PRIMARY KEY,
    memory     TEXT NOT NULL,
    properties JSONB NOT NULL DEFAULT '{{}}',
    embedding  vector({CFG.embed_dim}),
    user_name  TEXT NOT NULL DEFAULT 'rucmem'
);
CREATE INDEX IF NOT EXISTS memories_props_idx ON memos.memories USING gin (properties);

CREATE TABLE IF NOT EXISTS memos.edges (
    source_id UUID NOT NULL,
    target_id UUID NOT NULL,
    edge_type TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id, edge_type)
);
"""


def connect() -> psycopg.Connection:
    return psycopg.connect(CFG.dsn, autocommit=False)


def init_schema() -> None:
    with connect() as conn:
        conn.execute(DDL)
        conn.commit()
    print("schema initialised")
