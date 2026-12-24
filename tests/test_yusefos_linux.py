"""YusefOS patches of 2026-12-23: telemetry off, memory back to the OS, search log."""

import json
import os
import stat
import subprocess
import sys

import pytest

from mempalace import embedding, search_log


def _import_env(extra):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env.update(extra)
    code = "import os, mempalace; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_import_turns_ort_telemetry_off():
    assert _import_env({}) == "1"


def test_explicit_ort_telemetry_choice_wins():
    assert _import_env({"ORT_DISABLE_TELEMETRY": "0"}) == "0"


@pytest.mark.parametrize("threads,expected", [(0, 0), (3, 3)])
def test_embeddinggemma_session_has_no_arena(threads, expected):
    so = embedding._embeddinggemma_session_options(threads)
    assert so.enable_cpu_mem_arena is False
    assert so.intra_op_num_threads == expected


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_mcp_trim_uses_malloc_trim_on_linux(monkeypatch):
    from mempalace import mcp_server

    calls = []
    monkeypatch.setattr(embedding, "release_free_memory", lambda: calls.append(1) or True)
    assert mcp_server._trim_working_set() is True
    assert calls == [1]


def test_release_free_memory_is_a_noop_elsewhere(monkeypatch):
    monkeypatch.setattr(embedding.sys, "platform", "darwin")
    assert embedding.release_free_memory() is False


RESULT = {
    "results": [
        {"text": "secreto del cajón", "source_path": "/c/identidad/yusef.md", "similarity": 0.8}
    ]
}


def test_log_is_off_by_default(monkeypatch):
    monkeypatch.delenv(search_log.ENV, raising=False)
    assert search_log.record("hola", RESULT) is None


def test_log_keeps_question_and_files_but_not_text(monkeypatch, tmp_path):
    path = tmp_path / "log.jsonl"
    monkeypatch.setenv(search_log.ENV, str(path))
    log_id = search_log.record("¿quién es Yusef?", RESULT, seconds=1.234)
    assert search_log.main([log_id, "yusef.md"]) == 0
    first, mark = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert first["id"] == log_id == mark["mark"]
    assert first["query"] == "¿quién es Yusef?"
    assert first["files"][0]["path"] == "/c/identidad/yusef.md"
    assert mark["served"] == "yusef.md"
    assert "secreto" not in path.read_text(encoding="utf-8")
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_broken_log_never_breaks_the_search(monkeypatch, tmp_path):
    monkeypatch.setenv(search_log.ENV, str(tmp_path / "no-existe" / "log.jsonl"))
    assert search_log.record("hola", RESULT) is None


# --- repeated results -------------------------------------------------------


class _Col:
    """Just enough of a collection: returns one source's chunks, unordered."""

    def __init__(self, sources):
        self.sources = sources
        self.calls = 0

    def get(self, where, include):
        from types import SimpleNamespace

        self.calls += 1
        rows = list(enumerate(self.sources[where["source_file"]]))[::-1]
        return SimpleNamespace(
            documents=[d for _, d in rows], metadatas=[{"chunk_index": i} for i, _ in rows]
        )


def _hit(source, chunk, text="", via="drawer+closet"):
    return {
        "text": text,
        "matched_via": via,
        "_source_file_full": source,
        "_chunk_index": chunk,
        "_parent_drawer_id": None,
    }


CHUNKS = [f"trozo {i}" for i in range(10)]


def _fold(scored, n, sources=None, query="trozo"):
    from mempalace.searcher import _expand_and_fold_hits

    col = _Col(sources or {"a.md": CHUNKS})
    return _expand_and_fold_hits(scored, col, query, n), col


def test_expansion_follows_the_chunk_that_matched():
    # Chunk 0 is the keyword-best one; the vector match is chunk 7.
    chunks = ["agentes agentes a la vez", *CHUNKS[1:]]
    hits, _ = _fold([_hit("a.md", 7)], 5, {"a.md": chunks}, query="agentes a la vez")
    assert hits[0]["text"] == "trozo 6\n\ntrozo 7\n\ntrozo 8"
    assert (hits[0]["drawer_index"], hits[0]["total_drawers"]) == (7, 10)


def test_same_source_hits_never_repeat_a_chunk():
    hits, col = _fold([_hit("a.md", c) for c in (3, 4, 5, 9)], 5)
    # 4 is already shown by 3's window; 5 keeps only what is new.
    assert [h["text"] for h in hits] == [
        "trozo 2\n\ntrozo 3\n\ntrozo 4",
        "trozo 5\n\ntrozo 6",
        "trozo 8\n\ntrozo 9",
    ]
    assert col.calls == 1


def test_a_folded_hit_frees_its_place():
    scored = [_hit("a.md", 3), _hit("a.md", 3), _hit("b.md", 0, "otro archivo", via="drawer")]
    hits, _ = _fold(scored, 2)
    assert [h["_source_file_full"] for h in hits] == ["a.md", "b.md"]


def test_identical_text_in_two_files_is_shown_once():
    scored = [_hit(f, 0, "la misma copia", via="drawer") for f in ("a.md", "respaldo.md")]
    assert len(_fold(scored, 5)[0]) == 1


def test_missing_chunk_index_falls_back_to_keywords():
    chunks = [*CHUNKS[:7], "aquí está la aeroponia", *CHUNKS[8:]]
    hits, _ = _fold([_hit("a.md", None)], 5, {"a.md": chunks}, query="aeroponia")
    assert hits[0]["drawer_index"] == 7


# --- NUL characters ---------------------------------------------------------


@pytest.mark.parametrize("write", ["add", "upsert", "update"])
def test_nul_does_not_damage_the_word_index(tmp_path, write):
    import sqlite3

    from mempalace.backends.chroma import ChromaBackend

    path = str(tmp_path / "palace")
    col = ChromaBackend().get_collection(path, "mempalace_drawers", create=True)
    row = {"ids": ["d1"], "embeddings": [[0.1] * 384], "metadatas": [{"wing": "w"}]}
    if write == "update":
        col.add(documents=["texto limpio"], **row)
    getattr(col, write)(documents=["antes del nulo \x00 después aeroponia"], **row)

    assert col.get(ids=["d1"]).documents == ["antes del nulo \ufffd después aeroponia"]
    conn = sqlite3.connect(os.path.join(path, "chroma.sqlite3"))
    try:
        found = conn.execute(
            "SELECT count(*) FROM embedding_fulltext_search "
            "WHERE embedding_fulltext_search MATCH 'aeroponia'"
        ).fetchone()[0]
        assert found == 1
        assert conn.execute("PRAGMA quick_check").fetchall() == [("ok",)]
    finally:
        conn.close()
