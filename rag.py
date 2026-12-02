"""A local live web RAG index in one SQLite file: SpecStream finds and reads the pages, SQLite keeps and ranks them.

    python rag.py ingest "vector database benchmarks 2026"      search, read the top pages, chunk and index them
    python rag.py add https://example.com/a https://example.com/b
    python rag.py ask "which vector database is fastest at 10M rows?"
    python rag.py refresh --days 7                              read again the pages older than 7 days
    python rag.py stats

Full text ranking (SQLite FTS5, BM25) works with the standard library alone. With `pip install sqlite-vec` and an
OpenAI compatible embeddings endpoint in EMBED_BASE_URL, chunks also get vectors, and `ask` fuses both rankings.
Reads SPECSTREAM_API_KEY. Python 3.9+.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = os.environ.get("SPECSTREAM_API_BASE", "https://api.specstream.ai")
DB = os.environ.get("RAG_DB", "rag.sqlite")
CHUNK_CHARS = 1200

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (url TEXT PRIMARY KEY, title TEXT, published TEXT, status TEXT, read_from TEXT,
                                  read_at REAL, found_by TEXT);
CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, url TEXT REFERENCES pages(url) ON DELETE CASCADE, n INTEGER, text TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


class RagError(RuntimeError):
    pass


def _http(url: str, headers: dict, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    hdrs = {"Accept": "application/json", "User-Agent": "sqlite-vec-rag-specstream-starter/1.0", **headers}
    if data:
        hdrs["Content-Type"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdrs), timeout=120) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error)
            err = detail.get("error")
            message = err.get("message") if isinstance(err, dict) else err
        except ValueError:
            message = error.reason
        finally:
            error.close()
        raise RagError(f"{urllib.parse.urlsplit(url).netloc}: HTTP {error.code}: {message}") from None


def _key() -> str:
    key = os.environ.get("SPECSTREAM_API_KEY", "")
    if not key:
        raise SystemExit("Set SPECSTREAM_API_KEY. Create a key under Agents & API at https://specstream.ai/workspace")
    return key


def web_search(q: str, num: int) -> list[dict]:
    """GET /v1/web-search on the fast tier: $1 per 1,000 searches."""
    query = urllib.parse.urlencode({"q": q, "speed": "fast", "num": num})
    return (_http(f"{API}/v1/web-search?{query}", {"Authorization": f"Bearer {_key()}"}).get("data") or {}).get("sources") or []


def extract(urls: list[str]) -> list[dict]:
    """POST /v1/extract, 20 pages a call: $0.80 per 1,000 pages."""
    pages = []
    for start in range(0, len(urls), 20):
        body = {"urls": urls[start:start + 20], "format": "markdown"}
        pages += (_http(f"{API}/v1/extract", {"Authorization": f"Bearer {_key()}"}, body).get("data") or {}).get("results") or []
    return pages


def chunk(text: str, size: int = CHUNK_CHARS) -> list[str]:
    """Split Markdown on headings and blank lines into pieces of about `size` characters."""
    blocks = [b.strip() for b in re.split(r"\n(?=#{1,6} )|\n\s*\n", text or "") if b and b.strip()]
    out, current = [], ""
    for block in blocks:
        while len(block) > size:
            out.append(block[:size])
            block = block[size:]
        if current and len(current) + len(block) + 2 > size:
            out.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}" if current else block
    if current:
        out.append(current)
    return out


class Embedder:
    """Any OpenAI compatible /embeddings endpoint (Ollama, vLLM, LM Studio, OpenAI). Off unless EMBED_BASE_URL is set."""

    def __init__(self):
        self.base = os.environ.get("EMBED_BASE_URL", "").rstrip("/")
        self.model = os.environ.get("EMBED_MODEL", "nomic-embed-text")
        self.key = os.environ.get("EMBED_API_KEY", "")

    def __bool__(self) -> bool:
        return bool(self.base)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        reply = _http(self.base + "/embeddings", headers, {"model": self.model, "input": texts})
        rows = sorted(reply.get("data") or [], key=lambda r: r.get("index", 0))
        if len(rows) != len(texts):
            raise RagError(f"embeddings: asked for {len(texts)}, got {len(rows)}")
        return [r["embedding"] for r in rows]


class Index:
    def __init__(self, path: str = DB, embedder: Embedder | None = None):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.embed = embedder if embedder is not None else Embedder()
        self.vec = False
        if self.embed:
            self._load_vec()

    def _load_vec(self) -> None:
        try:
            import sqlite_vec
        except ImportError:
            raise SystemExit("EMBED_BASE_URL is set: install the vector extension with `pip install sqlite-vec`, or unset it.")
        if not hasattr(self.db, "enable_load_extension"):
            raise SystemExit("This Python's sqlite3 cannot load extensions. Use python.org, Homebrew or uv Python, or unset EMBED_BASE_URL.")
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.vec = True

    def _vec_table(self, dims: int) -> None:
        row = self.db.execute("SELECT v FROM meta WHERE k = 'dims'").fetchone()
        if row and int(row[0]) != dims:
            raise RagError(f"this index holds {row[0]} dimension vectors and the model gives {dims}; use another RAG_DB")
        if not row:
            self.db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[{dims}])")
            self.db.execute("INSERT INTO meta VALUES ('dims', ?)", (str(dims),))

    def store(self, pages: list[dict], found_by: str = "") -> tuple[int, int]:
        kept = chunks = 0
        for page in pages:
            url, status = page.get("url") or "", page.get("status") or ""
            pieces = chunk(page.get("text") or "") if status == "ok" else []
            if not url or not pieces:
                continue
            title = page.get("title") or ""
            old = [r[0] for r in self.db.execute("SELECT id FROM chunks WHERE url = ?", (url,))]
            if old and self.vec:
                self.db.executemany("DELETE FROM chunks_vec WHERE rowid = ?", [(i,) for i in old])
            self.db.execute("DELETE FROM chunks WHERE url = ?", (url,))
            self.db.execute("INSERT OR REPLACE INTO pages VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (url, title, page.get("published"), status, page.get("read_from"), time.time(), found_by))
            ids = []
            for n, piece in enumerate(pieces):
                ids.append(self.db.execute("INSERT INTO chunks (url, n, text) VALUES (?, ?, ?)", (url, n, f"{title}\n\n{piece}" if title else piece)).lastrowid)
            if self.vec:
                vectors = self.embed([f"{title}\n\n{p}" for p in pieces])
                self._vec_table(len(vectors[0]))
                self.db.executemany("INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                                    [(i, struct.pack(f"{len(v)}f", *v)) for i, v in zip(ids, vectors)])
            kept, chunks = kept + 1, chunks + len(pieces)
        self.db.commit()
        return kept, chunks

    def search(self, question: str, k: int = 5) -> list[dict]:
        """BM25 over the chunks, fused with vector distance when vectors are on (reciprocal rank fusion)."""
        words = re.findall(r"\w+", question.lower())
        ranks: dict[int, float] = {}
        if words:
            match = " OR ".join(f'"{w}"' for w in words)
            for place, (rowid,) in enumerate(self.db.execute(
                    "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (match, k * 4))):
                ranks[rowid] = ranks.get(rowid, 0) + 1 / (60 + place)
        if self.vec and self.db.execute("SELECT 1 FROM meta WHERE k = 'dims'").fetchone():
            vector = self.embed([question])[0]
            for place, (rowid, _) in enumerate(self.db.execute(
                    "SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                    (struct.pack(f"{len(vector)}f", *vector), k * 4))):
                ranks[rowid] = ranks.get(rowid, 0) + 1 / (60 + place)
        best = sorted(ranks, key=ranks.get, reverse=True)[:k]
        out = []
        for rowid in best:
            url, text, title, published, read_at = self.db.execute(
                "SELECT c.url, c.text, p.title, p.published, p.read_at FROM chunks c JOIN pages p ON p.url = c.url WHERE c.id = ?",
                (rowid,)).fetchone()
            out.append({"url": url, "title": title, "published": published, "read_at": read_at, "text": text, "score": round(ranks[rowid], 5)})
        return out

    def stale(self, days: float) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT url FROM pages WHERE read_at < ?", (time.time() - days * 86400,))]

    def close(self) -> None:
        self.db.close()

    def stats(self) -> dict:
        one = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        return {"pages": one("SELECT count(*) FROM pages"), "chunks": one("SELECT count(*) FROM chunks"), "vectors": self.vec}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local live web RAG in SQLite, on SpecStream")
    parser.add_argument("--db", default=DB)
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="search the live web, read the top pages, index them")
    ingest.add_argument("query")
    ingest.add_argument("--pages", type=int, default=10, help="top results to read (1 to 100)")
    add = sub.add_parser("add", help="read and index these URLs")
    add.add_argument("urls", nargs="+")
    ask = sub.add_parser("ask", help="the chunks that best answer a question, with their pages")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    ask.add_argument("--json", action="store_true")
    refresh = sub.add_parser("refresh", help="read again the pages older than --days")
    refresh.add_argument("--days", type=float, default=7)
    sub.add_parser("stats")
    args = parser.parse_args(argv)

    index = Index(args.db)
    try:
        if args.command == "ingest":
            sources = [s for s in web_search(args.query, max(1, min(args.pages, 100))) if s.get("url")]
            kept, chunks = index.store(extract([s["url"] for s in sources]), found_by=args.query)
            print(f"{len(sources)} results, {kept} pages read and indexed in {chunks} chunks. "
                  f"Cost: ${0.001 + 0.0008 * len(sources):.4f} at most", file=sys.stderr)
        elif args.command == "add":
            kept, chunks = index.store(extract(args.urls))
            print(f"{kept} of {len(args.urls)} pages indexed in {chunks} chunks", file=sys.stderr)
        elif args.command == "refresh":
            urls = index.stale(args.days)
            kept, chunks = index.store(extract(urls)) if urls else (0, 0)
            print(f"{len(urls)} pages older than {args.days:g} days, {kept} read again", file=sys.stderr)
        elif args.command == "ask":
            hits = index.search(args.question, args.k)
            if args.json:
                print(json.dumps(hits, indent=2))
            for n, hit in enumerate([] if args.json else hits, 1):
                dated = f", published {hit['published']}" if hit["published"] else ""
                print(f"[{n}] {hit['title'] or hit['url']}{dated}\n    {hit['url']}\n    {' '.join(hit['text'].split())[:300]}\n")
            if not hits:
                print("Nothing indexed matches. Run `python rag.py ingest \"<topic>\"` first.", file=sys.stderr)
        else:
            print(json.dumps(index.stats()))
    except RagError as error:
        print(error, file=sys.stderr)
        return 1
    finally:
        index.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
