"""Offline tests: a local fake plays SpecStream and an embeddings endpoint. The vector tests run when sqlite-vec is installed.

    python -m unittest discover -s tests -v
"""

import contextlib
import hashlib
import io
import json
import os
import pathlib
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag  # noqa: E402

try:
    import sqlite_vec  # noqa: F401
    import sqlite3
    HAS_VEC = hasattr(sqlite3.connect(":memory:"), "enable_load_extension")
except ImportError:
    HAS_VEC = False

SEEN = []
PAGES = {
    "https://db.example/bench": ("Vector database benchmark 2026", "# Results\n\nQdrant answered 10M rows fastest in our recall test.\n\n## Method\n\nEach engine ran on one machine."),
    "https://db.example/pricing": ("Pricing", "Managed vector search costs about $0.10 per GB a month."),
    "https://news.example/sqlite": (None, "SQLite gained a vector extension that runs anywhere SQLite runs."),
}


def embed(text):
    vector = [0.0] * 8
    for word in text.lower().split():
        vector[hashlib.md5(word.strip(".,?").encode()).digest()[0] % 8] += 1.0
    return vector


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, status=200):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        SEEN.append(("GET", url.path, dict(urllib.parse.parse_qsl(url.query))))
        if self.headers.get("Authorization") != "Bearer test_key_placeholder":
            return self.send({"error": {"message": "Missing API key."}}, 401)
        sources = [{"url": u, "title": "t", "snippet": "", "site": None, "published": None} for u in PAGES]
        sources += [{"url": "https://blocked.example/", "title": "b", "snippet": ""}, {"url": None, "title": "x", "snippet": ""}]
        return self.send({"data": {"request_id": "r", "query": "q", "answer": None, "sources": sources, "took_ms": 700, "price_usd": 0.001}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        SEEN.append(("POST", self.path, body))
        if self.path == "/v1/extract":
            results = []
            for u in body["urls"]:
                if u in PAGES:
                    title, text = PAGES[u]
                    results.append({"url": u, "status": "ok", "title": title, "text": text, "published": "2026-11-20" if "bench" in u else None, "read_from": "live"})
                else:
                    results.append({"url": u, "status": "blocked", "title": None, "text": "", "published": None})
            return self.send({"data": {"request_id": "r", "results": results, "took_ms": 500, "price_usd": 0.0024}})
        if self.path == "/emb/v1/embeddings":
            return self.send({"data": [{"index": i, "embedding": embed(t)} for i, t in reversed(list(enumerate(body["input"])))]})
        return self.send({"error": "no route"}, 404)


class RagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        rag.API = cls.base

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        SEEN.clear()
        os.environ["SPECSTREAM_API_KEY"] = "test_key_placeholder"
        os.environ.pop("EMBED_BASE_URL", None)
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "rag.sqlite")

    def tearDown(self):
        self.dir.cleanup()

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rag.main(["--db", self.db, *args])
        return code, out.getvalue(), err.getvalue()

    def test_chunk(self):
        self.assertEqual(rag.chunk(None), [])
        pieces = rag.chunk("# A\n\n" + "word " * 600 + "\n\n## B\n\nshort", size=500)
        self.assertTrue(all(len(p) <= 500 for p in pieces))
        self.assertTrue(pieces[-1].endswith("short"))

    def test_ingest_then_ask_with_full_text(self):
        code, _, err = self.run_main("ingest", "vector database benchmarks", "--pages", "5")
        self.assertEqual(code, 0)
        self.assertIn("4 results, 3 pages read", err)  # the source with a null url is left out
        search, read = SEEN
        self.assertEqual((search[2]["speed"], search[2]["num"]), ("fast", "5"))
        self.assertEqual(len(read[2]["urls"]), 4)
        code, out, _ = self.run_main("ask", "which vector database is fastest at 10M rows?")
        self.assertTrue(out.startswith("[1] Vector database benchmark 2026, published 2026-11-20\n    https://db.example/bench"))
        code, out, _ = self.run_main("ask", "zzzz nothing")
        self.assertEqual(out, "")
        self.assertEqual(json.loads(self.run_main("stats")[1]), {"pages": 3, "chunks": 3, "vectors": False})

    def test_add_again_replaces_a_page_and_refresh_reads_old_pages(self):
        self.run_main("add", "https://db.example/pricing", "https://news.example/sqlite")
        self.run_main("add", "https://db.example/pricing")
        self.assertEqual(json.loads(self.run_main("stats")[1])["chunks"], 2)
        index = rag.Index(self.db)
        index.db.execute("UPDATE pages SET read_at = ? WHERE url = ?", (time.time() - 10 * 86400, "https://news.example/sqlite"))
        index.db.commit()
        index.close()
        SEEN.clear()
        code, _, err = self.run_main("refresh", "--days", "7")
        self.assertIn("1 pages older than 7 days, 1 read again", err)
        self.assertEqual(SEEN[0][2]["urls"], ["https://news.example/sqlite"])
        hits = json.loads(self.run_main("ask", "sqlite extension", "--json")[1])
        self.assertEqual(hits[0]["url"], "https://news.example/sqlite")
        self.assertIsNone(hits[0]["published"])

    def test_errors(self):
        os.environ["SPECSTREAM_API_KEY"] = "wrong"
        code, _, err = self.run_main("ingest", "x")
        self.assertEqual((code, "HTTP 401: Missing API key." in err), (1, True))
        os.environ.pop("SPECSTREAM_API_KEY")
        SEEN.clear()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            rag.main(["--db", self.db, "ingest", "x"])
        self.assertEqual(SEEN, [])

    @unittest.skipUnless(HAS_VEC, "pip install sqlite-vec to run the vector tests")
    def test_vectors_with_sqlite_vec(self):
        os.environ["EMBED_BASE_URL"] = self.base + "/emb/v1"
        self.run_main("ingest", "vector database benchmarks")
        self.assertEqual(json.loads(self.run_main("stats")[1]), {"pages": 3, "chunks": 3, "vectors": True})
        hits = json.loads(self.run_main("ask", "managed vector search costs per GB", "--json")[1])
        self.assertEqual(hits[0]["url"], "https://db.example/pricing")
        index = rag.Index(self.db)
        self.assertEqual(index.db.execute("SELECT count(*) FROM chunks_vec").fetchone()[0], 3)
        self.run_main("add", "https://db.example/pricing")
        self.assertEqual(index.db.execute("SELECT count(*) FROM chunks_vec").fetchone()[0], 3)
        index.close()
        embeds = [c for c in SEEN if c[1] == "/emb/v1/embeddings"]
        self.assertTrue(embeds and all(c[2]["model"] == "nomic-embed-text" for c in embeds))

    def test_no_key_in_the_repo(self):
        self.assertIn("SPECSTREAM_API_KEY=your_specstream_key", (ROOT / ".env.example").read_text())
        for path in ROOT.rglob("*"):
            if path.is_file() and ".git" not in path.parts and path.suffix in {".py", ".md", ".example"}:
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"ss_(live|test)_[A-Za-z0-9]{16,}", path)


if __name__ == "__main__":
    unittest.main()
