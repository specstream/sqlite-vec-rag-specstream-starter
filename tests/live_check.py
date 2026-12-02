"""Live check with no key, free: the routes this repo calls answer, and ask for a key (or an x402 payment).

    python tests/live_check.py
"""

import json
import sys
import urllib.error
import urllib.request

API = "https://api.specstream.ai"
CHECKS = [
    ("GET", "/v1/web-search?q=live+check&speed=fast", None),
    ("POST", "/v1/extract", {"urls": ["https://example.com"]}),
]


def status(method, path, body):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(API + path, data=data, method=method,
                                     headers={"User-Agent": "specstream-live-check/1.0", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, dict(reply.headers)
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers)


failed = 0
for method, path, body in CHECKS:
    code, headers = status(method, path, body)
    asks = code in (401, 402) and (code == 401 or any(k.lower() == "payment-required" for k in headers))
    print(f"{'ok ' if asks else 'BAD'} {code} {method} {path.split('?')[0]}")
    failed += not asks
sys.exit(1 if failed else 0)
