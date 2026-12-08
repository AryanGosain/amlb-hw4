"""Cache SEC responses and space request starts across local fetch processes."""

import fcntl
import gzip
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

CACHE = Path(__file__).resolve().parent / "cache" / "sec"
AGENT = "Aryan Gosain aryan.gosain.ug23@plaksha.edu.in"
session = requests.Session()
session.headers["User-Agent"] = AGENT


def get(url):
    CACHE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(url.encode()).hexdigest()
    meta = CACHE / (digest + ".json")
    body = CACHE / (digest + ".gz")
    with (CACHE / "request.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if meta.exists():
            status = json.loads(meta.read_text())["status"]
            if status == 200:
                return gzip.decompress(body.read_bytes())
            raise RuntimeError(f"cached HTTP {status}: {url}")

        lock.seek(0)
        previous = float(lock.read() or 0)
        elapsed = time.monotonic() - previous
        if 0 <= elapsed < 0.27:
            time.sleep(0.27 - elapsed)
        lock.seek(0)
        lock.truncate()
        lock.write(str(time.monotonic()))
        lock.flush()

        response = session.get(url, timeout=(12, 45), allow_redirects=False)
        body.write_bytes(gzip.compress(response.content, compresslevel=2))
        info = {
            "url": url,
            "status": response.status_code,
            "retrieved": datetime.now(UTC).isoformat(),
            "headers": dict(response.headers),
        }
        temp = meta.with_suffix(".partial")
        temp.write_text(json.dumps(info))
        temp.replace(meta)
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {url}")
        return response.content
