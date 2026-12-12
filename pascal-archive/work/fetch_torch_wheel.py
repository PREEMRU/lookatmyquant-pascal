"""Reassemble ranged HTTPS reads of the pinned official Torch wheel and check its hash."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import urllib.request

name = "torch-2.14.0+cu126-cp314-cp314-manylinux_2_28_x86_64.whl"
url = "https://download-r2.pytorch.org/whl/cu126/" + name.replace("+", "%2B")
expected = "b15e1e62ab842d099ae9b19312374f62579668171efed8b676108b60fa75e5b0"
saved = Path(__file__).parent / "wheels"
saved.mkdir(exist_ok=True)
target = saved / name
partial = saved / (name + ".part")
with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=12) as res:
    length = int(res.headers["Content-Range"].split("/")[-1])
size = 12 * 1024**2
with partial.open("wb") as file:
    file.truncate(length)

def obtain(start):
    end = min(start + size, length)
    last_error = None
    for _ in range(3):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
            with urllib.request.urlopen(request, timeout=30) as res:
                if res.status != 206 or res.headers["Content-Range"] != f"bytes {start}-{end-1}/{length}":
                    raise IOError(f"unexpected HTTP range at {start}")
                payload = res.read(end - start + 1)
            if len(payload) != end - start:
                raise IOError("incomplete range")
            with partial.open("r+b", buffering=0) as file:
                file.seek(start)
                if file.write(payload) != len(payload):
                    raise IOError("incomplete local write")
            return
        except (OSError, KeyError) as exc:
            last_error = exc
    raise last_error

with ThreadPoolExecutor(max_workers=12) as pool:
    for i, done in enumerate(pool.map(obtain, range(0, length, size)), start=1):
        if i % 8 == 0:
            print(f"Ordered verified chunks: {i}", flush=True)
with partial.open("rb") as file:
    actual = hashlib.file_digest(file, "sha256").hexdigest()
if actual != expected:
    raise IOError(f"wheel SHA-256 mismatch: {actual}")
os.replace(partial, target)
print(f"Verified torch wheel, {length} bytes and SHA-256 {actual}")
