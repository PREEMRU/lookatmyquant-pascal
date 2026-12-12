"""Use short range requests for large dependency wheels still in transit."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from html.parser import HTMLParser
import os
from pathlib import Path
import urllib.parse
import urllib.request

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

root = Path(__file__).parent
wheelhouse = root / "wheels"
wheelhouse.mkdir(exist_ok=True)
tag_order = {tag: i for i, tag in enumerate(sys_tags())}
names = {}
for line in (root / "torch-lock.txt").read_text().splitlines():
    if "==" in line and not line.startswith(" "):
        name, version = line.split("==", 1)
        if name != "torch" and not list((root / "uv-cache" / "archive-v0").glob(f"*/{name.replace('-', '_')}-{version}.dist-info")):
            names[name] = version

class Wheels(HTMLParser):
    def __init__(self):
        super().__init__()
        self.entries = []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "a" and "href" in attributes:
            self.entries.append(attributes["href"])

def fetch_plan(item):
    name, version = item
    index = f"https://download.pytorch.org/whl/cu126/{name}/"
    with urllib.request.urlopen(index, timeout=15) as response:
        listing = Wheels()
        listing.feed(response.read().decode())
    wheels = []
    for entry in listing.entries:
        url, anchor = urllib.parse.urldefrag(urllib.parse.urljoin(index, entry))
        fname = urllib.parse.unquote(Path(urllib.parse.urlsplit(url).path).name)
        if not fname.endswith(".whl") or not anchor.startswith("sha256="):
            continue
        wheel_name, wheel_ver, _, tags = parse_wheel_filename(fname)
        ranks = [tag_order[tag] for tag in tags if tag in tag_order]
        if wheel_name == canonicalize_name(name) and str(wheel_ver) == version and ranks:
            wheels.append((min(ranks), fname, url, anchor[7:]))
    if not wheels:
        raise IOError(f"no wheel found for {name}=={version}")
    _, fname, url, expected = min(wheels)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=15) as response:
        length = int(response.headers["Content-Range"].split("/")[-1])
    target = wheelhouse / fname
    partial = wheelhouse / (fname + ".part")
    with partial.open("wb") as file:
        file.truncate(length)
    return url, expected, length, target, partial

def fetch_range(job):
    url, length, partial, start, end = job
    last_error = None
    for _ in range(3):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
            with urllib.request.urlopen(request, timeout=35) as response:
                if response.status != 206 or response.headers["Content-Range"] != f"bytes {start}-{end-1}/{length}":
                    raise IOError(f"unexpected HTTP range at {start}")
                payload = response.read(end - start + 1)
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

def verify(plan, scheduled):
    _, expected, length, target, partial = plan
    for job in scheduled:
        job.result()
    with partial.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise IOError(f"wheel SHA-256 mismatch: {target.name} {actual}")
    os.replace(partial, target)
    print(f"Verified {target.name} ({length} bytes)", flush=True)

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=8) as pool:
        plans = list(pool.map(fetch_plan, names.items()))
    step = 12 * 1024**2
    with ThreadPoolExecutor(max_workers=20) as pool:
        ordered = []
        for plan in sorted(plans, key=lambda p: p[2]):
            url, _, length, _, partial = plan
            scheduled = [pool.submit(fetch_range, (url, length, partial, start, min(start + step, length)))
                         for start in range(0, length, step)]
            ordered.append((plan, scheduled))
        for plan, scheduled in ordered:
            verify(plan, scheduled)
