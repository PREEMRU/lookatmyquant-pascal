"""Resumable parallel Hugging Face checkpoint download with per-file hash checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request

CHUNK = 24 * 1024**2
IO_BLOCK = 512 * 1024


@dataclass
class Entry:
    target: Path
    name: str
    size: int
    digest: str
    lfs: bool
    base_url: str
    partial: Path = field(init=False)
    journal: Path = field(init=False)
    completed: set[int] = field(init=False)
    lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    count: int = field(init=False)

    def __post_init__(self):
        self.partial = self.target.with_name(self.target.name + ".range-incomplete")
        self.journal = self.partial.with_suffix(".completed-ranges")
        self.completed = set()
        self.count = max(1, (self.size + CHUNK - 1) // CHUNK)

    def verify(self, path):
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = hashlib.sha256() if self.lfs else hashlib.sha1()
        if not self.lfs:
            digest.update(f"blob {self.size}\0".encode())
        with path.open("rb") as file:
            while data := file.read(2 * 1024**2):
                digest.update(data)
        return digest.hexdigest() == self.digest

    def initialize(self):
        if self.verify(self.target):
            return False
        if self.partial.is_file() and self.partial.stat().st_size == self.size and self.journal.exists():
            self.completed = {int(line) for line in self.journal.read_text().splitlines() if line.isdigit()}
        else:
            self.journal.write_text("")
            with self.partial.open("wb") as file:
                file.truncate(self.size)
        if len(self.completed) == self.count:
            self.finish()
            return False
        return True

    def finish(self):
        if not self.verify(self.partial):
            raise OSError(f"Checksum failed for {self.name}")
        self.partial.replace(self.target)
        if self.journal.exists():
            self.journal.unlink()

    def download(self, index):
        start = index * CHUNK
        end = min(start + CHUNK, self.size)
        headers = {"Accept-Encoding": "identity"}
        needs_range = self.count > 1
        if needs_range:
            headers["Range"] = f"bytes={start}-{end-1}"
        url = self.base_url + urllib.parse.quote(self.name, safe="/")
        error = None
        for attempt in range(5):
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    if needs_range and (response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{self.size}"):
                        raise OSError(f"HTTP range unavailable: {self.name}")
                    with self.partial.open("r+b", buffering=0) as file:
                        offset = start
                        while offset < end:
                            data = response.read(min(IO_BLOCK, end - offset))
                            if not data:
                                raise OSError(f"short chunk at byte {offset}")
                            if os.pwrite(file.fileno(), data, offset) != len(data):
                                raise OSError("short local write")
                            offset += len(data)
                        if response.read(1):
                            raise OSError("response has excess data")
                with self.lock:
                    with self.journal.open("a") as journal:
                        journal.write(f"{index}\n")
                    self.completed.add(index)
                    if len(self.completed) == self.count:
                        self.finish()
                return end - start
            except OSError as exc:
                error = exc
                time.sleep(2**attempt)
        raise RuntimeError(f"Unable to download {self.name} chunk {index}: {type(error).__name__} {error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(args.metadata.read_text())
    url = f"https://huggingface.co/{metadata['id']}/resolve/{metadata['sha']}/"
    entries = []
    for item in metadata["siblings"]:
        path = args.directory / item["rfilename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        lfs = item.get("lfs")
        entries.append(Entry(path, item["rfilename"], item["size"], lfs["sha256"] if lfs else item["blobId"], bool(lfs), url))
    jobs = []
    initial = 0
    for entry in sorted(entries, key=lambda entry: (entry.size > CHUNK, entry.name != "ple_ngram.bin", entry.size)):
        if not entry.initialize():
            initial += entry.size
            continue
        for index in range(entry.count):
            part_size = min(CHUNK, entry.size - index * CHUNK)
            if index in entry.completed:
                initial += part_size
            else:
                jobs.append((entry, index))
    total = sum(entry.size for entry in entries)
    downloaded = initial
    start = previous_time = time.monotonic()
    previous_bytes = initial
    print(f"Start {metadata['id']} at {metadata['sha']}: {initial/1e9:.2f}/{total/1e9:.2f} GB from verified files and completed ranges", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(entry.download, index): (entry, index) for entry, index in jobs}
        for future in as_completed(futures):
            downloaded += future.result()
            current = time.monotonic()
            if current - previous_time >= 10:
                speed = (downloaded - previous_bytes) / (current - previous_time) / 1e6
                print(f"{downloaded/1e9:.2f}/{total/1e9:.2f} GB, {speed:.1f} MB/s in last {current-previous_time:.0f} s", flush=True)
                previous_time, previous_bytes = current, downloaded
    assert downloaded == total
    print(f"Verified {len(entries)} files, {downloaded} bytes in {time.monotonic()-start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
