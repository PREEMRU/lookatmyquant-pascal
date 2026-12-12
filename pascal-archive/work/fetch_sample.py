from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import urllib.request

directory = Path(__file__).parent / "hf-metadata" / "3.5-10.6GB"
data = json.loads((directory / "repo.json").read_text())
sizes = {item["rfilename"]: item["size"] for item in data["siblings"]}
files = ("head_packed.safetensors", "luts.safetensors", "layer_00_packed.safetensors")
assert sum(sizes[name] for name in files) < 250_000_000

def get(name):
    target = directory / name
    if target.exists() and target.stat().st_size == sizes[name]:
        return
    url = f"https://huggingface.co/{data['id']}/resolve/{data['sha']}/{name}"
    part = directory / (name + ".part")
    with urllib.request.urlopen(url, timeout=45) as src, part.open("wb") as file:
        left = sizes[name]
        while left:
            chunk = src.read(min(left, 1024 * 1024))
            if not chunk:
                raise IOError("Truncated sample")
            file.write(chunk)
            left -= len(chunk)
        if src.read(1):
            raise IOError("Sample exceeds expected size")
    part.rename(target)
    print(name, sizes[name], flush=True)

with ThreadPoolExecutor() as pool:
    list(pool.map(get, files))
