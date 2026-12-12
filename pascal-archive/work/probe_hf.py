from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import urllib.request

names = ("14.7GB", "3.5-10.6GB", "5.3-13.5GB", "11.4GB", "3.5-17.1GB", "5.3-17.5GB", "11.8GB")
base = "https://huggingface.co"
target = Path(__file__).parent / "hf-metadata"
target.mkdir(exist_ok=True)

def get(url):
    with urllib.request.urlopen(url, timeout=30) as stream:
        return stream.read()

def probe(name):
    repo = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-" + name
    data = json.loads(get(f"{base}/api/models/{repo}?blobs=true"))
    directory = target / name
    directory.mkdir(exist_ok=True)
    (directory / "repo.json").write_text(json.dumps(data, indent=2))
    sizes = {item["rfilename"]: item["size"] for item in data["siblings"]}
    for file in ("README.md", "manifest.json", "config.json", "layer_00_meta.json", "head_meta.json"):
        if sizes.get(file, 0) > 0 and sizes[file] < 2**20:
            (directory / file).write_bytes(get(f"{base}/{repo}/resolve/{data['sha']}/{file}"))
    sums = {}
    for file, size in sizes.items():
        group = "cold" if file.endswith("_cold.bin") else "ple" if file.startswith("ple_") else "weights" if file.endswith(".safetensors") else "other"
        sums[group] = sums.get(group, 0) + size
    manifest = json.loads((directory / "manifest.json").read_text())
    return name, data["sha"], sizes.get("layer_00_packed.safetensors"), sums, sum(sizes.values()), manifest

with ThreadPoolExecutor() as pool:
    jobs = [(name, pool.submit(probe, name)) for name in names]
    for name, result in jobs:
        try:
            print(result.result(), flush=True)
        except Exception as exc:
            print(name, str(exc), flush=True)
