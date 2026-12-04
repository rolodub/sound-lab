"""Run at GPU image build time (network on): each candidate model of data/embed_models.json at its
pinned commit, its weights checked by sha256. Standalone (standard library + huggingface_hub) so
that the image layer with the models is rebuilt only when the pinned list changes."""
import hashlib
import json
import os
import sys

from huggingface_hub import snapshot_download


def main(path: str) -> None:
    for key, m in json.load(open(path))["models"].items():
        d = snapshot_download(m["repo"], revision=m["revision"], allow_patterns=["*.json", "*.txt", m["weights"]])
        h = hashlib.sha256()
        with open(os.path.join(d, m["weights"]), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != m["sha256"]:
            raise SystemExit(f"{key}: weights hash {h.hexdigest()} is not the pinned one")
        print(key, "ok", m["revision"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
