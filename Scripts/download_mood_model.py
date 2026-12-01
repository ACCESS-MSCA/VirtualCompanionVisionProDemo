#!/usr/bin/env python3
"""Fetch the pinned, MIT-licensed GoEmotions Core ML conversion; verify every file."""
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION = "ab958ae95554b60243238ec5880baa63b3b66d44"
BASE = f"https://huggingface.co/masahiroid/roberta-base-go_emotions-coreml/resolve/{REVISION}"
DEST = Path(__file__).resolve().parents[1] / "ModelCache/GoEmotions"
FILES = [
    "model.mlpackage/Manifest.json",
    "model.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "model.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    "config.json", "tokenizer.json", "vocab.json", "merges.txt",
    "LICENSE", "CODE_LICENSE", "provenance.json", "validation.json",
]


def main():
    with urllib.request.urlopen(f"{BASE}/SHA256SUMS.json", timeout=60) as response:
        sums = json.load(response)
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = DEST / name
        expected = sums[name]
        if target.exists():
            with target.open("rb") as existing:
                verified = hashlib.file_digest(existing, "sha256").hexdigest() == expected
            if verified:
                print(f"Verified cached {name}", flush=True)
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".download")
        digest = hashlib.sha256()
        print(f"Downloading {name}", flush=True)
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=180) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            temporary.unlink()
            raise ValueError(f"Checksum mismatch: {name}")
        temporary.replace(target)
    (DEST / "SHA256SUMS.json").write_text(json.dumps(sums, indent=2) + "\n")
    print(f"Verified model revision {REVISION}", flush=True)


if __name__ == "__main__":
    main()
