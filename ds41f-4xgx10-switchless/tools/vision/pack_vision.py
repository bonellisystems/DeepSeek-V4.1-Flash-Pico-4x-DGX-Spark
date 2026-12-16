"""Build a compact local checkpoint for tools/vision/vision_encoder.py.

Use only a verified, trusted checkpoint. The sidecar imports its Python modules.
The destination must not exist. No torch, CUDA, or safetensors install needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct


INDEX = "model.safetensors.index.json"
SHARD = "vision.safetensors"
AUX = ("inference/config.json", "inference/image_processor.py", "inference/vision.py",
       "tokenizer.json", "tokenizer_config.json", "config.json", "LICENSE")


def local(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or nonlocal checkpoint file: {name}")
    return path


def read_header(stream):
    size, = struct.unpack("<Q", stream.read(8))
    if not 1 <= size <= 100_000_000:
        raise ValueError("Invalid safetensors header length")
    return json.loads(stream.read(size)), 8 + size


def copy_bytes(src, length, dst=None):
    digest = hashlib.sha256()
    while length:
        data = src.read(min(length, 2**20))
        if not data:
            raise ValueError("Short tensor read")
        digest.update(data)
        if dst is not None:
            dst.write(data)
        length -= len(data)
    return digest.hexdigest()


def pack(root, out):
    root = root.resolve()
    index = json.loads(local(root, INDEX).read_bytes())["weight_map"]
    groups = {}
    for key, name in index.items():
        if key.startswith(("vision.", "aligner.", "image_")):
            groups.setdefault(name, []).append(key)
    if not all(k in index for k in ("image_start", "image_newline", "image_end")) or not all(
        any(k.startswith(p) for k in index) for p in ("vision.", "aligner.")
    ):
        raise ValueError("Incomplete vision checkpoint")
    header, spans = {}, {}
    offset = 0
    for name in sorted(groups):
        path = local(root, name)
        with path.open("rb") as stream:
            tensors, base = read_header(stream)
        for key in sorted(groups[name]):
            t = tensors[key]
            start, end = t["data_offsets"]
            n = end - start
            if (t["dtype"] != "BF16" or not all(type(x) is int and x > 0 for x in t["shape"])
                    or n != 2 * math.prod(t["shape"]) or start < 0 or base + end > path.stat().st_size):
                raise ValueError(f"Invalid BF16 tensor: {key}")
            header[key] = dict(dtype=t["dtype"], shape=t["shape"], data_offsets=[offset, offset+n])
            spans[key] = path, base+start, n
            offset += n
    for name in AUX:
        local(root, name)
    out.mkdir(parents=True, exist_ok=False)
    tmp = out / (SHARD + ".part")
    hashes = {}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with tmp.open("xb") as dst:
        dst.write(struct.pack("<Q", len(encoded)))
        dst.write(encoded)
        for key, (path, start, n) in spans.items():
            with path.open("rb") as src:
                src.seek(start)
                hashes[key] = copy_bytes(src, n, dst)
    with tmp.open("rb") as src:
        actual, base = read_header(src)
        if actual != header or tmp.stat().st_size != base + offset:
            raise ValueError("Invalid output layout")
        for key, record in actual.items():
            start, end = record["data_offsets"]
            src.seek(base+start)
            if copy_bytes(src, end-start) != hashes[key]:
                raise ValueError(f"Readback mismatch: {key}")
    tmp.rename(out / SHARD)
    for name in AUX:
        (out / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(local(root, name), out / name)
    (out / "vision.sha256.json").write_text(json.dumps(hashes, sort_keys=True, indent=2))
    # Publish the index last so the encoder cannot open a partial export.
    (out / INDEX).write_text(json.dumps({"metadata": {"total_size": offset},
                                         "weight_map": dict.fromkeys(header, SHARD)}, indent=2))
    print(f"Verified {len(header)} vision tensors, {offset} bytes from {len(groups)} shards.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.checkpoint, args.destination)
