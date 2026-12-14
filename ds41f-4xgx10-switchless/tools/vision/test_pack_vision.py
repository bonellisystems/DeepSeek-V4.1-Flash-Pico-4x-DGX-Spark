import json
from pathlib import Path
import struct
import tempfile
import unittest

from pack_vision import AUX, INDEX, SHARD, pack, read_header


class VisionPackTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "result"
        for name in AUX:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"fixture")
        self.tensors = {"image_start": b"aa", "image_end": b"bb", "image_newline": b"cc",
                        "vision.patch": b"0123", "aligner.weight": b"456789"}
        mapping = {}
        for i, keys in enumerate([["image_start", "image_newline", "vision.patch"],
                                  ["aligner.weight", "image_end"]]):
            name = f"model-{i}.safetensors"
            header = {"layers.0.text": dict(dtype="BF16", shape=[3], data_offsets=[0, 6])}
            buf = b"ignore"
            for key in keys:
                data = self.tensors[key]
                header[key] = dict(dtype="BF16", shape=[len(data)//2],
                                   data_offsets=[len(buf), len(buf)+len(data)])
                buf += data
                mapping[key] = name
            meta = json.dumps(header).encode()
            (self.root / name).write_bytes(struct.pack("<Q", len(meta))+meta+buf)
        (self.root / INDEX).write_text(json.dumps(dict(weight_map=mapping)))

    def test_interleaved_shards(self):
        pack(self.root, self.out)
        index = json.loads((self.out / INDEX).read_text())
        self.assertEqual(index["weight_map"], dict.fromkeys(self.tensors, SHARD))
        with (self.out / SHARD).open("rb") as f:
            header, base = read_header(f)
            self.assertEqual(base % 8, 0)
            self.assertEqual(set(header), set(self.tensors))
            for key, expected in self.tensors.items():
                start, end = header[key]["data_offsets"]
                f.seek(base+start)
                self.assertEqual(f.read(end-start), expected)
        with self.assertRaises(FileExistsError):
            pack(self.root, self.out)

    def test_truncated(self):
        p = self.root / "model-1.safetensors"
        p.write_bytes(p.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            pack(self.root, self.out)
        self.assertFalse((self.out / INDEX).exists())

    def test_bad_path(self):
        p = self.root / INDEX
        data = json.loads(p.read_text())
        data["weight_map"]["image_end"] = "../nonlocal.safetensors"
        p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            pack(self.root, self.out)


if __name__ == "__main__":
    unittest.main()
