# Serving the official Flash 1214 checkpoint with limited rank 0 storage

The vision sidecar needs a small subset of the checkpoint. For the
[1214 revision tested here](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/8108c1f477ea07125394e8be834696f6f9b13cfe),
266 BF16 tensors occupy 970,536,960 bytes across 34 of 48 shards. The entire
repository occupies 510,311,319,797 bytes. A worker with spare NVMe space can
hold the full checkpoint and build the four rank files. Rank 0 only needs its
own rank data and the compact vision bundle.

## Prepare on the storage node

Use Python 3.10 or later. Start with a trusted, hash-verified local snapshot.
The sidecar imports Python from the snapshot. The packer copies those modules
without executing them. Use a fresh output path outside the checkpoint.

```bash
cd ds41f-4xgx10-switchless
ckpt=/mnt/models/DeepSeek-V4.1-Flash-1214
out=/mnt/models/pico-1214
mkdir "$out"
python3 tools/vision/pack_vision.py "$ckpt" "$out/vision"
for rank in 0 1 2 3; do
    engine/build/weights/dsw_convert --ckpt "$ckpt" --rank "$rank" --plan || exit 1
done
```

The packer reads tensor locations from the index and the individual shard
headers. It copies the original bytes, verifies every tensor on readback and
writes the new index last. An interrupted export leaves an incomplete directory.
Use a fresh destination for a retry. The bundle is for the sidecar only.

## Keep the checkpoints separate

Even though the model configuration and tokenizer match 1017, all 48 shard
hashes changed, including both Engram tables. The shard assignment changed
for 256 vision tensors. Rebuild the DSW files and both Engram layers for
every rank. A file-size check alone cannot distinguish the releases.
The following commands assume the engine tools have been built on the
storage node and enough disk space is available for all four outputs.

```bash
set -e
python3 engine/engram/py/make_hashmap_stdlib.py "$ckpt" "$out/engram_hashmap.bin"
for rank in 0 1 2 3; do
    file="$out/rank$rank.dsw"
    engine/build/weights/dsw_convert --ckpt "$ckpt" --rank "$rank" --out "$file" --threads 4 --mem-gib 3
    engine/build/weights/dsw_verify --ckpt "$ckpt" --file "$file" --threads 4
    engine/build/engram/engram_pack "$ckpt" "$out" "$rank"
done
```

Transfer each DSW, its two Engram files and the hash map to the owning node.
Compare file digests after transfer. With the old service stopped, run
`dsw_load <file> --verify-crc --rank <rank>` on each GPU. Set the fleet's
`RANK<n>_WEIGHTS`, `RANK<n>_ENGRAM`, `RANK<n>_HASHMAP` and spill directories
to the fresh paths. Keep session caches separate. Use an explicit 1214 model
name and the bundle's tokenizer. Point `vision_encoder.py --model` at the
bundle on rank 0, or mount that directory read-only at `/model` for the sidecar.
The stock top-level download script still targets 1017.

## Scope

The existing frontend's `--encoding 1017` is a compatibility mode.
The [1214 reference encoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/8108c1f477ea07125394e8be834696f6f9b13cfe/encoding/encoding.py)
distinguishes template control tokens from matching literal strings in user
text and tool results. The packer does not change frontend tokenization.
Do not assume token parity on transcripts containing those strings.

Run the CPU-only tests from this directory with
`python3 -m unittest -v test_pack_vision`.
