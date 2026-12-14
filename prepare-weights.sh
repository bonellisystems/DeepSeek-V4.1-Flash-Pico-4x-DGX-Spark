#!/bin/bash
# Download DeepSeek-V4.1-Flash-1017 (official or Keys abliterated wo_b L10-35 overlay),
# convert into per-rank .dsw files, pack Engram tables, and distribute across all 4 DGX Sparks.
# CKPT_REPO / CKPT_REVISION pick another checkpoint, e.g. CKPT_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
# (official only; serve it with MODEL_NAME=DeepSeek-V4.1-Flash-1214 FRONT_ENCODING=1214).
#
# Usage (from rank 0 after ./build.sh):
#   ./prepare-weights.sh [--official | --abliterated] [--skip-distribute]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"

VARIANT="${MODEL_VARIANT:-official}"
SKIP_DISTRIBUTE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --official) VARIANT="official"; shift ;;
    --abliterated) VARIANT="abliterated"; shift ;;
    --skip-distribute) SKIP_DISTRIBUTE=1; shift ;;
    *) echo "Usage: $0 [--official | --abliterated] [--skip-distribute]"; exit 2 ;;
  esac
done

DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
DEFAULT_CKPT_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
CKPT_REPO="${CKPT_REPO:-$DEFAULT_CKPT_REPO}"
CKPT_REVISION="${CKPT_REVISION:-}"
CKPT_ID="$CKPT_REPO${CKPT_REVISION:+@$CKPT_REVISION}"
if [ "$VARIANT" = "abliterated" ] && [ "$CKPT_REPO" != "$DEFAULT_CKPT_REPO" ]; then
  echo "ERROR: the Keys abliterated overlay is 1017's wo_b; use --official with CKPT_REPO=$CKPT_REPO"
  exit 1
fi
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
if [ ! -f "$FLEET_CONF" ]; then
  echo "ERROR: $FLEET_CONF not found. Copy fleet.conf.example -> fleet.conf first."
  exit 1
fi
# shellcheck disable=SC1090
source "$FLEET_CONF"

test -x "$SRC/engine/build/weights/dsw_convert" || { echo "Run ./build.sh first"; exit 1; }
test -x "$SRC/engine/build/engram/engram_pack" || { echo "Run ./build.sh first"; exit 1; }

HF_BIN="$(command -v hf || command -v huggingface-cli || true)"
if [ -z "$HF_BIN" ]; then
  echo "ERROR: Install huggingface_hub CLI first: pip install -U huggingface_hub"
  exit 1
fi

OFFICIAL_DIR="$DATA_DIR/ckpt-official"
mkdir -p "$DATA_DIR/weights" "$DATA_DIR/engram-src" "$DATA_DIR/engram" \
         "$DATA_DIR/spill" "$DATA_DIR/logs" "$DATA_DIR/service" "$DATA_DIR/bin"

# Existing rank*.dsw and Engram tables are reused below, so they must come from this checkpoint.
# Each directory records its checkpoint in CHECKPOINT; one without it predates CKPT_REPO (1017).
for d in "$DATA_DIR/weights" "$DATA_DIR/engram-src"; do
  have="$(cat "$d/CHECKPOINT" 2>/dev/null || echo "$DEFAULT_CKPT_REPO")"
  if [ "$have" != "$CKPT_ID" ] && { compgen -G "$d/rank*.dsw" || compgen -G "$d/engram*.bin"; } >/dev/null; then
    echo "ERROR: $d holds files converted from $have, not $CKPT_ID; move them aside first"
    exit 1
  fi
  echo "$CKPT_ID" > "$d/CHECKPOINT"
done

echo "=== [1/4] Downloading $CKPT_ID ==="
if [ "$(basename "$HF_BIN")" = "hf" ]; then
  "$HF_BIN" download "$CKPT_REPO" ${CKPT_REVISION:+--revision "$CKPT_REVISION"} --local-dir "$OFFICIAL_DIR"
else
  "$HF_BIN" download "$CKPT_REPO" ${CKPT_REVISION:+--revision "$CKPT_REVISION"} --local-dir "$OFFICIAL_DIR"
fi

CKPT_FOR_CONVERT="$OFFICIAL_DIR"
if [ "$VARIANT" = "abliterated" ]; then
  echo "=== [1b/4] Downloading Keys abliterated wo_b L10-35 overlay (drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) ==="
  ABLIT_DL="$DATA_DIR/ckpt-ablit-overlay"
  VIEW="$DATA_DIR/ckpt-ablit"
  mkdir -p "$ABLIT_DL" "$VIEW"
  "$HF_BIN" download drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated \
    wo_b_l10_35_1017.safetensors --local-dir "$ABLIT_DL"

  find "$OFFICIAL_DIR" -mindepth 1 -maxdepth 1 -printf '%f\n' | while read -r name; do
    [ "$name" = "model.safetensors.index.json" ] && continue
    ln -sfn "$OFFICIAL_DIR/$name" "$VIEW/$name"
  done
  ln -sfn "$ABLIT_DL/wo_b_l10_35_1017.safetensors" "$VIEW/wo_b_l10_35_1017.safetensors"

  python3 - "$OFFICIAL_DIR/model.safetensors.index.json" "$VIEW/model.safetensors.index.json" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
idx = json.load(open(src))
wm = idx["weight_map"]
changed = 0
for key in list(wm):
    parts = key.split(".")
    if len(parts) >= 4 and parts[0] == "layers" and parts[2] == "attn" and parts[3] == "wo_b":
        layer = int(parts[1])
        if 10 <= layer <= 35:
            wm[key] = "wo_b_l10_35_1017.safetensors"
            changed += 1
if changed != 52:
    raise SystemExit(f"Expected 52 wo_b redirects, got {changed}")
json.dump(idx, open(dst, "w"))
print(f"Created abliterated overlay index ({changed} wo_b L10-35 redirects)")
PY
  CKPT_FOR_CONVERT="$VIEW"
fi

echo "=== [2/4] Converting per-rank weights (rank0..rank3.dsw, ~72 GiB each) ==="
for r in 0 1 2 3; do
  dest="$DATA_DIR/weights/rank${r}.dsw"
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" -gt 70000000000 ]; then
    echo "SKIP rank $r ($dest already present)"
    continue
  fi
  "$SRC/engine/build/weights/dsw_convert" --ckpt "$CKPT_FOR_CONVERT" --rank "$r" --out "$dest" --threads 4 --mem-gib 8
done

echo "=== [3/4] Packing Engram tables & installing confidence gates locally ==="
for r in 0 1 2 3; do
  if [ ! -f "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" ] || [ ! -f "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin" ]; then
    "$SRC/engine/build/engram/engram_pack" "$OFFICIAL_DIR" "$DATA_DIR/engram-src" "$r"
  fi
done
if [ ! -f "$DATA_DIR/engram-src/engram_hashmap.bin" ]; then
  python3 "$SRC/engine/engram/py/make_hashmap_stdlib.py" "$OFFICIAL_DIR" "$DATA_DIR/engram-src/engram_hashmap.bin"
fi

ln -sfn "$DATA_DIR/engram-src/engram-l1-r0of4.bin" "$DATA_DIR/engram/engram-l1-r0of4.bin"
ln -sfn "$DATA_DIR/engram-src/engram-l14-r0of4.bin" "$DATA_DIR/engram/engram-l14-r0of4.bin"
ln -sfn "$DATA_DIR/engram-src/engram_hashmap.bin" "$DATA_DIR/engram/engram_hashmap.bin"
cp -f "$ROOT/cfmlp_wave3.bin" "$HOME/cfmlp_wave3.bin"
cp -f "$SRC/tools/stack4/cfmlp_cml.bin" "$HOME/cfmlp_cml.bin"

if [ ! -s "${API_KEY_FILE:-$HOME/api-key}" ]; then
  python3 -c 'import secrets; print("sk-pico-" + secrets.token_hex(24))' > "${API_KEY_FILE:-$HOME/api-key}"
  chmod 600 "${API_KEY_FILE:-$HOME/api-key}"
  echo "Generated API key at ${API_KEY_FILE:-$HOME/api-key}"
fi

if [ "$SKIP_DISTRIBUTE" -eq 1 ]; then
  echo "Skipping distribution (--skip-distribute)."
  exit 0
fi

echo "=== [4/4] Distributing rank shards, Engram tables, and CF_MLP gates to ranks 1..3 ==="
copy_rank() {
  local r="$1" ssh_target="$2" ring_ip="$3"
  local user_part=""
  [[ "$ssh_target" == *"@"* ]] && user_part="${ssh_target%@*}@"
  local xfer="$ssh_target"
  if [ -n "$ring_ip" ] && ssh -n -o BatchMode=yes -o ConnectTimeout=5 "${user_part}${ring_ip}" true >/dev/null 2>&1; then
    xfer="${user_part}${ring_ip}"
  fi
  echo "Copying rank $r -> $xfer"
  ssh -n -o BatchMode=yes "$xfer" "mkdir -p ~/dsgb10/weights ~/dsgb10/engram ~/dsgb10/spill ~/dsgb10/logs ~/dsgb10/service ~/dsgb10/bin"
  scp -o BatchMode=yes "$DATA_DIR/weights/rank${r}.dsw" "${xfer}:~/dsgb10/weights/rank${r}.dsw"
  scp -o BatchMode=yes \
    "$DATA_DIR/engram-src/engram-l1-r${r}of4.bin" \
    "$DATA_DIR/engram-src/engram-l14-r${r}of4.bin" \
    "$DATA_DIR/engram-src/engram_hashmap.bin" \
    "${xfer}:~/dsgb10/engram/"
  scp -o BatchMode=yes "$HOME/cfmlp_wave3.bin" "$HOME/cfmlp_cml.bin" "${xfer}:~/"
}

copy_rank 1 "$RANK1_SSH" "$RANK1_PREV_IP0"
copy_rank 2 "$RANK2_SSH" "$RANK2_PREV_IP0"
copy_rank 3 "$RANK3_SSH" "$RANK3_NEXT_IP0"

echo "=== Weight preparation & distribution complete ==="
