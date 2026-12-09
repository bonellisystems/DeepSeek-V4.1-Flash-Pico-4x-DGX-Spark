#!/bin/bash
# Launch Pico v2 (spark-max) on 4x NVIDIA DGX Spark.
# Reads .env (copied from .env.example) and fleet.conf (copied from fleet.conf.example).
#
# Usage:
#   ./start.sh                    # Uses PROFILE from .env (default: max-speed)
#   PROFILE=lossless ./start.sh   # Override to strictly lossless mode
#   PROFILE=fast-quality ./start.sh  # Wave 11 max-speed's speed with its quality fixes (docs/FAST-QUALITY.md)
#   PICO_EXTRA="--setenv ..." ./start.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"

# A profile named in the environment (PROFILE=lossless ./start.sh) wins over the one in .env.
ENV_PROFILE="${PROFILE:-}"
[ -f "$ROOT/.env" ] && source "$ROOT/.env"
[ -n "$ENV_PROFILE" ] && PROFILE="$ENV_PROFILE"

PROFILE="${PROFILE:-max-speed}"
MS_DROP="${MS_DROP:-}"   # fast-quality: groups of approximations to leave out (see the profile below)
MODEL_VARIANT="${MODEL_VARIANT:-official}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-1017}"
LISTEN_ADDR="${LISTEN_ADDR:-127.0.0.1 0.0.0.0}"
LISTEN_PORT="${LISTEN_PORT:-8888}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"
DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
USE_HAIRPIN="${USE_HAIRPIN:-1}"
DRAFT_WEIGHTS_TEMPLATE="${DRAFT_WEIGHTS_TEMPLATE:-}"
CF_MLP_FILE="${CF_MLP_FILE:-$ROOT/cfmlp_wave12.bin}"
CF_MLP_LOSSLESS_FILE="${CF_MLP_LOSSLESS_FILE:-$HOME/cfmlp_cml.bin}"
LOOP_ADAPTER_DIR="${LOOP_ADAPTER_DIR:-$DATA_DIR/adapters/r5a/checkpoints/r5a-000300}"
MAX_CTX="${MAX_CTX:-1048576}"
SLOTS="${SLOTS:-126}"
BIG_SLOTS="${BIG_SLOTS:-1}"
WIDE_ROWS="${WIDE_ROWS:-640}"
ENABLE_VISION="${ENABLE_VISION:-0}"
VISION_PORT="${VISION_PORT:-18950}"
# Local additions (.env): the chat encoding (1017, or v41 for the first DeepSeek-V4.1-Flash release),
# another tokenizer file, and more dsfront arguments (e.g. --thinking --effort 25).
ENCODING="${ENCODING:-1017}"
TOKENIZER_FILE="${TOKENIZER_FILE:-}"
FRONT_EXTRA="${FRONT_EXTRA:-}"

TOKENIZER="$DATA_DIR/ckpt-official/tokenizer.json"
[ "$MODEL_VARIANT" = "abliterated" ] && [ -f "$DATA_DIR/ckpt-ablit/tokenizer.json" ] && TOKENIZER="$DATA_DIR/ckpt-ablit/tokenizer.json"
[ -n "$TOKENIZER_FILE" ] && TOKENIZER="$TOKENIZER_FILE"

export FLEET="$FLEET_CONF"
test -f "$FLEET" || { echo "ERROR: Missing $FLEET (copy fleet.conf.example -> fleet.conf)"; exit 1; }
test -x "$SRC/engine/build/server/dsgb10_rank" || { echo "ERROR: Missing dsgb10_rank (run ./build.sh)"; exit 1; }
test -x "$SRC/frontend/target/release/dsfront" || { echo "ERROR: Missing dsfront (run ./build.sh)"; exit 1; }
test -f "$DATA_DIR/weights/rank0.dsw" || { echo "ERROR: Missing rank0.dsw (run ./prepare-weights.sh)"; exit 1; }
test -f "$DATA_DIR/engram/engram_hashmap.bin" || { echo "ERROR: Missing engram_hashmap.bin (run ./prepare-weights.sh)"; exit 1; }
test -f "$TOKENIZER" || { echo "ERROR: Missing tokenizer at $TOKENIZER"; exit 1; }
test -s "$API_KEY_FILE" || { echo "ERROR: Missing API key at $API_KEY_FILE"; exit 1; }

# Common lossless core flags
ARGS=(
  "--max-ctx" "$MAX_CTX" "--slots" "$SLOTS" "--big-slots" "$BIG_SLOTS"
  "--setenv" "DSGB10_BUDGET=1" "--setenv" "DSGB10_DRAFT1=6" "--setenv" "DSGB10_WIDE=$WIDE_ROWS"
  "--setenv" "DSGB10_BATCH_PREFILL=1024,4" "--setenv" "DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35"
  "--draft-head4" "--draft-markov8" "--setenv" "DSGB10_HEAD4_C1=1"
  "--setenv" "DSGB10_CF_ALPHA=1.0" "--setenv" "DSGB10_CERT=2" "--setenv" "DSGB10_WIDE_MOE_BM=auto"
  "--setenv" "DSGB10_WIDE_SH=1" "--setenv" "DSGB10_WIDE_AR=2"
  "--setenv" "DSGB10_PF_TUNE=${PICO_PF_TUNE:-hc,small,down}"
  "--setenv" "DSGB10_PF_DP=1" "--setenv" "DSGB10_PF_SH=1"
  "--setenv" "DSGB10_PF_RSB=16,8,8"
  "--setenv" "DSGB10_DRAFT_MAX=7"
  "--setenv" "DSGB10_REUSE_EXACT=1" "--setenv" "DSGB10_HEADG=2" "--setenv" "DSGB10_HEAD_GEMM=1"
  "--setenv" "DSGB10_WIDE_PIPE=4" "--setenv" "DSGB10_WIDE_ATTN_PIPE=2" "--setenv" "DSGB10_WIDE_PIPE_BLOCKS=12"
  "--setenv" "DSGB10_WIDE_PIPE_MIN=32" "--setenv" "DSGB10_WIDE_ATTN_PIPE_MIN=32"
  "--setenv" "DSGB10_GSAMPLE=1" "--setenv" "DSGB10_GCOUPLE=0.8"
  "--setenv" "DSGB10_GCOUPLE_CF=0.835,-0.044" "--setenv" "DSGB10_CF_TAIL=0.355,0.473"
  "--setenv" "DSGB10_GATE_SEP=1"
  "--setenv" "DSGB10_DRAFT_FP4=79"
  "--setenv" "DSGB10_COPY=1" "--setenv" "DSGB10_COPY_ROWS=64" "--setenv" "DSGB10_COPY_SHARED=0"
  "--setenv" "DSGB10_COPY_ENTER=16" "--setenv" "DSGB10_COPY_SW=1" "--setenv" "DSGB10_COPY_DELTA=1"
  "--setenv" "DSGB10_EXACT_SOLO=136" "--setenv" "DSGB10_NORM_EXACT=1" "--setenv" "DSGB10_WIDE_EXACT=95"
  "--setenv" "DSGB10_WIDE_EXACT_MT=2"
  "--setenv" "DSGB10_END_EARLY=1"
)

# Optional lossless external self-distilled drafter
if [ -n "$DRAFT_WEIGHTS_TEMPLATE" ]; then
  ARGS+=("--draft-weights" "$DRAFT_WEIGHTS_TEMPLATE")
fi

# Optional lossless ConnectX-7 hardware ASIC hairpin
if [ "$USE_HAIRPIN" = "1" ]; then
  ARGS+=("--setenv" "DSGB10_RING_DIRECT=3" "--setenv" "DSGB10_RING_RSBAL=1")
fi

case "$PROFILE" in
  max-speed)
    test -f "$CF_MLP_FILE" || { echo "ERROR: Missing $CF_MLP_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_FILE"
      "--setenv" "DSGB10_WIDE_FP4=0"
      "--setenv" "DSGB10_WIDE_BF16RS=1"
      "--setenv" "DSGB10_WIDE_WOA_FP8=1"
      "--setenv" "DSGB10_WIDE_THRESH=0.12"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,70,0.24"
      "--setenv" "DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35"
      "--setenv" "DSGB10_PF_ATTN32=3"
      "--setenv" "DSGB10_PF_WOA_FP8=1"
      "--setenv" "DSGB10_PF_DENSE_FP4=12"
      "--setenv" "DSGB10_PF_MOE_FP4=1"
      "--setenv" "DSGB10_PF_MHC_PARTS=1"
      "--setenv" "DSGB10_PF_MHC_R=16"
      "--setenv" "DSGB10_PF_MOE_AT=10"
      "--setenv" "DSGB10_PF_MOE_AT_BF16=1"
      "--setenv" "DSGB10_PF_MOE_BF16RS=1"
      "--setenv" "DSGB10_DEC_FP4=15"
      "--setenv" "DSGB10_DEC_FP4_SKIP=2"
      "--setenv" "DSGB10_DEC_GATE=1"
      "--setenv" "DSGB10_DRAFT_DYN=2"
      "--spec-gate" "ratio"
      "--spec-row-ms" "15.39,18.55,21.76,24.63,27.67,30.54,33.44,36.33"
      "--setenv" "DSGB10_THINK_EXACT=3"
      "--setenv" "DSGB10_THINK_OEA=2,24"
      "--setenv" "DSGB10_THINK_EXACT_WIDE_MAXR=0"
      "--setenv" "DSGB10_OEA=2,24,9"
    )
    ;;
  fast-quality)
    # Wave 11's max-speed approximations (4-bit weights, expert pruning, relaxed draft acceptance) with the fixes and
    # settings measured in docs/FAST-QUALITY.md:
    #   relax  accept a draft only when its logit is at most 2 below the top token's: Wave 11 max-speed's rule (any
    #          draft with 0.5% probability) steers long answers into the drafter's repetitive style and loops
    #   prune  kept experts keep their own routing weights (FQ_RENORM=0), and a row's second expert joins the batch's
    #          loaded set when its weight is at least half the first's (FQ_OEA_ADAPT): about half the output shift
    #          of Wave 11 max-speed's pruning, and fewer failed thinking tasks
    #   think  <think> rows of narrow steps (1-2 users) route exactly: pruned, a lone thinking request deliberated
    #          2.5x as long and reached its answer later; in wide steps they keep their top 2 and are not pruned
    #          (THINK_OEA, as Wave 12): 8 thinking users reached their answers 10% sooner, reasoning at lossless length
    #   gate   one-session drafts are gated by the lossless profile's confidence MLP (cfmlp_cml.bin): the one trained
    #          for loose acceptance verifies too many drafts once acceptance is capped
    # MS_DROP="group ..." (from .env or the environment) leaves groups of approximations out; a dropped group runs as
    # in the lossless profile. Groups:
    #   decfp4   4-bit (MXFP4) decode weights and the FP8 router gate
    #   prune    MoE expert pruning (solo and wide)
    #   relax    relaxed draft acceptance
    #   prefill  the 4-bit / FP8 prefill kernels
    #   widefp4  4-bit weights and the BF16 wire in wide (many-stream) decode steps
    # Drafting as validated (Wave 11's shared values, not Wave 12's): copy drafts enter after 32 repeated tokens (with 16
    # and relaxed acceptance, held-out long code looped), the drafter's 4-bit layers as before, and no deep-draft gate
    # rescale (CF_TAIL was fitted for cfmlp_wave12.bin).
    test -f "$CF_MLP_LOSSLESS_FILE" || { echo "ERROR: Missing $CF_MLP_LOSSLESS_FILE"; exit 1; }
    ms_keep() { case " ${MS_DROP//,/ } " in *" $1 "*) return 1 ;; esac; return 0; }
    ARGS+=("--setenv" "DSGB10_CF_MLP=$CF_MLP_LOSSLESS_FILE" "--setenv" "DSGB10_DRAFT_DYN=3" "--setenv" "DSGB10_THINK_EXACT=1")
    ARGS+=("--setenv" "DSGB10_COPY_ENTER=32" "--setenv" "DSGB10_DRAFT_FP4=111" "--setenv" "DSGB10_CF_TAIL=1,0")
    if ms_keep widefp4; then
      ARGS+=("--setenv" "DSGB10_WIDE_FP4=15" "--setenv" "DSGB10_WIDE_THRESH=0.12" "--setenv" "DSGB10_WIDE_COST=24,2.2,70,0.24")
    else
      ARGS+=("--setenv" "DSGB10_WIDE_COST=24,2.2,57,1.1" "--setenv" "DSGB10_WIDE_BF16RS=0")
    fi
    if ms_keep decfp4; then
      ARGS+=(
        "--setenv" "DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35"
        "--setenv" "DSGB10_DEC_FP4=15" "--setenv" "DSGB10_DEC_FP4_SKIP=2" "--setenv" "DSGB10_DEC_GATE=1"
      )
    else
      ARGS+=("--setenv" "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60")
    fi
    if ms_keep prefill; then
      ARGS+=(
        "--setenv" "DSGB10_PF_ATTN32=3" "--setenv" "DSGB10_PF_WOA_FP8=1" "--setenv" "DSGB10_PF_DENSE_FP4=12"
        "--setenv" "DSGB10_PF_MOE_FP4=1" "--setenv" "DSGB10_PF_MHC_PARTS=1" "--setenv" "DSGB10_PF_MHC_R=16"
        "--setenv" "DSGB10_PF_MOE_AT=10" "--setenv" "DSGB10_PF_MOE_AT_BF16=1" "--setenv" "DSGB10_PF_MOE_BF16RS=1"
      )
    else
      ARGS+=("--setenv" "DSGB10_PF_ATTN32=1" "--setenv" "DSGB10_PF_MOE_AT=0")
    fi
    # relax: greedy (T=0) one-user steps only. Sampled requests at T <= 0.25 relaxed with a raw logit gap of 1.8 in
    # Wave 11's max-speed (a ratio of about 1/8000 at T=0.2): 1 of 18 long T=0.2 answers looped; without it 0 of 18, and
    # a gap consistent with the temperature (0.4) was no faster.
    if ms_keep relax; then
      ARGS+=(
        "--setenv" "DSGB10_RELAX_P=0.005" "--setenv" "DSGB10_RELAX_THRESH=0.05" "--setenv" "DSGB10_RELAX_MAXT=0"
        "--setenv" "DSGB10_RELAX_NOREP=2048" "--setenv" "DSGB10_RELAX=2.0"
      )
    fi
    if ms_keep prune; then
      ARGS+=(
        "--setenv" "DSGB10_MOE_PRUNE=0.14,4,1.0,1,0" "--setenv" "DSGB10_OEA=1,24,9" "--setenv" "DSGB10_MOE_PRUNE_WIDE=0.0,2,1"
        "--setenv" "DSGB10_FQ_RENORM=0" "--setenv" "DSGB10_FQ_OEA_ADAPT=2,0.5"
        "--setenv" "DSGB10_THINK_EXACT=3" "--setenv" "DSGB10_THINK_MINK=6" "--setenv" "DSGB10_THINK_OEA=2,24"
      )
    fi
    ;;
  lossless)
    test -f "$CF_MLP_LOSSLESS_FILE" || { echo "ERROR: Missing $CF_MLP_LOSSLESS_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_LOSSLESS_FILE"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,57,1.1"
      "--setenv" "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
      "--setenv" "DSGB10_PF_ATTN32=1"
      "--setenv" "DSGB10_PF_MOE_AT=0"
      "--setenv" "DSGB10_DRAFT_DYN=5"
      "--setenv" "DSGB10_WIDE_BF16RS=0"
    )
    ;;
  *)
    echo "ERROR: Unknown PROFILE='$PROFILE' (expected: max-speed | fast-quality | lossless)"
    exit 2
    ;;
esac

# Local addition: MS_SET="NAME=VALUE ..." (from .env or the environment) sets more engine variables after the
# profile's own; the engine takes the last value of a variable. Example: MS_SET="THINK_EXACT=7".
for kv in ${MS_SET:-}; do ARGS+=("--setenv" "DSGB10_${kv#DSGB10_}"); done

if [ "$ENABLE_VISION" = "1" ]; then
  "$ROOT/vision-enc.sh" || echo "WARNING: vision sidecar failed to start; text serving continues."
fi

FRONT_LOOP_ARGS=""
if [ -f "$LOOP_ADAPTER_DIR/loop.json" ]; then
  ARGS+=("--setenv" "DSGB10_LOOP_ADAPTER=$LOOP_ADAPTER_DIR")
  FRONT_LOOP_ARGS="--loop-alias"
fi

export DSGB10_PROD=1
export DSGB10_ADDR="$LISTEN_ADDR"
export DSGB10_PORT="$LISTEN_PORT"
export DSGB10_KEY_FILE="$API_KEY_FILE"
export DSGB10_ENGINE_ARGS="${ARGS[*]} ${PICO_EXTRA:-}"
export DSGB10_FRONT_ARGS="--tokenizer $TOKENIZER --model-name $MODEL_NAME --encoding $ENCODING --prediction --max-image-rows-in-flight 40000 --top-p 1.0 --thinking-reserve 8192 --thinking-reserve-min 2048 $FRONT_LOOP_ARGS ${PICO_FRONT_EXTRA:-}"
[ "$ENABLE_VISION" = "1" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --vision-addr 127.0.0.1:$VISION_PORT"
[ -n "$FRONT_EXTRA" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS $FRONT_EXTRA"

echo "Starting Pico v2 (spark-max) | profile=$PROFILE${MS_DROP:+ without: $MS_DROP}${MS_SET:+ set: $MS_SET} | hairpin=$USE_HAIRPIN | port=$LISTEN_PORT | encoding=$ENCODING | slots=$SLOTS/$BIG_SLOTS"
cd "$SRC"
exec engine/server/service.sh start
