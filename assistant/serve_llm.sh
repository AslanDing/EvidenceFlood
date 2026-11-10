#!/bin/bash
# Start the page's LLM: ollama serving gemma 4 (gemma4:26b-a4b-it-mtp-q4_K_M, about 26B parameters), on 127.0.0.1:11535.
# Picks the GPU with the most free memory (needs >= MINFREE MiB, default 22000; the model takes about 20 GB while
# loaded) unless GPU=<index> is given.  The model unloads after OLLAMA_KEEP_ALIVE without requests.
#   OLLAMA_BIN=<path to ollama>  OLLAMA_MODELS=<model folder>  bash assistant/serve_llm.sh
#   bash assistant/serve_llm.sh stop
#   (first time: OLLAMA_HOST=127.0.0.1:11535 ollama pull gemma4:26b-a4b-it-mtp-q4_K_M)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN=${OLLAMA_BIN:-ollama}
PIDF=$HERE/web/logs/ollama.pid
mkdir -p "$HERE/web/logs"
if [ "${1:-}" = "stop" ]; then
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then kill "$(cat "$PIDF")"; echo "stopped $(cat "$PIDF")"; rm -f "$PIDF"
  else echo "no server started from here is running"; fi
  exit 0
fi
if curl -s -m 3 http://127.0.0.1:11535/api/version > /dev/null; then echo "already running on 127.0.0.1:11535"; exit 0; fi
if [ -z "${GPU:-}" ]; then
  read -r GPU FREE < <(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits |
                       awk -F', ' '{print $1, $3-$2}' | sort -k2 -n -r | head -1)
  [ "$FREE" -ge "${MINFREE:-22000}" ] || { echo "no GPU with ${MINFREE:-22000} MiB free (best: GPU $GPU, $FREE MiB)"; exit 1; }
  echo "GPU $GPU has $FREE MiB free"
fi
export CUDA_VISIBLE_DEVICES=$GPU OLLAMA_HOST=127.0.0.1:11535 OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE:-20m}
export OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES=-1          # run on CUDA, never on the Vulkan backend
setsid nohup "$BIN" serve > "$HERE/web/logs/ollama.log" 2>&1 < /dev/null &
echo $! > "$PIDF"
for i in $(seq 1 30); do
  curl -s -m 2 http://127.0.0.1:11535/api/version > /dev/null && { echo "ollama up on 127.0.0.1:11535 (GPU $GPU, pid $(cat "$PIDF"))"; exit 0; }
  sleep 1
done
echo "ollama did not come up; see $HERE/web/logs/ollama.log"; exit 1
