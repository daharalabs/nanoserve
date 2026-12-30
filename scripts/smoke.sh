#!/usr/bin/env bash
# End-to-end smoke test: stamp the environment, get the model, generate offline, start the
# server, and check every endpoint with curl. Exits non-zero at the first failed check and
# prints SMOKE OK only when all of them passed.
#
#   make smoke        # the real model (Qwen/Qwen3-0.6B, or MODEL_ID) on this machine's device
#   make smoke-tiny   # a tiny random checkpoint on CPU: no network, no weights, seconds
#
# Environment:
#   PYTHON          the interpreter that runs the Python steps (default: python; `make` runs
#                   this script under `uv run`, which puts the project's Python on PATH)
#   MODEL_ID        a Hugging Face id (downloaded into ./models) or an existing directory,
#                   which skips the download (default: Qwen/Qwen3-0.6B)
#   HOST, PORT      where the server listens (default: 127.0.0.1:8000)
#   SMOKE_TINY=1    write a tiny checkpoint into a temp dir and serve that. The device is
#                   NANOSERVE_DEVICE when it is set, else cpu.
#   NANOSERVE_DEVICE, NANOSERVE_ATTENTION_BACKEND
#                   read by EngineConfig.from_env in the offline run and the server, so both
#                   reach them unchanged (the Kaggle T4 smoke sets cuda and triton)
#   SMOKE_SERVER_CMD  the command that starts the server (the tests replace it)
#   SMOKE_HEALTH_TIMEOUT  seconds to wait for /health before failing (default: 120)
#   SMOKE_KILL_GRACE      seconds the cleanup waits after SIGTERM before it SIGKILLs the
#                         server and its children (default: 10)
set -euo pipefail

# A relative MODEL_ID that names a directory is relative to where the caller ran this script,
# not to the repository root the script changes into next, so make it absolute first.
if [ "${SMOKE_TINY:-0}" != "1" ] && [ -d "${MODEL_ID:-}" ]; then
  MODEL_ID="$(cd "$MODEL_ID" && pwd)"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-0.6B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SMOKE_TINY="${SMOKE_TINY:-0}"
BASE="http://$HOST:$PORT"
TOTAL=8
HEALTH_TIMEOUT="${SMOKE_HEALTH_TIMEOUT:-120}"
KILL_GRACE="${SMOKE_KILL_GRACE:-10}"

WORK="$(mktemp -d)"
LOG="$WORK/server.log"
SERVER_PID=""

# The pid and every descendant of it, leaves first (the server command may be a shell that
# started the real server).
tree_pids() {
  local pid="$1" child
  for child in $(pgrep -P "$pid" 2>/dev/null || true); do
    tree_pids "$child"
  done
  echo "$pid"
}

any_alive() {
  local pid
  for pid in "$@"; do
    if kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

# Stop the server and its children: SIGTERM, then SIGKILL for whatever is still alive after
# KILL_GRACE seconds. The pids are listed before the first signal, because a child outlives
# a parent that dies of the SIGTERM and is then no longer found by its parent pid.
stop_server() {
  local pids until
  pids="$(tree_pids "$SERVER_PID")"
  # shellcheck disable=SC2086  # one word per pid
  kill $pids 2>/dev/null || true
  until=$((SECONDS + KILL_GRACE))
  # shellcheck disable=SC2086
  while any_alive $pids && [ "$SECONDS" -lt "$until" ]; do
    sleep 0.2
  done
  # shellcheck disable=SC2086
  if any_alive $pids; then
    echo "server still running after ${KILL_GRACE}s; sending SIGKILL" >&2
    # shellcheck disable=SC2086
    kill -9 $pids 2>/dev/null || true
  fi
}

cleanup() {
  if [ -n "$SERVER_PID" ]; then
    stop_server
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT

step() { echo; echo "== $1/$TOTAL $2 =="; }

show_log_tail() {
  echo "--- last lines of the server log ($LOG) ---" >&2
  tail -n 40 "$LOG" >&2 || true
  echo "--- end of the server log ---" >&2
}

# Every failure after the server was started shows the end of its log first: the cleanup that
# runs on exit removes the log, and the server's own error is usually the reason for the failure.
fail() {
  echo "SMOKE FAILED: $*" >&2
  if [ -n "$SERVER_PID" ]; then
    show_log_tail
  fi
  exit 1
}

# Fetch a URL into a file; the HTTP status goes to stdout.
fetch() {
  local out="$1"
  shift
  curl -sS --max-time 120 -o "$out" -w '%{http_code}' "$@"
}

# Run scripts/smoke_check.py; its message says which check failed.
check() {
  "$PYTHON" scripts/smoke_check.py "$@" || fail "check '$1' failed (see above)"
}

command -v "$PYTHON" >/dev/null 2>&1 \
  || fail "PYTHON='$PYTHON' is not an executable; set PYTHON, or run 'make smoke' (uv run puts Python on PATH)"
command -v curl >/dev/null 2>&1 || fail "curl is not installed"

step 1 "environment stamp"
"$PYTHON" scripts/env_report.py || echo "(env_report failed; continuing)"

step 2 "model"
if [ "$SMOKE_TINY" = "1" ]; then
  MODEL_ID="$WORK/tiny-model"
  export NANOSERVE_DEVICE="${NANOSERVE_DEVICE:-cpu}"
  "$PYTHON" scripts/make_tiny_checkpoint.py "$MODEL_ID" || fail "could not write the tiny checkpoint"
  echo "tiny checkpoint at $MODEL_ID, device $NANOSERVE_DEVICE, attention backend ${NANOSERVE_ATTENTION_BACKEND:-reference}"
elif [ -d "$MODEL_ID" ]; then
  echo "using the local directory $MODEL_ID (no download)"
else
  case "$MODEL_ID" in
    /* | ./* | ../* | ~*)
      # download_model.py writes ./models/<org>__<name> for the Hub id <org>/<name>
      model_name="$(basename "$MODEL_ID")"
      case "$model_name" in
        *__*) hub_id="${model_name/__//}" ;;
        *) hub_id="<org>/<name>" ;;
      esac
      fail "model directory '$MODEL_ID' does not exist; download it first with: $PYTHON scripts/download_model.py --model $hub_id"
      ;;
  esac
  "$PYTHON" scripts/download_model.py --model "$MODEL_ID" || fail "could not download '$MODEL_ID'"
fi
export MODEL_ID

step 3 "offline generation"
"$PYTHON" examples/offline_generate.py --model "$MODEL_ID" --max-tokens 16 \
  || fail "offline generation failed"

step 4 "start the server and wait for /health"
if curl -s --max-time 2 -o /dev/null "$BASE/health"; then
  fail "something already answers on $BASE; free the port or set PORT"
fi
if [ -z "${SMOKE_SERVER_CMD:-}" ]; then
  SMOKE_SERVER_CMD="$(printf '%q' "$PYTHON") examples/serve.py --model $(printf '%q' "$MODEL_ID") --host $(printf '%q' "$HOST") --port $PORT"
fi
echo "server command: $SMOKE_SERVER_CMD"
bash -c "$SMOKE_SERVER_CMD" >"$LOG" 2>&1 &
SERVER_PID=$!

started=$SECONDS
deadline=$((started + HEALTH_TIMEOUT))
until curl -sf --max-time 2 -o /dev/null "$BASE/health"; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    fail "server exited before /health answered"
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    fail "/health did not answer within ${HEALTH_TIMEOUT}s"
  fi
  sleep 0.5
done
echo "server healthy after about $((SECONDS - started))s"

step 5 "models, completion and chat"
status="$(fetch "$WORK/models.json" "$BASE/v1/models")" || fail "GET /v1/models: curl failed"
[ "$status" = "200" ] || fail "GET /v1/models answered HTTP $status"
check models "$WORK/models.json" --served "$MODEL_ID"

status="$(fetch "$WORK/completion.json" "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0}')" \
  || fail "POST /v1/completions: curl failed"
[ "$status" = "200" ] || fail "POST /v1/completions answered HTTP $status: $(head -c 300 "$WORK/completion.json")"
check completion "$WORK/completion.json"

status="$(fetch "$WORK/chat.json" "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16, "temperature": 0}')" \
  || fail "POST /v1/chat/completions: curl failed"
[ "$status" = "200" ] || fail "POST /v1/chat/completions answered HTTP $status: $(head -c 300 "$WORK/chat.json")"
check chat "$WORK/chat.json"

step 6 "streaming completion"
status="$(fetch "$WORK/stream.txt" -N "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}}')" \
  || fail "POST /v1/completions (stream): curl failed"
[ "$status" = "200" ] || fail "streaming completion answered HTTP $status: $(head -c 300 "$WORK/stream.txt")"
check stream "$WORK/stream.txt"
"$PYTHON" examples/stream_client.py --base-url "$BASE" \
  --prompt "In one sentence, what does a serving engine do?" --max-tokens 16 \
  || fail "examples/stream_client.py exited non-zero"

step 7 "streaming chat"
status="$(fetch "$WORK/chat-stream.txt" -N "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16, "temperature": 0, "stream": true, "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false}}')" \
  || fail "POST /v1/chat/completions (stream): curl failed"
[ "$status" = "200" ] || fail "streaming chat answered HTTP $status: $(head -c 300 "$WORK/chat-stream.txt")"
check stream "$WORK/chat-stream.txt" --chat

step 8 "oversize request"
status="$(fetch "$WORK/oversize.json" "$BASE/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "hello", "max_tokens": 100000000}')" \
  || fail "POST /v1/completions (oversize): curl failed"
check oversize "$status" "$WORK/oversize.json"

echo
echo "SMOKE OK"
