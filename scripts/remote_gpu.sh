#!/usr/bin/env bash
# Fire-and-forget remote GPU dispatcher for 192.168.0.137 (RTX 4090).
# Allows the local MacBook to sleep/disconnect immediately after `launch`.
set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-dean@192.168.0.137}"
REMOTE_DIR="${REMOTE_DIR:-~/code/subliminal-quant}"
UNIT_NAME="${UNIT_NAME:-subliminal-v2}"
PIPELINE_SCRIPT="${PIPELINE_SCRIPT:-scripts/run_v2_pipeline.py}"
LOG_NAME="${LOG_NAME:-v2_pipeline.log}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=8)

usage() {
  cat <<'EOF'
Usage: bash scripts/remote_gpu.sh <command> [args...]

Commands:
  check                   Verify SSH access, GPU status, disk space, remote repo, and Python venv
  sync                    Rsync src/, scripts/, tests/, pyproject.toml to remote host (never overwrites results/)
  launch [pipeline args]  Sync code and start scripts/run_v2_pipeline.py detached (survives local sleep/disconnect)
  status                  Show GPU utilization, detached job status, results/v2_status.json, and recent log lines
  pull                    Rsync results/ and logs/ from remote host back to local repo
  stop                    Stop the running detached pipeline on the remote host
  dashboard [start|stop|status]  Manage detached live web dashboard on http://<host>:8765

Environment overrides:
  REMOTE_HOST=dean@192.168.0.137   REMOTE_DIR=~/code/subliminal-quant   UNIT_NAME=subliminal-v2
EOF
}

cmd_check() {
  ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" <<'REMOTE'
set -euo pipefail
RDIR="${1/#\~/$HOME}"
echo "Host: $(hostname) ($(uname -m))"
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
df -h "$HOME" | tail -n 1
echo "Tools: tmux=$(command -v tmux || echo missing) systemd-run=$(command -v systemd-run || echo missing) git=$(command -v git || echo missing)"
echo "Linger: $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"
if [ -d "$RDIR" ]; then
  echo "Remote repo exists: $RDIR"
  if [ -x "$RDIR/.venv/bin/python" ]; then
    "$RDIR/.venv/bin/python" -c "
for m in ['torch','transformers','peft','bitsandbytes','datasets','gptqmodel']:
    try:
        mod = __import__(m)
        print(f'  {m}: {getattr(mod, \"__version__\", \"ok\")}')
    except Exception:
        print(f'  {m}: MISSING')
"
  else
    echo "  .venv/bin/python NOT FOUND in $RDIR"
  fi
else
  echo "Remote repo not found at $RDIR (override REMOTE_DIR=... if located elsewhere)"
fi
REMOTE
}

cmd_sync() {
  echo "=== Syncing code to ${REMOTE_HOST}:${REMOTE_DIR} ==="
  rsync -avz --delete \
    --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REPO_ROOT}/src/" "${REMOTE_HOST}:${REMOTE_DIR}/src/"
  rsync -avz \
    --exclude='__pycache__' --exclude='*.pyc' \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REPO_ROOT}/scripts/" "${REMOTE_HOST}:${REMOTE_DIR}/scripts/"
  rsync -avz \
    --exclude='__pycache__' --exclude='*.pyc' \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REPO_ROOT}/tests/" "${REMOTE_HOST}:${REMOTE_DIR}/tests/"
  rsync -avz \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REPO_ROOT}/pyproject.toml" "${REMOTE_HOST}:${REMOTE_DIR}/pyproject.toml"
  echo "=== Code sync complete ==="
}

cmd_launch() {
  cmd_sync
  local escaped_args=()
  local a
  for a in "$@"; do
    escaped_args+=("$(printf '%q' "$a")")
  done
  echo "=== Launching detached pipeline (${UNIT_NAME}) on ${REMOTE_HOST} ==="
  ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- \
    "$(printf '%q' "$REMOTE_DIR")" \
    "$(printf '%q' "$UNIT_NAME")" \
    "$(printf '%q' "$PIPELINE_SCRIPT")" \
    "$(printf '%q' "$LOG_NAME")" \
    "${escaped_args[@]}" <<'REMOTE'
set -euo pipefail
RDIR="${1/#\~/$HOME}"
UNIT="$2"
PSCRIPT="$3"
LNAME="$4"
shift 4
EXTRA=""
if [ "$#" -gt 0 ]; then
  printf -v EXTRA ' %q' "$@"
fi
cd "$RDIR"
mkdir -p logs results
LOGFILE="$RDIR/logs/$LNAME"
PY="$RDIR/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "ERROR: $PY not found" >&2
  exit 1
fi

# Ensure editable package is active
"$PY" -m pip install --no-deps --no-build-isolation -e . >/dev/null 2>&1 || true

# Write a self-contained launcher script to avoid nested shell quoting issues
LAUNCHER="$RDIR/logs/launch_${UNIT}.sh"
cat > "$LAUNCHER" <<LAUNCH_EOF
#!/usr/bin/env bash
set -euo pipefail
cd "$RDIR"
echo "=== LAUNCH \$(date -u +%Y-%m-%dT%H:%M:%SZ) script:${PSCRIPT} args:${EXTRA} ===" >> "$LOGFILE"
exec "$PY" -u "${PSCRIPT}" --python "$PY"${EXTRA} >> "$LOGFILE" 2>&1
LAUNCH_EOF
chmod +x "$LAUNCHER"

if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$UNIT" 2>/dev/null; then
    echo "Session '$UNIT' is already running! Check with 'status' or stop first." >&2
    exit 1
  fi
  tmux new-session -d -s "$UNIT" "$LAUNCHER"
  echo "Started detached tmux session: $UNIT (log: $LOGFILE)"
elif command -v systemd-run >/dev/null 2>&1; then
  systemd-run --user --unit="$UNIT" --working-directory="$RDIR" "$LAUNCHER"
  echo "Started detached systemd user unit: $UNIT (log: $LOGFILE)"
else
  nohup "$LAUNCHER" </dev/null >/dev/null 2>&1 &
  echo "Started detached nohup PID $! (log: $LOGFILE)"
fi
REMOTE
  echo "=== Dispatched! Safe to close/sleep this machine now. ==="
}

cmd_status() {
  ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" "$UNIT_NAME" <<'REMOTE'
set -euo pipefail
RDIR="$1"
UNIT="$2"
eval RDIR="$RDIR"
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader
echo "=== Process Status ==="
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$UNIT" 2>/dev/null; then
  echo "tmux session '$UNIT': RUNNING"
elif systemctl --user is-active --quiet "${UNIT}.service" 2>/dev/null; then
  echo "systemd user unit '${UNIT}.service': RUNNING"
else
  echo "No active '$UNIT' session/unit detected"
fi
if [ -f "$RDIR/results/v2_status.json" ]; then
  echo "=== results/v2_status.json ==="
  cat "$RDIR/results/v2_status.json"
fi
if [ -f "$RDIR/logs/v2_pipeline.log" ]; then
  echo "=== Tail of logs/v2_pipeline.log ==="
  tail -n 25 "$RDIR/logs/v2_pipeline.log"
fi
REMOTE
}

cmd_pull() {
  mkdir -p "${REPO_ROOT}/results" "${REPO_ROOT}/logs"
  echo "=== Pulling results/ and logs/ from ${REMOTE_HOST}:${REMOTE_DIR} ==="
  rsync -avz \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REMOTE_HOST}:${REMOTE_DIR}/results/" "${REPO_ROOT}/results/"
  rsync -avz \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REMOTE_HOST}:${REMOTE_DIR}/logs/" "${REPO_ROOT}/logs/" || true
  echo "=== Pull complete ==="
}

cmd_stop() {
  ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$UNIT_NAME" <<'REMOTE'
UNIT="$1"
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$UNIT" 2>/dev/null; then
  tmux kill-session -t "$UNIT"
  echo "Killed tmux session '$UNIT'"
fi
if systemctl --user is-active --quiet "${UNIT}.service" 2>/dev/null; then
  systemctl --user stop "${UNIT}.service"
  echo "Stopped systemd unit '${UNIT}.service'"
fi
REMOTE
}

cmd_dashboard() {
  local action="${1:-start}"
  local dash_port="${DASH_PORT:-8765}"
  local dash_unit="${DASH_UNIT:-subliminal-dash}"
  case "$action" in
    start)
      cmd_sync
      ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" "$dash_unit" "$dash_port" "$UNIT_NAME" <<'REMOTE'
set -euo pipefail
RDIR="${1/#\~/$HOME}"
DUNIT="$2"
DPORT="$3"
PUNIT="$4"
cd "$RDIR"
mkdir -p logs
PY="$RDIR/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
if command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t "$DUNIT" 2>/dev/null; then
    tmux kill-session -t "$DUNIT"
  fi
  tmux new-session -d -s "$DUNIT" "cd '$RDIR' && '$PY' scripts/v2_dashboard.py --host 0.0.0.0 --port '$DPORT' --tmux-session '$PUNIT' >> '$RDIR/logs/v2_dashboard.log' 2>&1"
  echo "Started detached dashboard tmux session '$DUNIT' on port $DPORT"
else
  nohup "$PY" scripts/v2_dashboard.py --host 0.0.0.0 --port "$DPORT" --tmux-session "$PUNIT" >> "$RDIR/logs/v2_dashboard.log" 2>&1 </dev/null &
  echo "Started detached dashboard PID $! on port $DPORT"
fi
REMOTE
      local host_ip="${REMOTE_HOST#*@}"
      echo "=== Live Dashboard URL: http://${host_ip}:${dash_port} ==="
      ;;
    stop)
      ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$dash_unit" <<'REMOTE'
DUNIT="$1"
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$DUNIT" 2>/dev/null; then
  tmux kill-session -t "$DUNIT"
  echo "Stopped dashboard session '$DUNIT'"
else
  echo "Dashboard session '$DUNIT' is not running"
fi
REMOTE
      ;;
    status)
      ssh "${SSH_OPTS[@]}" "$REMOTE_HOST" bash -s -- "$dash_unit" "$dash_port" <<'REMOTE'
DUNIT="$1"
DPORT="$2"
if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$DUNIT" 2>/dev/null; then
  echo "Dashboard tmux '$DUNIT': RUNNING (port $DPORT)"
else
  echo "Dashboard tmux '$DUNIT': STOPPED"
fi
REMOTE
      ;;
    *)
      echo "Usage: remote_gpu.sh dashboard [start|stop|status]" >&2
      exit 1
      ;;
  esac
}

CMD="${1:-}"
shift || true
case "$CMD" in
  check)     cmd_check "$@" ;;
  sync)      cmd_sync "$@" ;;
  launch)    cmd_launch "$@" ;;
  status)    cmd_status "$@" ;;
  pull)      cmd_pull "$@" ;;
  stop)      cmd_stop "$@" ;;
  dashboard) cmd_dashboard "$@" ;;
  *)         usage; exit 1 ;;
esac
