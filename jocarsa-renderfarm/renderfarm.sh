#!/usr/bin/env bash
# jocarsa | renderfarm v4.1 — launch, manage, and submit jobs from one terminal.
# Place this script beside app.py and render_queue.py.
set -euo pipefail

BASE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON="$BASE/.venv/bin/python"
DATA="$(realpath -m -- "${RENDERFARM_DATA:-$BASE/data}")"
export RENDERFARM_DATA="$DATA"
export PYTHONUNBUFFERED=1
PORT="${RENDERFARM_PORT:-5001}"
RUN="$DATA/launcher"

usage() {
    cat <<'EOF'
Usage:
  ./renderfarm.sh                         Start scheduler and Flask
  ./renderfarm.sh start [worker options]  Start in background
  ./renderfarm.sh stop                    Gracefully stop both
  ./renderfarm.sh restart [worker opts]    Stop, then start
  ./renderfarm.sh hard-reset [worker opts] Force-stop and restart, retaining data
  ./renderfarm.sh clean --yes [worker opts] Delete ALL data and restart
  ./renderfarm.sh status                  Show process status
  ./renderfarm.sh logs                    Follow both service logs
  ./renderfarm.sh add SOURCE W H SECONDS [FPS] [options]
  ./renderfarm.sh list | stats | show ID | pause [ID] | resume [ID] | parallel [on|off|status|N]
  ./renderfarm.sh cancel ID | retry ID | delete ID | recover ID | log ID

Examples:
  ./renderfarm.sh start --max-parallel 4 --cpu-target 95
  ./renderfarm.sh add examples/animation.html 1920 1080 60 30 --no-sandbox

Optional environment variables: RENDERFARM_DATA, RENDERFARM_PORT (default 5001).
The dashboard binds to 127.0.0.1. No virtualenv activation is necessary.
EOF
}

require_python() {
    [[ -x "$PYTHON" ]] || {
        printf 'Virtual environment missing. Run ./install.sh in %s first.\n' "$BASE" >&2
        exit 1
    }
    [[ -f "$BASE/render_queue.py" && -f "$BASE/app.py" ]] || {
        echo 'Place this launcher in the Renderfarm project directory.' >&2
        exit 1
    }
}

# Linux process identity: PID + boot ID + /proc start time.
# Never signal a PID loaded from an old file without checking its identity.
BOOT_ID="$(cat /proc/sys/kernel/random/boot_id)"
process_start() {
    local pid="$1" line remainder
    local -a fields
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    IFS= read -r line 2>/dev/null < "/proc/$pid/stat" || return 1
    remainder="${line##*) }"
    read -r -a fields <<< "$remainder"
    [[ "${fields[0]:-}" != Z && "${fields[0]:-}" != X && -n "${fields[19]:-}" ]] || return 1
    printf '%s\n' "${fields[19]}"
}

live_pid() {
    local service="$1" pid boot started actual
    [[ -r "$RUN/$service.pid" ]] || return 1
    read -r pid boot started < "$RUN/$service.pid" || return 1
    [[ "$boot" == "$BOOT_ID" && "$pid" =~ ^[0-9]+$ ]] || return 1
    actual="$(process_start "$pid")" || return 1
    [[ "$actual" == "$started" ]] || return 1
    printf '%s\n' "$pid"
}

start_service() {
    local name="$1" pid stamp
    shift
    if pid="$(live_pid "$name")"; then
        printf '%s already running (PID %s).\n' "$name" "$pid"
        return 0
    fi
    rm -f -- "$RUN/$name.pid"
    # Close the launcher's flock FD so children never retain that lock.
    # Run inside the project, even when the launcher is invoked by absolute path.
    (
        cd -- "$BASE"
        export RENDERFARM_MANAGED=1
        exec nohup "$PYTHON" -u "$BASE/supervise.py" "$@" </dev/null >>"$RUN/$name.log" 2>&1 9>&-
    ) &
    pid=$!
    stamp="$(process_start "$pid")" || {
        echo "$name exited immediately; see $RUN/$name.log" >&2
        return 1
    }
    printf '%s %s %s\n' "$pid" "$BOOT_ID" "$stamp" > "$RUN/$name.pid.tmp"
    mv -f -- "$RUN/$name.pid.tmp" "$RUN/$name.pid"
    printf 'Started %s (PID %s).\n' "$name" "$pid"
}

stop_service() {
    local name="$1" pid
    if pid="$(live_pid "$name")"; then
        printf 'Stopping %s (PID %s)...\n' "$name" "$pid"
        kill -TERM "$pid" || true
    fi
}

wait_stopped() {
    local name="$1" i
    for ((i=0;i<60;i++)); do
        if ! live_pid "$name" >/dev/null; then
            rm -f -- "$RUN/$name.pid"
            return 0
        fi
        sleep 1
    done
    printf '%s is still stopping. Check its log; it has not been force-killed.\n' "$name" >&2
    return 1
}

dashboard_ready() {
    "$PYTHON" - "$1" <<'PY'
import sys
import urllib.request
try:
    # Ignore ambient proxy settings for the loopback check.
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{sys.argv[1]}/api/jobs", timeout=1) as r:
        if r.status != 200:
            raise OSError("HTTP status")
except Exception:
    sys.exit(1)
PY
}

do_start() {
    require_python
    [[ "$PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$PORT >= 1 && 10#$PORT <= 65535 )) || {
        echo 'Invalid RENDERFARM_PORT (1–65535 required).' >&2
        return 1
    }
    PORT="$((10#$PORT))"
    if live_pid dashboard >/dev/null && [[ -r "$RUN/dashboard.port" ]]; then
        local current_port
        current_port="$(cat "$RUN/dashboard.port")"
        if [[ "$current_port" != "$PORT" ]]; then
            printf 'Dashboard is already on port %s. Stop it before changing ports.\n' "$current_port" >&2
            return 1
        fi
    fi
    local new_worker=0 new_dashboard=0
    if ! live_pid worker >/dev/null; then new_worker=1; fi
    if ! live_pid dashboard >/dev/null; then
        new_dashboard=1
        # Test that the port can be bound before admitting new render jobs.
        "$PYTHON" - "$PORT" <<'PY' || return 1
import socket, sys
try:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", int(sys.argv[1])))
except OSError as exc:
    print(f"Dashboard port {sys.argv[1]} cannot be bound: {exc}", file=sys.stderr)
    sys.exit(1)
PY
    fi
    if ! start_service worker "$BASE/render_queue.py" worker "$@"; then
        return 1
    fi
    if ! start_service dashboard "$BASE/app.py" --host 127.0.0.1 --port "$PORT"; then
        if ((new_worker)); then stop_service worker; wait_stopped worker || true; fi
        return 1
    fi
    printf '%s\n' "$PORT" > "$RUN/dashboard.port"
    local i
    for ((i=0;i<20;i++)); do
        if ! live_pid worker >/dev/null || ! live_pid dashboard >/dev/null; then
            break
        fi
        if dashboard_ready "$PORT"; then
            # Give an immediate worker-lock or dependency error time to surface.
            sleep 0.5
            if live_pid worker >/dev/null && live_pid dashboard >/dev/null; then
                printf '\nRenderfarm is running.\nDashboard: http://127.0.0.1:%s\nLogs: %s\n' "$PORT" "$RUN"
                printf 'Submit jobs in this same terminal: ./renderfarm.sh add SOURCE WIDTH HEIGHT SECONDS [FPS]\n'
                return 0
            fi
            break
        fi
        sleep 0.5
    done
    echo 'Startup did not succeed. See the service logs below.' >&2
    tail -n 12 "$RUN/worker.log" "$RUN/dashboard.log" >&2 || true
    if ((new_dashboard)); then stop_service dashboard; fi
    if ((new_worker)); then stop_service worker; fi
    if ((new_dashboard)); then wait_stopped dashboard || true; fi
    if ((new_worker)); then wait_stopped worker || true; fi
    return 1
}

do_stop() {
    local result=0
    # SIGTERM lets the adaptive worker close/recover checkpoints and requeue.
    stop_service worker
    stop_service dashboard
    wait_stopped worker || result=1
    wait_stopped dashboard || result=1
    if ((result==0)); then
        rm -f -- "$RUN/dashboard.port"
        echo 'Renderfarm stopped. Queue, logs and videos retained.'
    fi
    return "$result"
}

do_hard_stop() {
    require_python
    "$PYTHON" "$BASE/hard_stop.py" "$DATA"
    # Never remove a lock held by a surviving renderer or external worker.
    if [[ -e "$DATA/worker.lock" ]]; then
        flock -n "$DATA/worker.lock" true || {
            echo 'Worker lock is still held; refusing to continue.' >&2
            return 1
        }
    fi
    rm -f -- "$RUN/worker.pid" "$RUN/dashboard.pid" "$RUN/dashboard.port"
}

do_clean() {
    if [[ "${1:-}" != --yes ]]; then
        echo 'WARNING: deletes ALL jobs, completed videos, temporary files and logs.' >&2
        echo 'Run ./renderfarm.sh clean --yes to confirm.' >&2
        return 2
    fi
    shift
    # Only permit recursive deletion of the dedicated default data directory.
    if [[ "$DATA" != "$BASE/data" || -L "$BASE/data" || -L "$RUN" ]]; then
        echo 'Clean refused: use a real, default project data directory.' >&2
        return 1
    fi
    do_hard_stop || return 1
    # Retain the launcher lock inode while this command owns it.
    find "$DATA" -mindepth 1 -maxdepth 1 ! -name launcher -exec rm -rf -- {} + || return 1
    find "$RUN" -mindepth 1 -maxdepth 1 ! -name launch.lock -exec rm -rf -- {} + || return 1
    echo 'All queue data and videos deleted.'
    do_start "$@"
}

do_status() {
    local name pid port
    for name in worker dashboard; do
        if pid="$(live_pid "$name")"; then
            printf '%-10s running (PID %s)\n' "$name" "$pid"
        else
            printf '%-10s stopped (launcher-managed process)\n' "$name"
        fi
    done
    if live_pid dashboard >/dev/null && [[ -r "$RUN/dashboard.port" ]]; then
        port="$(cat "$RUN/dashboard.port")"
        printf 'Dashboard: http://127.0.0.1:%s\n' "$port"
    fi
    printf 'Logs: %s\n' "$RUN"
}

command="${1:-start}"
if (($#)); then shift; fi
case "$command" in
    help|-h|--help)
        usage ;;
    start|stop|restart|hard-reset|clean|status)
        mkdir -p -- "$RUN"
        # Serialize starts/stops to avoid duplicate processes.
        exec 9>"$RUN/launch.lock"
        flock -x 9
        case "$command" in
            start) do_start "$@" ;;
            stop) do_stop ;;
            restart) do_stop && do_start "$@" ;;
            hard-reset) do_hard_stop && do_start "$@" ;;
            clean) do_clean "$@" ;;
            status) do_status ;;
        esac ;;
    logs)
        mkdir -p -- "$RUN"
        touch -- "$RUN/worker.log" "$RUN/dashboard.log"
        exec tail -n 40 -F -- "$RUN/worker.log" "$RUN/dashboard.log" ;;
    add|list|stats|show|pause|resume|parallel|cancel|retry|delete|recover|log)
        require_python
        # Preserve the caller's working directory for relative HTML paths.
        exec "$PYTHON" -u "$BASE/render_queue.py" "$command" "$@" ;;
    *)
        echo "Unknown command: $command" >&2
        usage >&2
        exit 2 ;;
esac
