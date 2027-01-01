#!/usr/bin/env bash
# Reproduce the bounded engineering check in an isolated network and PID namespace.
set -eo pipefail
here="$(cd "$(dirname "$0")" && pwd -P)"
profile="${1:-physics}"
case "$profile" in physics|display|xvfb) ;; *) echo "Usage: bash run.sh [physics|display|xvfb]" >&2; exit 2;; esac
run="$(mktemp -d "$here/run.XXXXXXXX")"
printf 'Local run directory %s\n' "$run"
cd "$run"
export HOME="$run/home" TMPDIR="$run/tmp" XDG_CACHE_HOME="$run/cache" XDG_CONFIG_HOME="$run/config" XDG_DATA_HOME="$run/data"
export ROS_HOME="$HOME/ros" ROS_LOG_DIR="$HOME/ros/log" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$ROS_LOG_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONOPTIMIZE
# No fallback to a networked run. Namespace PID 1 exit also reaps interrupted children.
exec unshare --user --map-root-user --net --pid --fork --kill-child bash -e -o pipefail -s -- "$here" "$profile" <<'PRIVATE'
here=$1
profile=$2
ip link set lo up
test "$(ip -o link show | cut -d: -f2 | tr -d ' ')" = lo
test -z "$(ip route show default)"
ulimit -c 0
source /opt/ros/noetic/setup.bash
source /usr/share/gazebo-11/setup.sh
export GAZEBO_PLUGIN_PATH="$PWD:/opt/ros/noetic/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins"
export GAZEBO_MODEL_PATH=/usr/share/gazebo-11/models GAZEBO_MODEL_DATABASE_URI=""
export ROS_MASTER_URI=http://127.0.0.1:31943 GAZEBO_MASTER_URI=http://127.0.0.1:31942
export GAZEBO_IP=127.0.0.1 ROS_IP=127.0.0.1 ROS_HOSTNAME=127.0.0.1 IGN_IP=127.0.0.1 IGN_PARTITION=isolated_tank
/usr/bin/time -o compile.txt -f '%e' g++ -O1 -shared -fPIC "$here/tank.cc" -o libOfflineTank.so $(pkg-config --cflags --libs gazebo jsoncpp) -std=c++17
if test "$profile" = physics; then
    unset DISPLAY
else
    if test -z "${OFFLINE_FFMPEG:-}"; then
        OFFLINE_FFMPEG=$("$here/../../../.venv/bin/python" -B -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
    fi
    export OFFLINE_FFMPEG
    test -x "$OFFLINE_FFMPEG"
fi
if test "$profile" = xvfb; then
    xvfb-run -a -s "-screen 0 1280x720x24 -nolisten tcp" /usr/bin/python3 -Bu "$here/probe.py" "$profile"
else
    /usr/bin/python3 -Bu "$here/probe.py" "$profile"
fi
PRIVATE
