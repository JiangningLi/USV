#!/usr/bin/env bash
# ==============================================================================
# 无人船 MAVROS 开机自启动脚本（由 usv-mavros.service 调用）
# 安装路径: /usr/local/bin/usv_start_mavros.sh
# 配置文件: /etc/usv_mavros.conf
# ==============================================================================
CONF="/etc/usv_mavros.conf"
if [ ! -f "$CONF" ]; then
  echo "[usv-mavros] 缺少配置文件: $CONF"
  exit 1
fi
# shellcheck source=/dev/null
source "$CONF"

# 清除可能存在的 ROS 2 环境变量（兼容双 ROS 系统）
unset ROS_DISTRO ROS_PYTHON_VERSION ROS_VERSION AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export PYTHONPATH=""
export ROS_HOME="${HOME}/.ros"
export ROS_LOG_DIR="${HOME}/.ros/log"

# 仅在确认是 ~/.ros/log 目录时，只清理 ROS UUID 运行日志目录与 *.log 文件，绝不误删无关文件
prune_ros_logs() {
  local log_dir="$1"
  case "$log_dir" in
    */.ros/log) ;;
    *) return 0 ;;
  esac
  [ -d "$log_dir" ] && [ ! -L "$log_dir" ] || return 0

  # 1) 删除超过 2 天的标准 ROS UUID 日志目录与历史 .log 文件
  find "$log_dir" -mindepth 1 -maxdepth 1 -type d \
    -regextype posix-extended -regex '.*/[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}' -mtime +2 \
    -exec rm -rf {} + 2>/dev/null || true
  find "$log_dir" -mindepth 1 -maxdepth 1 -type f \
    \( -name '*.log' -o -name '*.log.*' \) -mtime +2 \
    -exec rm -f {} + 2>/dev/null || true

  # 2) 标准 ROS UUID 日志目录最多保留最近 8 次启动
  local count=0 entry
  while IFS= read -r entry; do
    [ -n "$entry" ] || continue
    [ -d "${log_dir}/${entry}" ] || continue
    [[ "$entry" =~ ^[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || continue
    count=$((count + 1))
    if [ "$count" -gt 8 ]; then
      rm -rf "$log_dir/$entry" 2>/dev/null || true
    fi
  done < <(ls -1t "$log_dir" 2>/dev/null || true)
}

prune_ros_logs "$ROS_LOG_DIR"

# shellcheck source=/dev/null
source /opt/ros/noetic/setup.bash
if [ -n "${ROS_WS:-}" ] && [ -f "${ROS_WS}/devel/setup.bash" ]; then
  # shellcheck source=/dev/null
  source "${ROS_WS}/devel/setup.bash"
fi
set -e

if [ -n "${USV_NS:-}" ]; then
  export ROS_NAMESPACE="$USV_NS"
fi

# 等待飞控串口就绪（最多 30 秒，兼容 auto:921600 / auto 与显式串口路径）
FCU_URL="${FCU_URL:-auto:921600}"
FCU_DEV="${FCU_URL%%:*}"
if [ "$FCU_URL" = "$FCU_DEV" ]; then
  FCU_BAUD="921600"
else
  FCU_BAUD="${FCU_URL#*:}"
  [ -n "$FCU_BAUD" ] || FCU_BAUD="921600"
fi

if [ "$FCU_DEV" = "auto" ]; then
  FOUND_DEV=""
  shopt -s nullglob
  for _ in $(seq 1 30); do
    for cand in \
      /dev/serial/by-id/*Pixhawk* \
      /dev/serial/by-id/*ArduPilot* \
      /dev/serial/by-id/*Cube* \
      /dev/serial/by-id/*PX4* \
      /dev/serial/by-id/*fmu* \
      /dev/ttyACM0 /dev/ttyACM1 /dev/ttyUSB0; do
      if [ -e "$cand" ]; then
        real_dev="$(readlink -f "$cand" 2>/dev/null || true)"
        if [ -n "$real_dev" ] && [ -c "$real_dev" ]; then
          FOUND_DEV="$real_dev"
          break
        fi
      fi
    done
    [ -n "$FOUND_DEV" ] && break
    echo "[usv-mavros] 自动探测飞控串口中 (auto:${FCU_BAUD}) ..."
    sleep 1
  done
  shopt -u nullglob

  if [ -z "$FOUND_DEV" ]; then
    echo "[usv-mavros] 未探测到飞控串口 (auto:${FCU_BAUD})，等待 systemd 重试"
    exit 1
  fi
  FCU_DEV="$FOUND_DEV"
  FCU_URL="${FCU_DEV}:${FCU_BAUD}"
  echo "[usv-mavros] 自动识别飞控串口 -> ${FCU_URL}"
else
  for _ in $(seq 1 30); do
    [ -e "$FCU_DEV" ] && break
    echo "[usv-mavros] 等待串口就绪: $FCU_DEV ..."
    sleep 1
  done
  if [ ! -e "$FCU_DEV" ]; then
    echo "[usv-mavros] 未找到飞控串口 $FCU_DEV，等待 systemd 重试"
    exit 1
  fi
fi

# 兼容 robot_bringup 与标准 mavros 两种 apm.launch 启动包
LAUNCH_PKG="mavros"
RB_DIR="$(rospack find robot_bringup 2>/dev/null || true)"
if [ -n "$RB_DIR" ] && [ -f "${RB_DIR}/launch/apm.launch" ]; then
  LAUNCH_PKG="robot_bringup"
fi

TGT_SYSTEM="${TGT_SYSTEM:-1}"
echo "[usv-mavros] 启动 USV-${USV_ID:-?} MAVROS (${LAUNCH_PKG}): fcu_url=$FCU_URL tgt_system=$TGT_SYSTEM ns='${USV_NS:-/}'"
exec roslaunch "$LAUNCH_PKG" apm.launch \
  fcu_url:="$FCU_URL" \
  tgt_system:="$TGT_SYSTEM" \
  gcs_url:="${GCS_URL:-}"
