#!/usr/bin/env bash
# ==============================================================================
# 无人船 Wi-Fi 守护 + MAVROS 开机自启安装/升级脚本（保护已有船只个性配置）
# 用法（在目标船端以 root 或 sudo 运行）:
#   1) 已有配置升级（保护 /etc/usv_mavros.conf 不被覆盖）:
#        sudo bash setup_boat.sh
#   2) 首次安装（或传入 --force-config 显式覆写配置）:
#        sudo bash setup_boat.sh [--force-config] <USV_ID> <USV_USER> <ROS_WS> <FCU_URL> <TGT_SYSTEM> [USV_NS] [GCS_URL]
# ==============================================================================
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "[setup_boat] 请使用 sudo 或 root 权限运行" >&2
  exit 1
fi

FORCE_CONFIG=0
if [ "${1:-}" = "--force-config" ]; then
  FORCE_CONFIG=1
  shift
fi

CONF="/etc/usv_mavros.conf"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

ARG_USV_ID="${1:-}"
ARG_USV_USER="${2:-}"
ARG_ROS_WS="${3:-}"
ARG_FCU_URL="${4:-}"
ARG_TGT_SYSTEM="${5:-}"
ARG_USV_NS="${6:-}"
ARG_GCS_URL="${7:-}"

bash -n "$SCRIPT_DIR/usv_wifi_guard.sh"
bash -n "$SCRIPT_DIR/usv_start_mavros.sh"

# 2. 保护已有 /etc/usv_mavros.conf（默认绝不覆盖各船串口/工作空间/GCS_URL等个性配置）
if [ -f "$CONF" ] && [ "$FORCE_CONFIG" -ne 1 ]; then
  echo "[setup_boat] 检测到已有配置 $CONF，已完整保留船只个性配置（如需覆写请加 --force-config）"
else
  if [ -z "$ARG_USV_ID" ] || [ -z "$ARG_USV_USER" ] || [ -z "$ARG_ROS_WS" ] || [ -z "$ARG_FCU_URL" ] || [ -z "$ARG_TGT_SYSTEM" ]; then
    echo "用法: sudo bash setup_boat.sh [--force-config] <USV_ID> <USV_USER> <ROS_WS> <FCU_URL> <TGT_SYSTEM> [USV_NS] [GCS_URL]" >&2
    exit 1
  fi

  # 若 --force-config 且未传第 7 参数 GCS_URL，则尽量继承原有 GCS_URL
  KEEP_GCS_URL="$ARG_GCS_URL"
  if [ -f "$CONF" ]; then
    if [ -z "$KEEP_GCS_URL" ]; then
      KEEP_GCS_URL="$( ( set +u; source "$CONF" 2>/dev/null || true; printf '%s' "${GCS_URL:-}" ) )"
    fi
    cp -a "$CONF" "${CONF}.bak.$(date +%Y%m%d_%H%M%S)"
  fi

  temp_conf="$(mktemp "$CONF.XXXXXX")"
  trap 'rm -f "$temp_conf"' EXIT
  {
    printf 'USV_ID=%q\n' "$ARG_USV_ID"
    printf 'USV_USER=%q\n' "$ARG_USV_USER"
    printf 'ROS_WS=%q\n' "$ARG_ROS_WS"
    printf 'FCU_URL=%q\n' "$ARG_FCU_URL"
    printf 'TGT_SYSTEM=%q\n' "$ARG_TGT_SYSTEM"
    printf 'USV_NS=%q\n' "$ARG_USV_NS"
    printf 'GCS_URL=%q\n' "$KEEP_GCS_URL"
  } > "$temp_conf"
  chmod 0644 "$temp_conf"
  mv -f "$temp_conf" "$CONF"
  echo "[setup_boat] 已写入配置 $CONF"
fi

# 3. 从最终生效的 /etc/usv_mavros.conf 读取参数，兼容未显式写 USV_USER 的已有船只配置
USV_ID=""
USV_USER=""
ROS_WS=""
# shellcheck source=/dev/null
source "$CONF"

if [ -z "$USV_USER" ]; then
  if [ -n "$ARG_USV_USER" ]; then
    USV_USER="$ARG_USV_USER"
  elif [ -f /etc/systemd/system/usv-mavros.service ]; then
    USV_USER="$(awk -F= '/^User=/{print $2; exit}' /etc/systemd/system/usv-mavros.service 2>/dev/null || true)"
  fi
fi
if [ -z "$USV_USER" ] && [ -n "$ROS_WS" ] && [ -e "$ROS_WS" ]; then
  USV_USER="$(stat -c '%U' "$ROS_WS" 2>/dev/null || true)"
fi
if [ -z "$USV_USER" ]; then
  echo "[setup_boat] 无法确定运行用户 USV_USER，请在 $CONF 中补充 USV_USER 或作为第 2 参数传入" >&2
  exit 1
fi
USV_ID="${USV_ID:-0}"

id "$USV_USER" >/dev/null
# 安装/更新可执行守护与启动脚本
install -m 0755 "$SCRIPT_DIR/usv_wifi_guard.sh" /usr/local/bin/usv_wifi_guard.sh
install -m 0755 "$SCRIPT_DIR/usv_start_mavros.sh" /usr/local/bin/usv_start_mavros.sh

# 4. 写入 systemd 服务单元（保持原有服务名与路径兼容）
cat <<'EOF' > /etc/systemd/system/usv-wifi.service
[Unit]
Description=USV Wi-Fi 5G Priority & PowerSave-Off Guard
After=NetworkManager.service
Wants=NetworkManager.service

[Service]
Type=simple
ExecStart=/usr/local/bin/usv_wifi_guard.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

cat <<EOF > /etc/systemd/system/usv-mavros.service
[Unit]
Description=USV-${USV_ID} MAVROS AutoStart (ArduRover)
After=network-online.target usv-wifi.service
Wants=network-online.target

[Service]
Type=simple
User=${USV_USER}
ExecStart=/usr/local/bin/usv_start_mavros.sh
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

# 5. 配置 journald 容量上限（若尚未配置则写入，保护小容量系统盘）
mkdir -p /etc/systemd/journald.conf.d
if [ ! -f /etc/systemd/journald.conf.d/99-usv-limit.conf ]; then
  cat <<'JEOF' > /etc/systemd/journald.conf.d/99-usv-limit.conf
[Journal]
SystemMaxUse=80M
RuntimeMaxUse=40M
MaxRetentionSec=3day
JEOF
  systemctl restart systemd-journald || true
fi

# 6. 重载并重启服务（如本机已有 usv-formation-agent.service 则顺带衔接重启）
systemctl daemon-reload
systemctl enable usv-wifi.service usv-mavros.service
systemctl restart usv-wifi.service usv-mavros.service
if systemctl is-active --quiet usv-formation-agent.service 2>/dev/null; then
  sleep 2
  systemctl restart usv-formation-agent.service
fi

echo "=== USV-${USV_ID} (user=${USV_USER}) installed & started ==="
