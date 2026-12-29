#!/usr/bin/env bash
# ==============================================================================
# 无人船 Wi-Fi 守护脚本（5G 目标热点优先、仅针对目标网卡禁节能/USB挂起、有界退避重连）
# 由 usv-wifi.service (systemd) 开机自启，安装路径: /usr/local/bin/usv_wifi_guard.sh
# 可选覆盖配置: /etc/usv_wifi.conf
# ==============================================================================
set -u
export LC_ALL=C

if [ -f /etc/usv_wifi.conf ]; then
  # shellcheck source=/dev/null
  source /etc/usv_wifi.conf
fi

PRIMARY_SSID="${PRIMARY_SSID:-hddjp_EXT2.4G}"
SECONDARY_SSID="${SECONDARY_SSID:-hddjp_EXT5G}"
TERTIARY_SSID="${TERTIARY_SSID:-hddjp}"
FALLBACK_SSIDS="${FALLBACK_SSIDS:-豪大大鸡排_EXT2.4G|豪大大鸡排_EXT5G|豪大大鸡排}"
CHECK_INTERVAL="${CHECK_INTERVAL:-12}"
MAX_BACKOFF="${MAX_BACKOFF:-60}"

detect_wifi_iface() {
  if [ -n "${WIFI_IFACE:-}" ]; then
    printf '%s\n' "$WIFI_IFACE"
    return 0
  fi
  if [ -d /sys/class/net/wlan0/wireless ]; then
    printf '%s\n' "wlan0"
    return 0
  fi
  local p
  for p in /sys/class/net/*/wireless; do
    if [ -d "$p" ]; then
      basename "$(dirname "$p")"
      return 0
    fi
  done
  printf '%s\n' "wlan0"
}

IFACE="$(detect_wifi_iface)"

# 连接节能和优先级仅在目标连接上配置，避免更改全局网络策略。
# 2. 仅禁用目标无线网卡自身对应的 USB 设备自动挂起（绝不触碰 U 盘系统盘/飞控等其他 USB 设备）
disable_iface_usb_suspend() {
  local dev_path dir
  [ -e "/sys/class/net/$IFACE/device" ] || return 0
  dev_path="$(readlink -f "/sys/class/net/$IFACE/device" 2>/dev/null || true)"
  [ -n "$dev_path" ] || return 0
  dir="$dev_path"
  while [ "$dir" != "/" ] && [ "$dir" != "/sys" ] && [ "$dir" != "/sys/devices" ]; do
    if [ -f "$dir/idVendor" ] && [ -f "$dir/idProduct" ] && [ -w "$dir/power/control" ]; then
      echo on > "$dir/power/control" 2>/dev/null || true
      return 0
    fi
    dir="$(dirname "$dir")"
  done
}

# 3. 仅为目标热点配置自动连接与优先级（5G > 2.4G > 备用），不改动无关连接
configure_profile() {
  local ssid="$1"
  local prio="$2"
  command -v nmcli >/dev/null 2>&1 || return 0
  if nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "$ssid"; then
    nmcli connection modify "$ssid" \
      connection.autoconnect yes \
      connection.autoconnect-retries 0 \
      connection.autoconnect-priority "$prio" \
      802-11-wireless.powersave 2 2>/dev/null || true
  fi
}

has_global_ipv4() {
  ip -4 -o addr show dev "$IFACE" scope global 2>/dev/null | grep -q 'inet '
}

iface_carrier_up() {
  [ -r "/sys/class/net/$IFACE/carrier" ] && [ "$(cat "/sys/class/net/$IFACE/carrier" 2>/dev/null || echo 0)" = "1" ]
}

# 4. 仅针对目标网卡执行温和重连（严禁全局关闭无线电或重置全部 USB）
recover_target_iface() {
  echo "[usv-wifi] Reconnecting target interface $IFACE (primary=$PRIMARY_SSID)..."
  disable_iface_usb_suspend
  nmcli device set "$IFACE" managed yes 2>/dev/null || true
  nmcli device wifi rescan ifname "$IFACE" 2>/dev/null || true
  sleep 1

  local ssid
  local IFS='|'
  local extra_ssids
  read -r -a extra_ssids <<< "$FALLBACK_SSIDS"
  unset IFS
  for ssid in "$PRIMARY_SSID" "$SECONDARY_SSID" "$TERTIARY_SSID" "${extra_ssids[@]}"; do
    [ -n "$ssid" ] || continue
    if nmcli -t -f NAME con show 2>/dev/null | grep -Fxq "$ssid"; then
      if nmcli --wait 12 connection up "$ssid" ifname "$IFACE" >/dev/null 2>&1; then
        iw dev "$IFACE" set power_save off 2>/dev/null || true
        echo "[usv-wifi] Connected $IFACE -> $ssid"
        return 0
      fi
    fi
  done
  return 1
}

disable_iface_usb_suspend
configure_profile "$PRIMARY_SSID" 50
configure_profile "$SECONDARY_SSID" 40
configure_profile "$TERTIARY_SSID" 30
configure_profile "豪大大鸡排_EXT2.4G" 20
configure_profile "豪大大鸡排_EXT5G" 15
configure_profile "豪大大鸡排" 5

CONNECTING_STREAK=0
NOIP_STREAK=0
RECOVERY_STREAK=0

while true; do
  # 若预设网卡名尚未就绪，温和重检（适配 USB 网卡开机晚枚举）
  if [ ! -d "/sys/class/net/$IFACE/wireless" ]; then
    IFACE="$(detect_wifi_iface)"
  fi

  SLEEP_S="$CHECK_INTERVAL"

  if [ -d "/sys/class/net/$IFACE/wireless" ]; then
    disable_iface_usb_suspend
    iw dev "$IFACE" set power_save off 2>/dev/null || true

    if command -v nmcli >/dev/null 2>&1; then
      STATE="$(nmcli -t -f DEVICE,STATE dev status 2>/dev/null | awk -F: -v dev="$IFACE" '$1==dev {print $2; exit}')"

      case "$STATE" in
        connected)
          CONNECTING_STREAK=0
          if has_global_ipv4 && iface_carrier_up; then
            NOIP_STREAK=0
            RECOVERY_STREAK=0
          else
            NOIP_STREAK=$((NOIP_STREAK + 1))
            if [ "$NOIP_STREAK" -ge 3 ]; then
              echo "[usv-wifi] $IFACE connected but missing IPv4/carrier x${NOIP_STREAK}, recovering..."
              NOIP_STREAK=0
              RECOVERY_STREAK=$((RECOVERY_STREAK + 1))
              recover_target_iface || true
            fi
          fi
          ;;
        connecting*)
          NOIP_STREAK=0
          CONNECTING_STREAK=$((CONNECTING_STREAK + 1))
          if [ "$CONNECTING_STREAK" -ge 4 ]; then
            echo "[usv-wifi] $IFACE stuck in '$STATE' x${CONNECTING_STREAK}, retrying target SSID..."
            CONNECTING_STREAK=0
            RECOVERY_STREAK=$((RECOVERY_STREAK + 1))
            recover_target_iface || true
          fi
          ;;
        disconnected|unavailable|"")
          NOIP_STREAK=0
          CONNECTING_STREAK=0
          RECOVERY_STREAK=$((RECOVERY_STREAK + 1))
          if recover_target_iface; then
            RECOVERY_STREAK=0
          fi
          ;;
        *)
          # 其他过渡态（如 disconnecting/unmanaged 等）不强行打断
          ;;
      esac
    fi
  else
    RECOVERY_STREAK=$((RECOVERY_STREAK + 1))
  fi

  # 有界退避: 12s -> 20s -> 30s -> 45s -> 60s（避免断链时高频刷盘/风暴重试）
  if [ "$RECOVERY_STREAK" -ge 1 ]; then
    case "$RECOVERY_STREAK" in
      1) SLEEP_S=12 ;;
      2) SLEEP_S=20 ;;
      3) SLEEP_S=30 ;;
      4) SLEEP_S=45 ;;
      *) SLEEP_S="$MAX_BACKOFF" ;;
    esac
  fi

  sleep "$SLEEP_S"
done
