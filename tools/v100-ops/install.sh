#!/usr/bin/env bash
# Install Honeycomb V100 hardware tuning, warm-VRAM idle governor, and 2-tier
# ECC-off health canary + multi-day VRAM scrub systemd units.
#
# Usage:
#   sudo ./install.sh                 # install binaries, scripts, units & enable timers
#   sudo ./install.sh --no-enable     # install files only without enabling systemd units
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENABLE=1
for arg in "$@"; do
  case "$arg" in
    --no-enable) ENABLE=0 ;;
    -h|--help)
      echo "Usage: sudo $0 [--no-enable]"
      exit 0
      ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [[ $EUID -ne 0 ]]; then
  echo "Run as root (sudo $0 $*)." >&2
  exit 1
fi

echo "== Installing helper scripts to /usr/local/sbin =="
install -o root -g root -m 0755 "$SCRIPT_DIR/v100_power_balance.py" /usr/local/sbin/v100_power_balance.py
install -o root -g root -m 0755 "$SCRIPT_DIR/v100_mem_scrub.py" /usr/local/sbin/v100_mem_scrub.py
install -o root -g root -m 0755 "$SCRIPT_DIR/v100_health_guard.py" /usr/local/sbin/v100_health_guard.py

echo "== Building & installing v100-idle-governor =="
mkdir -p /usr/local/src
install -o root -g root -m 0644 "$SCRIPT_DIR/v100-idle-governor.c" /usr/local/src/v100-idle-governor.c
gcc -O2 -Wall -Wextra -pthread /usr/local/src/v100-idle-governor.c -ldl -o /usr/local/sbin/v100-idle-governor
chmod 0755 /usr/local/sbin/v100-idle-governor

echo "== Installing configuration (/etc/default/v100-health) =="
if [[ ! -f /etc/default/v100-health ]]; then
  install -o root -g root -m 0644 "$SCRIPT_DIR/systemd/v100-health.env" /etc/default/v100-health
  echo "  Installed default /etc/default/v100-health"
else
  echo "  Keeping existing /etc/default/v100-health (template at $SCRIPT_DIR/systemd/v100-health.env)"
fi

echo "== Installing systemd units & timers =="
for unit in \
  v100-idle-governor.service \
  v100-health-canary.service \
  v100-health-canary.timer \
  v100-mem-scrub.service \
  v100-mem-scrub.timer; do
  install -o root -g root -m 0644 "$SCRIPT_DIR/systemd/$unit" "/etc/systemd/system/$unit"
done

if [[ ! -f /etc/systemd/system/v100-unlock.service && -x /usr/local/sbin/v100-startup-tune.sh ]]; then
  install -o root -g root -m 0644 "$SCRIPT_DIR/systemd/v100-unlock.service" /etc/systemd/system/v100-unlock.service
fi

mkdir -p /var/lib/v100-health /var/log/v100-smi
systemctl daemon-reload

if [[ $ENABLE -eq 1 ]]; then
  echo "== Enabling services & timers =="
  systemctl enable --now v100-idle-governor.service
  systemctl enable --now v100-health-canary.timer
  systemctl enable --now v100-mem-scrub.timer
  if [[ -f /etc/systemd/system/v100-unlock.service ]]; then
    systemctl enable v100-unlock.service
  fi
fi

echo "Done. Review /etc/default/v100-health and check: systemctl list-timers 'v100-*'"
