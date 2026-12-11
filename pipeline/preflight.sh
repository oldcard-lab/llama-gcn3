#!/usr/bin/env bash
# Report the Vulkan device, power state and VRAM. Does not change any setting.
# Usage: preflight.sh [--device-only] [--allow-aspm-powersave] [--allow-battery]
#   --device-only           print the RADV Vulkan device index and nothing else
#   --allow-aspm-powersave  do not fail when PCIe ASPM is powersave/powersupersave
#   --allow-battery         do not fail when the power source cannot be determined
#
# Exit: 0 = usable for measurement, 1 = cannot inspect the device, 2 = a gate
# condition failed (PCIe ASPM at powersave, or an unknown power source).
set -euo pipefail

DEVICE_ONLY=0
ALLOW_ASPM=0
ALLOW_BATTERY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --device-only) DEVICE_ONLY=1 ;;
    --allow-aspm-powersave) ALLOW_ASPM=1 ;;
    --allow-battery) ALLOW_BATTERY=1 ;;
    -h|--help) echo "usage: $0 [--device-only] [--allow-aspm-powersave] [--allow-battery]"; exit 0 ;;
    *) echo "usage: $0 [--device-only] [--allow-aspm-powersave] [--allow-battery]" >&2; exit 2 ;;
  esac
  shift
done

die() { echo "error: $*" >&2; exit 1; }

command -v vulkaninfo >/dev/null 2>&1 || die "vulkaninfo not found (install vulkan-tools)"
VKINFO=$(vulkaninfo --summary 2>/dev/null || true)
[ -n "$VKINFO" ] || die "vulkaninfo --summary returned nothing"

# Vulkan GPU blocks are "GPU0:", "GPU1:", ...; take the first one whose driver
# is RADV (driverName radv, or RADV in the device name).
IDX=$(printf '%s\n' "$VKINFO" | awk '
  /^GPU[0-9]+:/ {
    line = $0
    sub(/^GPU/, "", line); sub(/:.*/, "", line); idx = line
  }
  /(driverName|deviceName)[[:space:]]*=/ {
    if (tolower($0) ~ /radv/) { print idx; exit }
  }')
[ -n "$IDX" ] || die "no RADV Vulkan device found; is the amdgpu driver loaded?"
if [ "$DEVICE_ONLY" = 1 ]; then
  printf '%s\n' "$IDX"
  exit 0
fi

# Read a sysfs file, printing NA when it is absent.
rd() { if [ -r "$1" ]; then cat "$1"; else echo NA; fi; }

hwmon_by_name() {
  local h
  for h in /sys/class/hwmon/hwmon*; do
    [ -r "$h/name" ] || continue
    if [ "$(cat "$h/name" 2>/dev/null)" = "$1" ]; then printf '%s\n' "$h"; return 0; fi
  done
  return 1
}

# --- device -----------------------------------------------------------------
NAME_DRIVER=$(printf '%s\n' "$VKINFO" | awk -v want="$IDX" '
  /^GPU[0-9]+:/ {
    line = $0; sub(/^GPU/, "", line); sub(/:.*/, "", line); idx = line
  }
  idx == want && /deviceName[[:space:]]*=/ {
    sub(/^[^=]*=[[:space:]]*/, ""); name = $0
  }
  idx == want && /driverName[[:space:]]*=/ {
    sub(/^[^=]*=[[:space:]]*/, ""); driver = $0
  }
  END { print name "\t" driver }')
DEV_NAME=${NAME_DRIVER%%$'\t'*}
DEV_DRIVER=${NAME_DRIVER#*$'\t'}

echo "== device"
echo "RADV Vulkan device index: $IDX"
echo "  device: $DEV_NAME"
echo "  driver: $DEV_DRIVER"

# --- power ------------------------------------------------------------------
echo "== power"
# Mains is identified by its type file, not by a name glob: a supply is AC only
# when a Mains supply exists and reports online == 1.
AC_STATE=unknown
for ps in /sys/class/power_supply/*; do
  [ -r "$ps/type" ] || continue
  [ "$(cat "$ps/type" 2>/dev/null)" = Mains ] || continue
  [ -r "$ps/online" ] || continue
  if [ "$(cat "$ps/online")" = 1 ]; then AC_STATE=AC; break; fi
  AC_STATE=battery
done
BAT_STATE=NA
for bat in /sys/class/power_supply/*; do
  [ "$(rd "$bat/type")" = Battery ] || continue
  if [ -r "$bat/status" ]; then BAT_STATE=$(cat "$bat/status"); fi
done
GOV=$(rd /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
ASPM_RAW=$(rd /sys/module/pcie_aspm/parameters/policy)
# The policy file is "default performance [powersave] powersupersave": the
# active policy is the bracketed token, not the whole line.
ASPM=$(printf '%s\n' "$ASPM_RAW" | sed -n 's/.*\[\([^]]*\)\].*/\1/p')
[ -n "$ASPM" ] || ASPM=$ASPM_RAW
echo "  power: $AC_STATE (battery: $BAT_STATE)"
echo "  CPU governor: $GOV"
echo "  PCIe ASPM policy: $ASPM"
[ "$ASPM_RAW" = "$ASPM" ] || echo "  PCIe ASPM policy raw: $ASPM_RAW"

# GPU PCIe link and VRAM from the amdgpu PCI device.
echo "== graphics"
PCIE_WARN=0
PCIE_TEXT="  GPU PCIe link: NA"
for dev in /sys/bus/pci/devices/*; do
  [ -r "$dev/vendor" ] || continue
  [ "$(cat "$dev/vendor")" = "0x1002" ] || continue
  case "$(rd "$dev/class")" in 0x03*) ;; *) continue ;; esac
  CUR_SPD=$(rd "$dev/current_link_speed")
  MAX_SPD=$(rd "$dev/max_link_speed")
  CUR_WID=$(rd "$dev/current_link_width")
  MAX_WID=$(rd "$dev/max_link_width")
  PCIE_TEXT="  GPU PCIe link: $CUR_SPD x$CUR_WID (max $MAX_SPD x$MAX_WID)"
  if [ "$CUR_SPD" != "$MAX_SPD" ] || [ "$CUR_WID" != "$MAX_WID" ]; then PCIE_WARN=1; fi
  break
done
echo "$PCIE_TEXT"

VRAM="NA"
# The VRAM total must come from the DRM card of the selected RADV device: match
# the Vulkan summary's vendorID:deviceID to the card's PCI id in uevent, not
# whichever card enumerates first (a laptop has an iGPU too).
VK_PCI=$(printf '%s\n' "$VKINFO" | awk -v want="$IDX" '
  /^GPU[0-9]+:/ { line = $0; sub(/^GPU/, "", line); sub(/:.*/, "", line); cur = line }
  cur == want && /vendorID[[:space:]]*=/ { v = $NF }
  cur == want && /deviceID[[:space:]]*=/ { d = $NF }
  END { if (v != "" && d != "") print v ":" d }
' | tr 'A-Z' 'a-z' | sed 's/0x//g')
if [ -n "$VK_PCI" ]; then
  for u in /sys/class/drm/card*/device/uevent; do
    [ -r "$u" ] || continue
    [ "$(sed -n 's/^PCI_ID=//p' "$u" | tr 'A-Z' 'a-z')" = "$VK_PCI" ] || continue
    f=$(dirname "$u")/mem_info_vram_total
    if [ -r "$f" ]; then VRAM=$(( $(cat "$f") / 1024 / 1024 )); fi
    break
  done
fi
echo "  VRAM: $VRAM MiB"

CPU_HW=$(hwmon_by_name coretemp || true)
GPU_HW=$(hwmon_by_name amdgpu || true)
CPU_TEMP=NA
GPU_TEMP=NA
if [ -n "$CPU_HW" ] && [ -r "$CPU_HW/temp1_input" ]; then
  CPU_TEMP=$(( $(cat "$CPU_HW/temp1_input") / 1000 ))
fi
if [ -n "$GPU_HW" ] && [ -r "$GPU_HW/temp1_input" ]; then
  GPU_TEMP=$(( $(cat "$GPU_HW/temp1_input") / 1000 ))
fi
echo "  CPU temperature: $CPU_TEMP C"
echo "  GPU temperature: $GPU_TEMP C"

# --- warnings and gate verdicts --------------------------------------------
echo "== warnings"
WARN=()
if [ "$AC_STATE" = battery ]; then WARN+=("running on battery; plug in for stable clocks"); fi
if [ "$AC_STATE" = unknown ]; then WARN+=("power source unknown (no Mains supply reported an online state)"); fi
if [ "$GOV" = powersave ]; then WARN+=("CPU governor is powersave; performance helps decode a few percent"); fi
if [ "$ASPM" = powersave ] || [ "$ASPM" = powersupersave ]; then
  WARN+=("PCIe ASPM is $ASPM; it can cost decode speed")
fi
if [ "$PCIE_WARN" = 1 ]; then WARN+=("GPU PCIe link is below its maximum speed or width"); fi
if [ "${#WARN[@]}" -eq 0 ]; then
  echo "  none"
else
  printf '  - %s\n' "${WARN[@]}"
fi

# A powersave ASPM policy and an unknown power source are gate failures, not
# advice: both invalidate a benchmark. Each has an explicit override.
if [ "$ASPM" = powersave ] || [ "$ASPM" = powersupersave ]; then
  if [ "$ALLOW_ASPM" = 1 ]; then
    echo "  - PCIe ASPM $ASPM allowed by --allow-aspm-powersave" >&2
  else
    echo "error: PCIe ASPM policy is $ASPM; set it to performance or pass --allow-aspm-powersave" >&2
    exit 2
  fi
fi
if [ "$AC_STATE" = unknown ]; then
  if [ "$ALLOW_BATTERY" = 1 ]; then
    echo "  - unknown power source allowed by --allow-battery" >&2
  else
    echo "error: cannot tell AC from battery; pass --allow-battery to measure anyway" >&2
    exit 2
  fi
fi
