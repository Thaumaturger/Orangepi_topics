#!/bin/bash
# Finds which driver holds the ~6.4 GB of memory that no process owns (see results/6.19_hw_inspect.md).
# Run on the board as root:  sudo bash ~/mem_probe.sh
# Steps: stop the camera ISP service, unload the ISP, NPU and VPU drivers one at a time, printing MemFree after each;
# then load everything back and restart the service, so the board ends as it started (a reboot also restores it).
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
LOG=/home/orangepi/llama.cpp/results/mem_probe_$(date +%m%d_%H%M).log
exec > >(tee "$LOG") 2>&1
free_mb() { awk '/^MemFree/{printf "%.0f", $2/1024}' /proc/meminfo; }
prev=$(free_mb)
echo "# node: $(hostname)  kernel: $(uname -r)  start: $(date -Is)"
echo "start                         MemFree ${prev} MiB"
step() {  # step "<label>" <command...>
    local label=$1; shift
    "$@"; local rc=$?
    sleep 5; sync; echo 1 > /proc/sys/vm/drop_caches
    local now=$(free_mb)
    printf "%-30s MemFree %6s MiB  (%+d MiB, exit %d)\n" "$label" "$now" $((now - prev)) $rc
    prev=$now
}
step "stop isp-daemon"              systemctl stop isp-daemon
step "unload armcb_isp_v4l2"        modprobe -r armcb_isp_v4l2
step "unload csi_mipi_csi2/dphy"    modprobe -r csi_mipi_csi2 csi_mipi_dphy_rx
step "unload aipu (NPU)"            modprobe -r aipu
step "unload amvx (VPU)"            modprobe -r amvx
echo "--- loaded modules now:"; lsmod | grep -iE 'isp|csi|aipu|amvx' || echo "(none of them)"
echo "--- restoring"
modprobe amvx; modprobe aipu; modprobe csi_mipi_dphy_rx; modprobe csi_mipi_csi2; modprobe armcb_isp_v4l2
systemctl start isp-daemon
sleep 5
echo "after restore                 MemFree $(free_mb) MiB"
lsmod | grep -iE 'isp|csi|aipu|amvx'
systemctl is-active isp-daemon
echo "# end: $(date -Is)  log: $LOG"
