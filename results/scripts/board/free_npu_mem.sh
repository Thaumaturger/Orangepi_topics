#!/bin/bash
# Frees about 6.3 GB per board: stops the NPU driver (aipu, holds ~6.0 GiB at load) and the camera ISP service
# (~0.3 GB) from loading at boot. Neither is used by llama.cpp. See results/6.19_hw_inspect.md.
# Run on the board:  sudo bash ~/free_npu_mem.sh
# Undo:              sudo rm /etc/modprobe.d/blacklist-npu-aipu.conf; sudo systemctl enable --now isp-daemon; sudo modprobe aipu
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
free_mb() { awk '/^MemFree/{printf "%.0f", $2/1024}' /proc/meminfo; }
echo "before: MemFree $(free_mb) MiB"
cat > /etc/modprobe.d/blacklist-npu-aipu.conf <<'EOF'
# NPU driver reserves ~6 GiB at load; not used by llama.cpp (results/6.19_hw_inspect.md)
blacklist aipu
install aipu /bin/false
EOF
systemctl disable --now isp-daemon
modprobe -r armcb_isp_v4l2 2>/dev/null
modprobe -r aipu
sleep 3
echo "after:  MemFree $(free_mb) MiB"
lsmod | grep -E '^(aipu|armcb_isp_v4l2)' && echo "WARNING: still loaded" || echo "aipu and armcb_isp_v4l2 not loaded"
echo "isp-daemon: $(systemctl is-enabled isp-daemon) / $(systemctl is-active isp-daemon)"
