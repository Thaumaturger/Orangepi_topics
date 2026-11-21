#!/bin/bash
# The vendor boot script /usr/bin/load-gpu-modules.sh (package cix-gpu-umd) loads the NPU driver with a plain
# `insmod .../aipu.ko`, which ignores the modprobe blacklist. The driver holds ~6 GiB as soon as it loads.
# This adds a boot service that unloads it right after that script, without editing the package's file.
# Run on the board:  sudo bash ~/install_unload_npu.sh
# Undo:              sudo systemctl disable --now unload-npu.service; sudo rm /etc/systemd/system/unload-npu.service; sudo modprobe aipu
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
cat > /etc/systemd/system/unload-npu.service <<'EOF'
[Unit]
Description=Unload the NPU driver (aipu holds ~6 GiB; not used by llama.cpp)
After=load-gpu-modules.service
Wants=load-gpu-modules.service

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'if grep -q "^aipu " /proc/modules; then /sbin/rmmod aipu; fi'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable unload-npu.service
free_mb() { awk '/^MemAvailable/{printf "%.0f", $2/1024}' /proc/meminfo; }
echo "before: MemAvailable $(free_mb) MiB"
systemctl start unload-npu.service
sleep 2
echo "after:  MemAvailable $(free_mb) MiB"
grep -q "^aipu " /proc/modules && echo "WARNING: aipu still loaded" || echo "aipu not loaded"
echo "unload-npu.service: $(systemctl is-enabled unload-npu.service) / $(systemctl is-active unload-npu.service)"
