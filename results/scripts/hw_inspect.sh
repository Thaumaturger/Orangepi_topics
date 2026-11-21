#!/bin/bash
# Read-only inspection of CPU / GPU / NPU / memory / storage settings on one board.
# Usage (from the PC):  ssh node1 'bash -s' < results/scripts/hw_inspect.sh > node1_hw.txt
# Changes nothing; commands that need root just print "(needs root)".
sec() { echo; echo "===== $*"; }
r() { [ -r "$1" ] && cat "$1" 2>/dev/null || echo "(unreadable: $1)"; }

sec host
hostname; uname -a; cat /etc/os-release | head -2; uptime

sec "CPU: cores and clusters"
lscpu
for c in /sys/devices/system/cpu/cpu[0-9]*; do
    n=${c##*cpu}
    printf "cpu%-2s part=%s max=%s min=%s cur=%s\n" "$n" \
        "$(grep -m1 'CPU part' /proc/cpuinfo >/dev/null; awk -v id=$n '/^processor/{p=$3} /CPU part/{if(p==id)print $4}' /proc/cpuinfo)" \
        "$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null)" "$(cat $c/cpufreq/cpuinfo_min_freq 2>/dev/null)" "$(cat $c/cpufreq/scaling_cur_freq 2>/dev/null)"
done

sec "CPU: cpufreq policies"
for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo "$(basename $p): cpus=$(cat $p/related_cpus) gov=$(cat $p/scaling_governor) min=$(cat $p/scaling_min_freq) max=$(cat $p/scaling_max_freq) hw_max=$(cat $p/cpuinfo_max_freq)"
    echo "    available: $(cat $p/scaling_available_frequencies 2>/dev/null)"
done

sec "CPU: caches"
for c in 0 6 2; do for i in /sys/devices/system/cpu/cpu$c/cache/index*; do
    echo "cpu$c $(basename $i): L$(cat $i/level) $(cat $i/type) $(cat $i/size) shared=$(cat $i/shared_cpu_list)"
done; done

sec "CPU: idle states (cpu0)"
for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do
    echo "$(basename $s): $(cat $s/name) latency=$(cat $s/latency)us disable=$(cat $s/disable)"
done 2>/dev/null

sec "Memory: devfreq (memory controller, GPU, NPU clocks)"
for d in /sys/class/devfreq/*; do
    [ -e "$d" ] || { echo "(no devfreq devices)"; break; }
    echo "$(basename $d): gov=$(cat $d/governor 2>/dev/null) cur=$(cat $d/cur_freq 2>/dev/null) min=$(cat $d/min_freq 2>/dev/null) max=$(cat $d/max_freq 2>/dev/null)"
    echo "    available: $(cat $d/available_frequencies 2>/dev/null)"
done

sec "Memory: meminfo"
r /proc/meminfo
sec "Memory: where the ~6.4 GB that no process owns could be (CMA, reserved-memory, driver pools)"
grep -iE 'cma|reserved' /proc/meminfo
echo "-- device tree reserved-memory nodes (name, size):"
for n in /sys/firmware/devicetree/base/reserved-memory/*/; do
    [ -d "$n" ] || continue
    sz=$(od -An -tx1 -v "$n/size" 2>/dev/null | tr -d ' \n')
    echo "  $(basename $n) size=0x$sz"
done
echo "-- memory blocks online: $(cat /sys/devices/system/memory/block_size_bytes 2>/dev/null) bytes/block, $(grep -l online /sys/devices/system/memory/memory*/state 2>/dev/null | wc -l) online"
echo "-- slab top:"; (slabtop -o -s c 2>/dev/null | head -15) || echo "(needs root)"
echo "-- dmesg memory lines:"; (dmesg 2>/dev/null | grep -iE 'reserved|cma|Memory:' | head -20) || echo "(needs root)"
[ -z "$(dmesg 2>/dev/null | head -1)" ] && echo "(dmesg needs root)"

sec "Memory: THP, swap, NUMA"
echo "THP enabled: $(r /sys/kernel/mm/transparent_hugepage/enabled)"
echo "THP defrag:  $(r /sys/kernel/mm/transparent_hugepage/defrag)"
echo "swappiness:  $(r /proc/sys/vm/swappiness)"
swapon --show
numactl -H 2>/dev/null || ls /sys/devices/system/node/

sec "GPU / NPU / VPU drivers"
lsmod | grep -iE 'mali|kbase|panthor|panfrost|npu|aipu|zhouyi|noe|vpu|isp|drm' || echo "(no matching modules, may be built-in)"
ls /dev | grep -iE 'mali|dri|npu|aipu|vpu' | tr '\n' ' '; echo
for f in /sys/class/misc/mali0/device/{gpuinfo,dvfs_period,core_mask,power_policy,mempool/max_size,mempool/size}; do
    [ -e "$f" ] && echo "$f: $(cat $f 2>/dev/null)"
done
ls /sys/class/misc/mali0/device/ 2>/dev/null | tr '\n' ' '; echo
ls /etc/vulkan/icd.d /usr/share/vulkan/icd.d 2>/dev/null
ls /etc/OpenCL/vendors 2>/dev/null

sec "Services that may use CPU or memory in the background"
systemctl list-units --type=service --state=running --no-pager --no-legend | awk '{print $1}' | tr '\n' ' '; echo
echo "default target: $(systemctl get-default)"
ps -eo rss,comm --sort=-rss | head -15

sec "Storage: devices, USB link speed, PCIe slots"
lsblk -d -o NAME,SIZE,TRAN,ROTA,MODEL
lsusb -t 2>/dev/null || echo "(lsusb not installed)"
for d in /sys/bus/usb/devices/*; do
    [ -f "$d/speed" ] && [ -f "$d/product" ] && echo "$(basename $d): $(cat $d/product) speed=$(cat $d/speed)Mb/s"
done
lspci 2>/dev/null || ls /sys/bus/pci/devices/
findmnt -no SOURCE,FSTYPE,OPTIONS /
echo "read-ahead (KB): $(for b in /sys/block/sd*/queue/read_ahead_kb; do echo -n "$b=$(cat $b) "; done)"
echo "scheduler: $(for b in /sys/block/sd*/queue/scheduler; do echo -n "$b=$(cat $b) "; done)"

sec "Temperature"
for z in /sys/class/thermal/thermal_zone*; do echo "$(cat $z/type): $(cat $z/temp)"; done 2>/dev/null
