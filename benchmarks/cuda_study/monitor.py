import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def samples():
    if os.uname().machine == "aarch64":
        proc = subprocess.Popen(
            ["stdbuf", "-oL", "tegrastats", "--interval", "100"],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            for line in proc.stdout:
                match = re.search(r"VDD_IN (\d+)mW", line)
                if not match:
                    continue

                def value(pattern):
                    item = re.search(pattern, line)
                    return float(item[1]) if item else None

                yield dict(
                    watts=int(match[1]) / 1000,
                    temp=value(r"gpu@([.\d]+)C"),
                    gpu=value(r"GR3D_FREQ (\d+)%"),
                    raw=line.strip(),
                )
        finally:
            proc.terminate()
            proc.wait()
    else:
        try:
            import pynvml as nv
        except ImportError:
            # The optional PyTorch environment lacks the workstation NVML binding.
            site = Path(".cache/codex-road-standard-env/lib/python3.10/site-packages")
            sys.path.append(str(site.resolve()))
            import pynvml as nv
        nv.nvmlInit()
        dev = nv.nvmlDeviceGetHandleByIndex(0)
        while True:
            yield dict(
                watts=nv.nvmlDeviceGetPowerUsage(dev) / 1000,
                temp=nv.nvmlDeviceGetTemperature(dev, 0),
                gpu=nv.nvmlDeviceGetUtilizationRates(dev).gpu,
                gpu_mhz=nv.nvmlDeviceGetClockInfo(dev, 0),
                gpu_mem=nv.nvmlDeviceGetMemoryInfo(dev).used,
                throttle=nv.nvmlDeviceGetCurrentClocksThrottleReasons(dev),
                process_gpu_bytes={
                    p.pid: p.usedGpuMemory
                    for p in nv.nvmlDeviceGetComputeRunningProcesses(dev)
                },
                power_limit=nv.nvmlDeviceGetPowerManagementLimit(dev),
                compute_pids=[
                    p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(dev)
                ],
            )
            time.sleep(0.1)


if __name__ == "__main__":
    import signal

    def stop(*args):
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)
    with open(sys.argv[1], "w", buffering=1) as f:
        for record in samples():
            record.update(
                t=time.perf_counter_ns(),
                proc_ticks=read("/proc/%s/stat" % os.getppid()).split()[13:15],
                tick_hz=os.sysconf("SC_CLK_TCK"),
                jet_gpu_hz=read(
                    "/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq"
                ),
                total_kib=int(read("/proc/meminfo").split("MemTotal:")[1].split()[0]),
                load=os.getloadavg()[0],
                cpu_khz=read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
                available_kib=int(
                    read("/proc/meminfo").split("MemAvailable:")[1].split()[0]
                ),
                cpu=read("/proc/stat").splitlines()[0],
                pressure=read("/proc/pressure/memory").splitlines()[:1],
            )
            f.write(json.dumps(record) + "\n")
