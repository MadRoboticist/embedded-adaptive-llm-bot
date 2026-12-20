"""Detect hardware capabilities for model scaling."""
import os
import subprocess
import platform

def get_ram_mb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) // 1024
    except:
        return 512
    return 512

def has_cuda():
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=2)
        return result.returncode == 0
    except:
        return False

def get_cpu_cores():
    return os.cpu_count() or 1

def detect_platform():
    machine = platform.machine().lower()
    info = {
        "ram_mb": get_ram_mb(),
        "cores": get_cpu_cores(),
        "has_gpu": has_cuda(),
        "arch": machine,
        "platform": "unknown"
    }
    if "arm" in machine or "aarch64" in machine:
        if os.path.exists("/proc/device-tree/model"):
            with open("/proc/device-tree/model") as f:
                model = f.read().lower()
                if "raspberry" in model:
                    info["platform"] = "raspberry_pi"
                elif "odroid" in model or "xu4" in model:
                    info["platform"] = "odroid"
                elif "beagle" in model:
                    info["platform"] = "beaglebone"
                elif "jetson" in model or "tegra" in model:
                    info["platform"] = "jetson"
    if info["has_gpu"]:
        info["platform"] = "jetson"
    return info

if __name__ == "__main__":
    print(detect_platform())
