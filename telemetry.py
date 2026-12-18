"""Read-only NVML data keyed to the CUDA device's PCI address."""

import ctypes as C
import csv
from statistics import linear_regression
import threading
import time


class Telemetry:
    def __init__(self, pci_bus):
        self.lib = C.CDLL("libnvidia-ml.so.1")
        self.stop = threading.Event()
        self.call("nvmlInit_v2")
        self.device = C.c_void_p()
        self.call("nvmlDeviceGetHandleByPciBusId_v2", pci_bus, C.byref(self.device))
        self.fields = {
            "power_w": ("nvmlDeviceGetPowerUsage", (), C.c_uint, 1000),
            "energy_j": ("nvmlDeviceGetTotalEnergyConsumption", (), C.c_ulonglong, 1000),
            "sm_mhz": ("nvmlDeviceGetClockInfo", (1,), C.c_uint, 1),
            "memory_mhz": ("nvmlDeviceGetClockInfo", (2,), C.c_uint, 1),
            "gpu_c": ("nvmlDeviceGetTemperature", (0,), C.c_uint, 1),
            "cap_w": ("nvmlDeviceGetEnforcedPowerLimit", (), C.c_uint, 1000),
            "clock_event_mask": ("nvmlDeviceGetCurrentClocksEventReasons", (), C.c_ulonglong, 1),
        }

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned NVML status {status}")

    def read(self):
        sample = {"host_ns": time.monotonic_ns()}
        for key, (name, args, value_type, divisor) in self.fields.items():
            value = value_type()
            try:
                self.call(name, self.device, *args, C.byref(value))
                sample[key] = value.value if divisor == 1 else value.value / divisor
            except (AttributeError, RuntimeError):
                sample[key] = None
        return sample

    def poll(self, path, interval=0.05):
        deadline = time.monotonic()
        with path.open("w") as file:
            writer = csv.DictWriter(file, ["host_ns", *self.fields], lineterminator="\n")
            writer.writeheader()
            while not self.stop.is_set():
                writer.writerow(self.read())
                deadline = max(time.monotonic(), deadline + interval)
                self.stop.wait(max(0, deadline - time.monotonic()))

    def start(self, path):
        self.thread = threading.Thread(target=self.poll, args=(path,), daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()
        self.call("nvmlShutdown")


def energy_slope(samples):
    usable = [row for row in samples if row["energy_j"] is not None]
    if len(usable) < 8:
        raise RuntimeError("Fewer than eight NVML cumulative energy samples in the measurement window")
    epoch, offset = usable[0]["host_ns"], usable[0]["energy_j"]
    return linear_regression(
        [(row["host_ns"] - epoch) * 1e-9 for row in usable],
        [row["energy_j"] - offset for row in usable],
    ).slope
