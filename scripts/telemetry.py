"""Background NVML sampler. Polls as fast as it can and writes rows to a list; save() dumps CSV.
Also records event markers (phase changes) from the workload thread with perf_counter timestamps."""
import csv
import threading
import time

import pynvml as nv

FIELDS = ["t", "p_default_mw", "p_instant_mw", "p_average_mw", "util_gpu", "util_mem",
          "mem_used_mb", "clk_sm", "clk_mem", "temp_c", "energy_mj"]


class Sampler:
    def __init__(self, index=0, min_interval=0.01):
        nv.nvmlInit()
        self.h = nv.nvmlDeviceGetHandleByIndex(index)
        self.rows, self.events = [], []
        self.min_interval = min_interval
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)

    def _read(self):
        h = self.h
        fv = nv.nvmlDeviceGetFieldValues(h, [nv.NVML_FI_DEV_POWER_INSTANT, nv.NVML_FI_DEV_POWER_AVERAGE])
        u = nv.nvmlDeviceGetUtilizationRates(h)
        m = nv.nvmlDeviceGetMemoryInfo(h)
        return [time.perf_counter(), nv.nvmlDeviceGetPowerUsage(h), fv[0].value.uiVal, fv[1].value.uiVal,
                u.gpu, u.memory, m.used // 2**20,
                nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM), nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU), nv.nvmlDeviceGetTotalEnergyConsumption(h)]

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.rows.append(self._read())
            dt = self.min_interval - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)

    def mark(self, label):
        self.events.append((time.perf_counter(), label))

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join()

    def save(self, path_prefix):
        with open(path_prefix + "_telemetry.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(FIELDS)
            w.writerows(self.rows)
        with open(path_prefix + "_events.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "label"])
            w.writerows(self.events)
