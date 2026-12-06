"""Sample Darwin worker RSS outside the optimizer and keep one bounded record per job."""

import argparse
import shutil
import time

import psutil

from loopqwen.io import read, save
from scripts.generalist_service_scale_fit import FOLDER


def monitor(dispatcher):
    owner = psutil.Process(dispatcher)
    while owner.is_running() and owner.status() != psutil.STATUS_ZOMBIE:
        for path in (FOLDER / "charges").glob("*.json"):
            charge = read(path)
            if charge["status"] != "running":
                continue
            try:
                proc = psutil.Process(charge["pid"])
                if abs(proc.create_time() - charge["process_start"]) > 0.01:
                    raise ValueError("Worker PID was reused")
                rss = proc.memory_info().rss
            except psutil.NoSuchProcess:
                continue
            now = time.time()
            file = FOLDER / "memory" / path.name
            free = shutil.disk_usage(FOLDER).free
            available = psutil.virtual_memory().available
            r = (
                read(file)
                if file.is_file()
                else {
                    "job": charge["job"],
                    "pid": proc.pid,
                    "first_seconds_after_dispatch": now - charge["dispatch"],
                    "observations": 0,
                    "peak_observed_rss": 0,
                    "minimum_free_volume": free,
                    "minimum_available_ram": available,
                }
            )
            r.update(
                observations=r["observations"] + 1,
                last_seconds_after_dispatch=now - charge["dispatch"],
                peak_observed_rss=max(r["peak_observed_rss"], rss),
                minimum_free_volume=min(r["minimum_free_volume"], free),
                minimum_available_ram=min(r["minimum_available_ram"], available),
            )
            save(file, r)
        time.sleep(5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dispatcher", type=int)
    monitor(cli.parse_args().dispatcher)
