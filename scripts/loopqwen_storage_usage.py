"""Measure the whole checkout and APFS private allocation, including ignored and hidden files."""

import argparse
import ctypes
import os
import stat
import struct
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from loopqwen.io import save


DEFAULT_OUTPUT = Path("docs/measurements/loopqwen-v2/storage/checkout.json")


def measure(output=DEFAULT_OUTPUT):
    root = Path(".")
    usage = subprocess.check_output(["du", "-k", "-d", "1", "."], text=True)
    allocated = {
        p.removeprefix("./"): int(k) * 1024
        for k, p in (s.split("\t", 1) for s in usage.splitlines())
    }
    apparent = (
        int(subprocess.check_output(["du", "-Ask", "."], text=True).split()[0]) * 1024
    )
    info = {
        "as_of": datetime.now(UTC).isoformat(),
        "apparent_bytes": apparent,
        "allocated_before_clone_dedup": allocated.pop("."),
        "top_level_allocated": allocated,
    }
    if sys.platform == "darwin":
        # Darwin sys/attr.h: FSOPT_ATTR_CMN_EXTENDED and ATTR_CMNEXT_PRIVATESIZE.
        request = ctypes.create_string_buffer(
            struct.pack("=HHIIIII", 5, 0, 0, 0, 0, 0, 8)
        )
        out = ctypes.create_string_buffer(12)
        libc = ctypes.CDLL(None, use_errno=True)
        seen = set()
        private = Counter()
        for folder, _, files in os.walk(root):
            for name in files:
                p = Path(folder) / name
                st = p.lstat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                inode = (st.st_dev, st.st_ino)
                if st.st_nlink > 1:
                    if inode in seen:
                        continue
                    seen.add(inode)
                if libc.getattrlist(os.fsencode(p), request, out, len(out), 0x20):
                    raise OSError(ctypes.get_errno(), str(p))
                size, amount = struct.unpack("=IQ", out.raw)
                if size != 12:
                    raise ValueError("Unexpected APFS private-size response")
                private[p.parts[0] if len(p.parts) > 1 else "."] += amount
        info.update(
            apfs_private_regular_file_bytes=sum(private.values()),
            top_level_private_regular_files=dict(private),
            interpretation="APFS private allocation excludes shared clone extents. It can include inodes hard-linked outside the checkout. The directory sum counts clone allocations repeatedly. Neither number by itself is an exact deletion forecast.",
        )
    print(
        info["apparent_bytes"], info.get("apfs_private_regular_file_bytes"), flush=True
    )
    save(output, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    measure(parser.parse_args().output)
