#!/usr/bin/env python3
"""Page-cache-friendly sha256 of large .basalt weight files.

Basalt gate plan, step 1 (read-only): hash the .basalt files WITHOUT evicting
the live model's working set from page cache. Each consumed chunk is dropped
with POSIX_FADV_DONTNEED immediately after hashing, so a 130GB sequential
read does not push out expert pages the resident engine is using.

Run inside the scheduler container with idle priority:
  nice -n 19 ionice -c 3 python3 /app/scripts/basalt-hash.py <file> [<file>...]
Writes SHA256SUMS (basename-only entries) in the directory of the first file
plus a copy at /app/SHA256SUMS.basalt when /app is writable.
"""
import hashlib
import os
import sys
import time

CHUNK = 64 * 1024 * 1024  # 64MB


def hash_file(path):
    h = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    size = os.fstat(fd).st_size
    off = 0
    t0 = time.time()
    while True:
        b = os.read(fd, CHUNK)
        if not b:
            break
        h.update(b)
        try:
            os.posix_fadvise(fd, off, len(b), os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        off += len(b)
        if off % (8 * 1024 ** 3) < CHUNK:
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {os.path.basename(path)} "
                  f"{off / 2**30:.0f}/{size / 2**30:.0f}GB {el:.0f}s "
                  f"({off / el / 2**20:.0f} MB/s)", flush=True)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    os.close(fd)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        print("usage: basalt-hash.py <file> [<file>...]", file=sys.stderr)
        return 2
    lines = []
    for p in sys.argv[1:]:
        d = hash_file(p)
        line = f"{d}  {os.path.basename(p)}"
        print(line, flush=True)
        lines.append(line)
    text = "\n".join(lines) + "\n"
    reg = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])),
                       "SHA256SUMS")
    with open(reg, "w") as f:
        f.write(text)
    print(f"wrote {reg}", flush=True)
    try:
        with open("/app/SHA256SUMS.basalt", "w") as f:
            f.write(text)
        print("wrote /app/SHA256SUMS.basalt", flush=True)
    except OSError as e:
        print(f"note: could not write /app copy: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
