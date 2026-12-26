"""Reproduce the OpenCV 5.1 IPP AVX2 normalization table.

Use Python 3.14 on Linux x86-64 with opencv-contrib-python-headless==5.1.0.95
and numpy==2.5.5. Run this script to verify the committed table or add
--write to regenerate it. Enumerating every possible channel mass takes
several minutes. Neither Python nor OpenCV is used to build or run the crate.
"""

import argparse
import math
from pathlib import Path
import struct

import cv2
import numpy as np


LIMIT = 255 * 512 * 512
BLOCK = 1 << 15
OUTPUT = Path(__file__).resolve().parents[1] / "src" / "normalization.bin"


def reference():
    # The middle three terms give mu20 = mu21 = 2 with zero mass and
    # zero first moments. Add the requested mass on the x=0 axis. Split
    # off the low two bits so every integer fits exactly in float32,
    # and cancel their contribution to the first y moment.
    plane = np.zeros((4, 3), np.float32)
    plane[1] = [1, -2, 1]
    for mass in range(1, LIMIT + 1):
        low = mass & 3
        plane[0, 0], plane[2, 0], plane[3, 0] = mass - low, 3 * low, -2 * low
        m = cv2.moments(plane)
        if m["m00"] != mass or m["mu20"] != 2 or m["mu21"] != 2:
            raise ValueError(f"unexpected spatial moments at mass {mass}")
        yield m["nu20"] / 2, m["nu21"] / 2


def nearest_third(mass):
    # Round 1/sqrt(mass**5) to a 53-bit significand with integer
    # arithmetic, independently of both libm and the Rust implementation.
    d = mass**5
    shift = 52 + ((d - 1).bit_length() + 1) // 2
    n = 1 << (2 * shift)
    lower = math.isqrt(n // d)
    if (2 * lower + 1) ** 2 * d < 4 * n:
        lower += 1
    return math.ldexp(lower, -shift)


def corrections(samples):
    changes = ({}, {})
    for mass, expected in enumerate(samples, 1):
        nearest = (1.0 / (mass * mass), nearest_third(mass))
        for i, (a, b) in enumerate(zip(nearest, expected)):
            if a != b:
                if math.nextafter(a, b) != b:
                    raise ValueError(f"more than one ULP at mass {mass}")
                changes[i][mass] = b > a
    if mass != LIMIT:
        raise ValueError("incomplete mass range")
    return changes


def encode(changes):
    buckets = [[] for _ in range(2 * LIMIT // BLOCK)]
    for order, (factor, entries) in enumerate(zip((2, 4), changes)):
        for mass, up in sorted(entries.items()):
            if mass * factor <= LIMIT and entries.get(mass * factor) != up:
                raise ValueError(f"rounding differs at mass {mass * factor}")
            if mass % factor == 0:
                if entries.get(mass // factor) != up:
                    raise ValueError(f"rounding differs at mass {mass // factor}")
                continue
            bucket, low = divmod(mass, BLOCK)
            buckets[order * (LIMIT // BLOCK) + bucket].append(2 * low + up)
    offsets, words = [0], []
    for bucket in buckets:
        words.extend(bucket)
        offsets.append(len(words))
    return struct.pack(f"<{len(offsets) + len(words)}H", *offsets, *words)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    ipp = cv2.ipp.getIppVersion()
    if not cv2.ipp.useIPP() or "AVX2 (l9) 2026.1.0" not in ipp or cv2.__version__ != "5.1.0":
        raise SystemExit(
            f"expected OpenCV 5.1.0 and IPP 2026.1.0 AVX2, got {cv2.__version__} / {ipp}"
        )
    table = encode(corrections(reference()))
    if args.write:
        OUTPUT.write_bytes(table)
    elif table != OUTPUT.read_bytes():
        raise SystemExit("normalization table differs")
    print(f"verified {LIMIT:,} masses, {len(table):,} bytes")
