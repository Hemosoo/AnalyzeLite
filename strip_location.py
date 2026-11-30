"""Copy iPhone videos with the recording location zeroed out, so they can be committed.

    uv run strip_location.py ~/Downloads/F0*.MOV --out fridge

iPhone .MOV files store where they were filmed as an ISO 6709 string ("+39.9522-075.1932+012.345/") in the
movie header, and sometimes again in a stale copy of the header inside the media data. This writes a copy with
every digit of those strings set to 0 (same length, so nothing else in the file moves; the video is untouched),
then checks the copy for any coordinates left anywhere in the file.
"""
import argparse
import re
import struct
import sys
from pathlib import Path

ISO6709 = re.compile(rb"[+-]\d{2}\.\d+[+-]\d{3}\.\d+(?:[+-]\d+(?:\.\d+)?)?(?:CRS[A-Za-z0-9:]+)?/")


def atoms(data):
    """Top-level (type, start, end) of a QuickTime file."""
    i = 0
    while i + 8 <= len(data):
        size, typ = struct.unpack(">I4s", data[i:i + 8])
        if size == 1:
            size = struct.unpack(">Q", data[i + 8:i + 16])[0]
        elif size == 0:
            size = len(data) - i
        yield typ, i, i + size
        i += size


def zero(m):
    return re.sub(rb"\d", b"0", m.group(0))


def strip(src, dst):
    data = bytearray(Path(src).read_bytes())
    n = 0
    for typ, a, b in atoms(data):
        if typ == b"moov":
            patched, k = ISO6709.subn(zero, bytes(data[a:b]))
            data[a:b] = patched
            n += k
    # Some iPhone files also keep a stale copy of the header metadata inside mdat (left over when the header was
    # rewritten). Zero those too, but only where the string is a QuickTime text value (a "data" atom of type 1),
    # so video samples are never touched.
    tagged = re.compile(rb"(?<=data\x00\x00\x00\x01\x00\x00\x00\x00)" + ISO6709.pattern)
    patched, k = tagged.subn(zero, bytes(data))
    data[:] = patched
    n += k
    left = [m.group(0) for m in ISO6709.finditer(data) if re.search(rb"[1-9]", m.group(0))]
    Path(dst).write_bytes(data)
    return n, left


def main():
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--out", required=True, help="folder for the cleaned copies (the originals are not changed)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bad = False
    for src in args.videos:
        dst = out / Path(src).name
        n, left = strip(src, dst)
        status = "OK" if not left else f"STILL HAS COORDINATES: {left[:3]}"
        bad |= bool(left)
        print(f"{src} -> {dst}: {n} location string(s) zeroed. {status}")
    if bad:
        sys.exit("Some files still contain coordinates; don't commit them.")


if __name__ == "__main__":
    main()
