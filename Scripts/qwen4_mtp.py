"""Extract only the native Qwen4-35B-A3B predictor from pinned public shards."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

REV = "849378c8db0d4537b7c6731738147378729d8920"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}"


def fetch(url, start, end, dest):
    # Half-open ranges. Reject servers which ignore Range or return a different slice.
    headers = dest.with_suffix(".headers")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-filesize", str(end-start),
                    "-D", str(headers), "-r", f"{start}-{end-1}", "-o", str(dest), url],
                   check=True)
    ranges = [line.lower() for line in headers.read_text().splitlines()
              if line.lower().startswith("content-range:")]
    if (not ranges or not ranges[-1].startswith(f"content-range: bytes {start}-{end-1}/")
            or dest.stat().st_size != end-start):
        raise ValueError("Unexpected shard byte range")


def plan(tmp):
    tensors, spans, offset = {}, [], 0
    for shard in (31, 32, 33):
        url = f"{BASE}/model-{shard:05d}-of-00033.safetensors"
        prefix = tmp / "header"
        fetch(url, 0, 131072, prefix)
        data = prefix.read_bytes()
        size = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8:8+size])
        rows = sorted((v["data_offsets"], k, v) for k, v in header.items()
                      if k.startswith("mtp."))
        first = cursor = rows[0][0][0]
        for (a, b), key, meta in rows:
            if (cursor != a or key in tensors or meta["dtype"] != "BF16"
                    or b-a != 2*math.prod(meta["shape"])):
                raise ValueError(key)
            tensors[key] = dict(meta, data_offsets=[offset, offset+b-a])
            offset += b-a
            cursor = b
        spans.append((url, 8+size+first, 8+size+cursor))
    if len(tensors) != 31 or offset != 1717249536:
        raise ValueError(f"Unexpected MTP layout {len(tensors)} tensors, {offset} bytes")
    return tensors, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.expanduser()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        tmp = Path(scratch)
        tensors, spans = plan(tmp)
        result = tmp / "head"
        result.mkdir()
        header = json.dumps(tensors, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        with (result / "mtp.safetensors").open("wb") as f:
            f.write(struct.pack("<Q", len(header)))
            f.write(header)
            for url, start, end in spans:
                while start < end:
                    stop = min(start + 64*1024**2, end)
                    chunk = tmp / "chunk"
                    fetch(url, start, stop, chunk)
                    f.write(chunk.read_bytes())
                    start = stop
        # Runtime quantization recipe. The on-disk predictor remains raw BF16.
        (result / "config.json").write_text(json.dumps({
            "source_revision": REV, "quantization_config":
            {"bits": 8, "group_size": 64, "mode": "affine"}}))
        os.rename(result, out)


if __name__ == "__main__":
    main()
