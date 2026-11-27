#!/usr/bin/env python3
"""Download the exact public M3ED files used by the real-event benchmark."""
from __future__ import annotations

import argparse
import http.client
import json
import re
import socket
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://m3ed-dist.s3.us-west-2.amazonaws.com/processed"
DEFAULT_SEQUENCES = [
    "car_urban_day_penno_small_loop",
    "car_urban_day_horse",
    "car_urban_day_rittenhouse",
]
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"
CONTENT_RANGE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")
RETRYABLE = (
    ConnectionError,
    TimeoutError,
    socket.timeout,
    ssl.SSLError,
    http.client.HTTPException,
    urllib.error.URLError,
)


def request(url: str, *, method: str = "GET", headers: dict[str, str] | None = None):
    base_headers = {"Accept-Encoding": "identity", "User-Agent": "EvRoot/1.0"}
    base_headers.update(headers or {})
    return urllib.request.Request(url, method=method, headers=base_headers)


def remote_info(url: str, timeout: float, max_retries: int) -> tuple[int, str]:
    """Read immutable S3 object metadata, retrying transient network failures."""
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(request(url, method="HEAD"), timeout=timeout) as response:
                return int(response.headers["Content-Length"]), response.headers.get("ETag", "")
        except RETRYABLE as exception:
            if attempt == max_retries:
                raise RuntimeError(f"HEAD failed after {max_retries + 1} attempts: {url}") from exception
            delay = min(30, 2**min(attempt, 5))
            print(f"HEAD failed ({exception!r}); retry in {delay}s", flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def quarantine_invalid_partial(partial: Path, destination: Path) -> None:
    """Do not resume an HTML/error response that an accelerator saved as data."""
    if not partial.is_file() or partial.stat().st_size == 0 or destination.suffix != ".h5":
        return
    with partial.open("rb") as stream:
        signature = stream.read(len(HDF5_SIGNATURE))
    if signature == HDF5_SIGNATURE:
        return
    invalid = partial.with_name(partial.name + f".invalid-{int(time.time())}")
    partial.rename(invalid)
    print(f"invalid partial was moved aside: {invalid}", flush=True)


def validate_range_response(
    response, *, start: int, end: int, expected_bytes: int, expected_etag: str
) -> None:
    if response.status != 206:
        raise RuntimeError(f"server ignored byte Range: HTTP {response.status}")
    value = response.headers.get("Content-Range", "")
    match = CONTENT_RANGE.fullmatch(value)
    if not match:
        raise RuntimeError(f"missing or invalid Content-Range: {value!r}")
    actual_start, actual_end, actual_total = map(int, match.groups())
    if (actual_start, actual_end, actual_total) != (start, end, expected_bytes):
        raise RuntimeError(
            "unexpected Content-Range: "
            f"{value!r}, expected 'bytes {start}-{end}/{expected_bytes}'"
        )
    actual_etag = response.headers.get("ETag", "")
    if expected_etag and actual_etag and actual_etag != expected_etag:
        raise RuntimeError(f"remote object changed: ETag {actual_etag} != {expected_etag}")


def download(
    url: str,
    destination: Path,
    expected_bytes: int,
    expected_etag: str,
    *,
    request_bytes: int,
    timeout: float,
    max_retries: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    if destination.is_file() and destination.stat().st_size == expected_bytes:
        print(f"exists: {destination}")
        return
    if destination.exists():
        raise RuntimeError(
            f"existing file has wrong size: {destination} "
            f"({destination.stat().st_size} != {expected_bytes})"
        )

    quarantine_invalid_partial(partial, destination)
    if partial.is_file() and partial.stat().st_size > expected_bytes:
        raise RuntimeError(f"partial file is larger than remote object: {partial}")
    offset = partial.stat().st_size if partial.is_file() else 0
    print(
        f"download: {url} ({expected_bytes / 2**30:.2f} GiB, "
        f"resume at {offset / 2**30:.2f} GiB)",
        flush=True,
    )

    failures_without_progress = 0
    last_report = time.monotonic()
    while offset < expected_bytes:
        end = min(offset + request_bytes, expected_bytes) - 1
        before = offset
        range_request = request(
            url,
            headers={
                "Range": f"bytes={offset}-{end}",
                **({"If-Match": expected_etag} if expected_etag else {}),
            },
        )
        try:
            with urllib.request.urlopen(range_request, timeout=timeout) as response:
                validate_range_response(
                    response,
                    start=offset,
                    end=end,
                    expected_bytes=expected_bytes,
                    expected_etag=expected_etag,
                )
                with partial.open("ab") as stream:
                    while offset <= end:
                        try:
                            chunk = response.read(min(8 << 20, end + 1 - offset))
                        except http.client.IncompleteRead as exception:
                            chunk = exception.partial
                            if chunk:
                                stream.write(chunk)
                                offset += len(chunk)
                            raise
                        if not chunk:
                            break
                        stream.write(chunk)
                        offset += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 10:
                            print(
                                f"  {offset / 2**30:.2f}/{expected_bytes / 2**30:.2f} GiB "
                                f"({100 * offset / expected_bytes:.1f}%)",
                                flush=True,
                            )
                            last_report = now
        except RETRYABLE + (RuntimeError,) as exception:
            # Bytes written before a disconnect remain valid because the
            # response's Content-Range and ETag were checked first.
            offset = partial.stat().st_size if partial.is_file() else 0
            progressed = offset > before
            failures_without_progress = 0 if progressed else failures_without_progress + 1
            if failures_without_progress > max_retries:
                raise RuntimeError(
                    f"download made no progress after {max_retries + 1} attempts: {partial}"
                ) from exception
            delay = 1 if progressed else min(30, 2**min(failures_without_progress - 1, 5))
            print(
                f"connection interrupted at {offset / 2**30:.3f} GiB ({exception!r}); "
                f"resume in {delay}s",
                flush=True,
            )
            time.sleep(delay)
            continue

        offset = partial.stat().st_size
        if offset < end + 1:
            # A clean early EOF is still a dropped connection. Resume from the
            # exact byte written instead of failing the whole multi-GiB file.
            failures_without_progress = 0 if offset > before else failures_without_progress + 1
            if failures_without_progress > max_retries:
                raise RuntimeError(
                    f"download made no progress after {max_retries + 1} attempts: {partial}"
                )
            delay = 1 if offset > before else min(30, 2**min(failures_without_progress - 1, 5))
            print(
                f"connection ended early at {offset / 2**30:.3f} GiB; resume in {delay}s",
                flush=True,
            )
            time.sleep(delay)
        else:
            failures_without_progress = 0

    if partial.stat().st_size != expected_bytes:
        raise RuntimeError(f"incomplete download: {partial}")
    if destination.suffix == ".h5":
        with partial.open("rb") as stream:
            if stream.read(len(HDF5_SIGNATURE)) != HDF5_SIGNATURE:
                raise RuntimeError(f"downloaded file is not HDF5: {partial}")
    partial.replace(destination)
    print(f"complete: {destination}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", nargs="+", default=DEFAULT_SEQUENCES)
    parser.add_argument("--out", type=Path, default=ROOT / "data/raw/m3ed")
    parser.add_argument("--list-only", action="store_true", help="only query the required download size")
    parser.add_argument(
        "--request-chunk-mib",
        type=int,
        default=512,
        help="size of each HTTP range request; use 64 or 128 on unstable connections",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="timeout of a single network read in seconds")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=20,
        help="retries while no download progress is made",
    )
    args = parser.parse_args()
    if args.request_chunk_mib <= 0 or args.timeout <= 0 or args.max_retries < 0:
        parser.error("chunk and timeout must be positive, max-retries must not be negative")

    records = []
    for sequence in args.sequences:
        directory = args.out / sequence
        for suffix in ("data.h5", "pose_gt.h5", "global.pcd"):
            name = f"{sequence}_{suffix}"
            url = f"{BASE}/{sequence}/{name}"
            target = directory / name
            expected_bytes, etag = remote_info(url, args.timeout, args.max_retries)
            if not args.list_only:
                download(
                    url,
                    target,
                    expected_bytes,
                    etag,
                    request_bytes=args.request_chunk_mib << 20,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                )
            records.append(
                {
                    "sequence": sequence,
                    "url": url,
                    "path": str(target),
                    "bytes": expected_bytes,
                    "etag": etag,
                }
            )
    total = sum(record["bytes"] for record in records)
    print(json.dumps({"files": len(records), "bytes": total, "gib": total / 2**30}, indent=2))
    if args.list_only:
        return 0
    (args.out / "download_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
