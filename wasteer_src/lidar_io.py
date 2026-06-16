"""
lidar_io.py — VTK file loading with multipart-envelope unwrapping.

Handles the quirky file format used in this hackathon:
  - Files are wrapped in multipart/form-data HTTP envelopes
  - Inside is a VTK Legacy Binary format point cloud
  - Big-endian floats (>f4) or doubles (>f8)
  - Just point coordinates, no topology
"""
from pathlib import Path
import re
import numpy as np


def is_valid_data_dir(p: Path) -> bool:
    """True if p is a real date folder (not macOS metadata or hidden)."""
    if not p.is_dir():
        return False
    if p.name.startswith(".") or p.name.startswith("__"):
        return False
    return p.name.isdigit() and len(p.name) == 8


def is_valid_scan_file(p: Path) -> bool:
    """True if p looks like a real scan file (not metadata, not corrupt)."""
    if not p.is_file():
        return False
    if p.name.startswith("."):
        return False
    if p.stat().st_size < 1024:  # real scans are megabytes
        return False
    return True


def extract_vtk_payload(data: bytes) -> bytes:
    """
    Extract the actual VTK content from a (potentially) multipart-wrapped file.
    Returns the bytes starting from '# vtk DataFile Version'.
    """
    start = data.find(b"# vtk DataFile Version")
    if start < 0:
        raise RuntimeError("No VTK payload found in file")

    payload = data[start:]
    # Strip trailing multipart boundary if present
    if data.startswith(b"--"):
        boundary = data.split(b"\r\n", 1)[0]
        for marker in (b"\r\n" + boundary, b"\n" + boundary):
            end = payload.find(marker)
            if end != -1:
                payload = payload[:end]
                break
    return payload


def read_vtk_points(payload: bytes) -> np.ndarray:
    """
    Parse the POINTS block of a VTK legacy binary file.
    Returns an (N, 3) numpy array of XYZ coordinates as float64.
    """
    match = re.search(rb"POINTS\s+(\d+)\s+(\w+)\s*\n", payload)
    if not match:
        raise RuntimeError("Could not find POINTS block")

    n_points = int(match.group(1))
    dtype_name = match.group(2).decode().lower()
    dtype = ">f4" if dtype_name == "float" else ">f8"  # VTK = big-endian
    data_start = match.end()

    pts = np.frombuffer(payload, dtype=dtype, count=n_points * 3, offset=data_start)
    return pts.reshape(n_points, 3).astype(np.float64)


def load_scan(path: Path) -> np.ndarray:
    """Load a single VTK scan, returning the (N, 3) point cloud."""
    return read_vtk_points(extract_vtk_payload(path.read_bytes()))


def safe_load_scan(path: Path) -> np.ndarray | None:
    """Load a scan, returning None on failure (graceful degradation)."""
    try:
        pts = load_scan(path)
        if len(pts) < 1000:
            return None
        return pts
    except Exception:
        return None


def list_all_scans(lidar_root: Path) -> list[Path]:
    """Walk the lidar root and return every valid scan path, sorted by time."""
    paths = []
    for day_dir in sorted(lidar_root.iterdir()):
        if not is_valid_data_dir(day_dir):
            continue
        for scan_path in sorted(day_dir.iterdir()):
            if is_valid_scan_file(scan_path):
                paths.append(scan_path)
    return paths


def parse_scan_timestamp(path: Path) -> "pd.Timestamp":
    """Parse the timestamp embedded in a scan filename like '20260219000018_uuid'."""
    import pandas as pd
    stem = path.stem if path.suffix else path.name
    ts_str = stem.split("_")[0]  # e.g. '20260219000018'
    if len(ts_str) >= 14:
        return pd.to_datetime(ts_str[:14], format="%Y%m%d%H%M%S")
    return pd.to_datetime(ts_str[:8], format="%Y%m%d")
