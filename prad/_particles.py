"""Tracked-particles binary I/O and initial-condition helpers.

Binary formats are defined in the tracked-particles design and are shared with
the Rust loader (`rust/src/loaders/particles.rs::load_from_file`) and writer
(`rust/src/gpu/renderer.rs::write_tracked_bin`):

Input `particles.bin` (Python → Rust):

    Header (24 bytes, little-endian):
        magic:        [u8; 8] = b"PRADPART"
        version:      u32     = 1
        n_particles:  u32
        reserved:     [u8; 8] = zeros
    Then n_particles records of 28 bytes each:
        position_m:   [f32; 3]
        direction:    [f32; 3]  (unit vector)
        energy_MeV:   f32

Output `tracked.bin` (Rust → Python):

    Header (24 bytes, little-endian):
        magic:        [u8; 8] = b"PRADTRCK"
        version:      u32     = 1
        n_particles:  u32
        reserved:     [u8; 8] = zeros
    Then n_particles records of 32 bytes each:
        position_m:   [f32; 3]
        status:       u32
        velocity:     [f32; 3]
        energy_MeV:   f32

Record ordering in `tracked.bin` is by `original_id` (= input index). No gaps,
no reordering.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Union

import numpy as np

# Status enum — mirror of the GLSL / Rust shared values.  Exported at package
# root via `prad.STATUS_*`.
STATUS_ACTIVE            = 0
STATUS_HIT_DETECTOR      = 1
STATUS_MISSED_DETECTOR   = 2
STATUS_EXITED_SIDEWAYS   = 3
STATUS_REFLECTED         = 4
STATUS_MAX_STEPS         = 5
STATUS_STOPPED_BY_OPAQUE = 6

# Field-grid exit face enum — mirror of the GLSL / Rust shared values.
FACE_NONE    = 0
FACE_X_MINUS = 1
FACE_X_PLUS  = 2
FACE_Y_MINUS = 3
FACE_Y_PLUS  = 4
FACE_Z_MINUS = 5
FACE_Z_PLUS  = 6


_PART_MAGIC = b"PRADPART"
_TRCK_MAGIC = b"PRADTRCK"
_XPLN_MAGIC = b"PRADXPLN"
_HEADER_BYTES = 24
_INPUT_RECORD_BYTES  = 28   # 3*4 + 3*4 + 4
_OUTPUT_RECORD_BYTES = 32   # 3*4 + 4 + 3*4 + 4


def round_to_f32(
    positions: np.ndarray,
    directions: np.ndarray,
    energies: np.ndarray,
):
    """Round-trip ICs through f32 as they will be seen by the GPU.

    Writing `particles.bin` casts to float32. For the Python side (e.g. a
    thin-kick reference) to use identical initial conditions, call this first
    and operate on the returned float64 arrays, which have been cast to f32
    and back and had directions re-normalized in float64.

    Parameters
    ----------
    positions : array-like, shape (N, 3)
    directions : array-like, shape (N, 3)   (any magnitude; re-normalized)
    energies : array-like, shape (N,)       MeV

    Returns
    -------
    positions_f64, directions_f64, energies_f64 : np.ndarray
        float64 arrays round-tripped through f32 (with directions re-normalized
        in float64 after the f32 cast).
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    dir_ = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    e = np.asarray(energies, dtype=np.float64).reshape(-1)
    if not (pos.shape[0] == dir_.shape[0] == e.shape[0]):
        raise ValueError(
            f"shape mismatch: positions={pos.shape}, directions={dir_.shape}, energies={e.shape}"
        )

    pos_f32 = pos.astype(np.float32).astype(np.float64)
    dir_f32 = dir_.astype(np.float32).astype(np.float64)
    e_f32   = e.astype(np.float32).astype(np.float64)

    # Re-normalize in float64, matching the Rust loader's `dir.normalize()`
    # (which happens after the f32 read).  Guard against zero vectors.
    norms = np.linalg.norm(dir_f32, axis=1, keepdims=True)
    safe = np.where(norms > 0.0, norms, 1.0)
    dir_f32 = dir_f32 / safe

    return pos_f32, dir_f32, e_f32


def write_particles_bin(
    path: Union[str, Path],
    position_m: np.ndarray,
    direction: np.ndarray,
    energy_MeV: np.ndarray,
) -> None:
    """Write a `particles.bin` initial-condition file for tracked mode.

    Arrays are cast to float32 and packed into the binary format above.
    `direction` is written as-is (no re-normalization); use `round_to_f32`
    first if you want the Python-side reference to see the same unit vectors
    that the Rust loader will use.
    """
    pos = np.ascontiguousarray(position_m, dtype=np.float32).reshape(-1, 3)
    dir_ = np.ascontiguousarray(direction, dtype=np.float32).reshape(-1, 3)
    e = np.ascontiguousarray(energy_MeV, dtype=np.float32).reshape(-1)
    n = pos.shape[0]
    if not (dir_.shape[0] == n and e.shape[0] == n):
        raise ValueError(
            f"shape mismatch: position={pos.shape}, direction={dir_.shape}, energy={e.shape}"
        )

    # One structured buffer: (pos[3], dir[3], E) per record, all f32.
    rec = np.empty((n, 7), dtype=np.float32)
    rec[:, 0:3] = pos
    rec[:, 3:6] = dir_
    rec[:, 6]   = e

    header = struct.pack("<8sII8s", _PART_MAGIC, 1, n, b"\x00" * 8)
    data = rec.tobytes(order="C")

    with open(path, "wb") as f:
        f.write(header)
        f.write(data)


def read_tracked_bin(path: Union[str, Path]) -> dict:
    """Read `tracked.bin` and return a dict of numpy arrays.

    Keys:
        id          : int64 (N,)    original_id (== row index)
        status      : uint32 (N,)   STATUS_* enum
        position    : float32 (N, 3)   final position [m]
        velocity    : float32 (N, 3)   final velocity u = γv [m/s]
        energy_MeV  : float32 (N,)     final kinetic energy [MeV]
    """
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER_BYTES:
        raise ValueError(f"tracked.bin too short ({len(raw)} bytes)")

    magic, version, n, _reserved = struct.unpack("<8sII8s", raw[:_HEADER_BYTES])
    if magic != _TRCK_MAGIC:
        raise ValueError(f"tracked.bin bad magic: {magic!r}, expected {_TRCK_MAGIC!r}")
    if version != 1:
        raise ValueError(f"tracked.bin unsupported version: {version}")

    expected = _HEADER_BYTES + n * _OUTPUT_RECORD_BYTES
    if len(raw) != expected:
        raise ValueError(
            f"tracked.bin size mismatch: header says n={n} ({expected} bytes), "
            f"got {len(raw)} bytes"
        )

    # Each record: 3 f32 pos | 1 u32 status | 3 f32 vel | 1 f32 energy
    body = raw[_HEADER_BYTES:]
    # Parse status column separately to keep dtypes correct.
    # Use views into the raw bytes for zero-copy parsing.
    arr_u32 = np.frombuffer(body, dtype="<u4").reshape(n, 8)  # 32B / 4B = 8 u32
    arr_f32 = np.frombuffer(body, dtype="<f4").reshape(n, 8)

    position   = arr_f32[:, 0:3].copy()        # columns 0,1,2
    status     = arr_u32[:, 3].copy()          # column 3
    velocity   = arr_f32[:, 4:7].copy()        # columns 4,5,6
    energy_MeV = arr_f32[:, 7].copy()          # column 7

    ids = np.arange(n, dtype=np.int64)

    return {
        "id":          ids,
        "status":      status,
        "position":    position,
        "velocity":    velocity,
        "energy_MeV":  energy_MeV,
    }


def read_exit_plane_bin(path: Union[str, Path]) -> dict:
    """Read `exit_plane.bin` and return a dict of numpy arrays.

    Keys:
        id          : int64 (N,)    original_id (== row index)
        face        : uint32 (N,)   FACE_* enum
        position    : float32 (N, 3)  interpolated field-grid exit [m]
        velocity    : float32 (N, 3)  u = γv at the crossing [m/s]
        step_count  : uint32 (N,)   integrator step at the crossing

    face == FACE_NONE for protons that never left the field grid (never
    entered, or terminated inside).
    """
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER_BYTES:
        raise ValueError(f"exit_plane.bin too short ({len(raw)} bytes)")

    magic, version, n, _reserved = struct.unpack("<8sII8s", raw[:_HEADER_BYTES])
    if magic != _XPLN_MAGIC:
        raise ValueError(f"exit_plane.bin bad magic: {magic!r}, expected {_XPLN_MAGIC!r}")
    if version != 1:
        raise ValueError(f"exit_plane.bin unsupported version: {version}")

    expected = _HEADER_BYTES + n * _OUTPUT_RECORD_BYTES
    if len(raw) != expected:
        raise ValueError(
            f"exit_plane.bin size mismatch: header says n={n} ({expected} bytes), "
            f"got {len(raw)} bytes"
        )

    # Each record (32 B): 3 f32 pos | 1 u32 face | 3 f32 vel | 1 u32 step_count
    body = raw[_HEADER_BYTES:]
    arr_u32 = np.frombuffer(body, dtype="<u4").reshape(n, 8)
    arr_f32 = np.frombuffer(body, dtype="<f4").reshape(n, 8)

    position   = arr_f32[:, 0:3].copy()
    face       = arr_u32[:, 3].copy()
    velocity   = arr_f32[:, 4:7].copy()
    step_count = arr_u32[:, 7].copy()

    return {
        "id":         np.arange(n, dtype=np.int64),
        "face":       face,
        "position":   position,
        "velocity":   velocity,
        "step_count": step_count,
    }
