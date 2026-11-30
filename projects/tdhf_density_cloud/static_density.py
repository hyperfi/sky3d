"""Recover the total density directly from a sequential static HF checkpoint."""

from pathlib import Path
import struct

import numpy as np

from sky3d_response.density import DensitySnapshot, _read_record


def read_static_checkpoint(path: Path) -> DensitySnapshot:
    with path.open("rb") as handle:
        header = _read_record(handle)
        if header is None or len(header) != struct.calcsize("<id8s7i5d"):
            raise ValueError(f"{path}: unexpected Sky3D checkpoint header")
        iteration, _, _, states, neutrons, protons = struct.unpack_from("<id8s3i", header)
        nx, ny, nz, dx, dy, dz, dv = struct.unpack("<3i4d", _read_record(handle))
        coordinates = np.frombuffer(_read_record(handle), dtype="<f8")
        x, y, z = np.split(coordinates, [nx, nx + ny])
        if len(z) != nz:
            raise ValueError(f"{path}: coordinate and grid dimensions differ")
        occupations = np.frombuffer(_read_record(handle), dtype="<f8", count=states)
        nodes = np.frombuffer(_read_record(handle), dtype="<i4", count=states)
        if np.any(nodes != 0):
            raise ValueError(f"{path}: expected a single-process checkpoint")

        rho = np.zeros((nx, ny, nz))
        for occupation in occupations:
            record = _read_record(handle)
            if record is None or len(record) != nx * ny * nz * 2 * 16:
                raise ValueError(f"{path}: missing or invalid spinor record")
            psi = np.frombuffer(record, dtype="<c16").reshape((nx, ny, nz, 2), order="F")
            rho += occupation * np.sum(np.abs(psi) ** 2, axis=3)
        if _read_record(handle) is not None:
            raise ValueError(f"{path}: trailing checkpoint records")

    particle_number = float(rho.sum() * dv)
    if not np.isclose(particle_number, neutrons + protons, rtol=0, atol=1e-6):
        raise ValueError(f"{path}: unexpected integrated particle number {particle_number}")
    return DensitySnapshot(iteration, 0.0, (dx, dy, dz), dv, x, y, z, rho)


def write_static_tdd(path: Path, snapshot: DensitySnapshot):
    """Write a total-Rho file in the same record layout as Sky3D."""
    header = struct.pack("<id3i", snapshot.iteration, 0.0, *snapshot.density_fm3.shape)
    grid = np.concatenate((
        [*snapshot.spacing_fm, snapshot.cell_volume_fm3],
        snapshot.x_fm, snapshot.y_fm, snapshot.z_fm,
    )).astype("<f8")
    field = struct.pack("<10sii", b"Rho       ", 0, 0)
    density = snapshot.density_fm3.astype("<f8").tobytes(order="F")
    with path.open("wb") as handle:
        for record in (header, grid.tobytes(), field, density):
            marker = struct.pack("<i", len(record))
            handle.write(marker)
            handle.write(record)
            handle.write(marker)
