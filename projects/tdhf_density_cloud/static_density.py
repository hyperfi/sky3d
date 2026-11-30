"""Read sequential Sky3D HF checkpoints and export total densities."""

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np

from sky3d_response.density import DensitySnapshot, _read_record


@dataclass(frozen=True)
class CheckpointHeader:
    iteration: int
    time_fm_c: float
    force: str
    neutron_states: int
    neutrons: int
    protons: int
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    spacing_fm: tuple[float, float, float]
    dv: float
    occupations: np.ndarray

    @property
    def shape(self):
        return tuple(len(axis) for axis in self.axes)


def read_checkpoint_header(handle, path: Path) -> CheckpointHeader:
    raw = _read_record(handle)
    layout = "<id8s7i5d"
    if raw is None or len(raw) != struct.calcsize(layout):
        raise ValueError(f"{path}: unexpected Sky3D checkpoint header")
    iteration, time, force, states, neutrons, protons, _, _, neutron_states, _, *_ = struct.unpack(
        layout, raw,
    )
    nx, ny, nz, dx, dy, dz, dv = struct.unpack("<3i4d", _read_record(handle))
    coordinates = np.frombuffer(_read_record(handle), dtype="<f8")
    x, y, z = np.split(coordinates, [nx, nx + ny])
    if len(z) != nz:
        raise ValueError(f"{path}: coordinate and grid dimensions differ")
    occupations = np.frombuffer(_read_record(handle), dtype="<f8", count=states)
    nodes = np.frombuffer(_read_record(handle), dtype="<i4", count=states)
    if np.any(nodes != 0):
        raise ValueError(f"{path}: expected a single-process checkpoint")
    return CheckpointHeader(
        iteration, time, force.decode("ascii").strip(), neutron_states, neutrons, protons,
        (x, y, z), (dx, dy, dz), dv, occupations,
    )


def checkpoint_spinors(handle, header, path: Path):
    shape = (*header.shape, 2)
    complex_dtype = np.dtype("<c16")
    size = int(np.prod(shape)) * complex_dtype.itemsize
    for _ in header.occupations:
        record = _read_record(handle)
        if record is None or len(record) != size:
            raise ValueError(f"{path}: missing or invalid spinor record")
        yield np.frombuffer(record, dtype=complex_dtype).reshape(shape, order="F")
    if _read_record(handle) is not None:
        raise ValueError(f"{path}: trailing checkpoint records")


def read_static_checkpoint(path: Path) -> DensitySnapshot:
    with path.open("rb") as handle:
        header = read_checkpoint_header(handle, path)
        rho = np.zeros(header.shape)
        for occupation, psi in zip(header.occupations, checkpoint_spinors(handle, header, path), strict=True):
            rho += occupation * np.sum(np.abs(psi) ** 2, axis=3)

    particle_number = float(rho.sum() * header.dv)
    if not np.isclose(particle_number, header.neutrons + header.protons, rtol=0, atol=1e-6):
        raise ValueError(f"{path}: unexpected integrated particle number {particle_number}")
    return DensitySnapshot(header.iteration, 0.0, header.spacing_fm, header.dv, *header.axes, rho)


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
