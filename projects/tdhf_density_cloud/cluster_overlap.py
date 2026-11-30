"""Scan squared overlaps between HF states and displaced fragment determinants."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq, ifft
from scipy.interpolate import RegularGridInterpolator

from cloud import DENSITY_CMAP, PROJECT
from static_density import CheckpointHeader, checkpoint_spinors, read_checkpoint_header


SEPARATIONS = np.arange(-80, 81) / 10.0
MIN_GRAM_EIGENVALUE = 1e-8
AXES = "xyz"
AXIS_COLORS = ("#af4734", "#24727c", "#62539c")


@dataclass
class State:
    header: CheckpointHeader
    orbitals: tuple[np.ndarray, np.ndarray]
    diagnostics: dict

    @property
    def mass(self):
        return self.header.neutrons + self.header.protons


def translate(orbitals, axis, shift, spacing):
    """Translate each spinor together on the periodic interpolation grid."""
    dimension = axis + 1
    momentum = 2 * np.pi * fftfreq(orbitals.shape[dimension], d=spacing)
    shape = [1] * orbitals.ndim
    shape[dimension] = momentum.size
    phase = np.exp(-1j * momentum * shift).reshape(shape)
    return ifft(phase * fft(orbitals, axis=dimension), axis=dimension)


def orbital_density(orbitals, dv):
    return sum(np.sum(np.abs(species) ** 2, axis=(0, 4)) for species in orbitals) / dv


def load_state(directory, expected_number):
    path = directory / "state.tdhf"
    with path.open("rb") as handle:
        header = read_checkpoint_header(handle, path)
        if header.time_fm_c != 0 or header.force != "Sly5":
            raise ValueError(f"{path}: expected a static SLy5 checkpoint")
        if (header.neutrons, header.protons) != (expected_number, expected_number):
            raise ValueError(f"{path}: unexpected neutron or proton number")
        count = len(header.occupations)
        if not np.allclose(header.occupations, 1.0, rtol=0, atol=1e-12) or (
            count != 2 * expected_number or header.neutron_states != expected_number
        ):
            raise ValueError(f"{path}: expected one unit-occupied spinor per particle")
        spinors = np.empty((count, *header.shape, 2), dtype=np.complex128)
        for wave, stored in zip(spinors, checkpoint_spinors(handle, header, path), strict=True):
            wave[:] = stored * np.sqrt(header.dv)
    log = (directory / "sky3d.log").read_text()
    if f"Static convergence criterion met at iteration {header.iteration}." not in log:
        raise ValueError(f"{path}: expected a converged checkpoint")

    rho = np.sum(np.abs(spinors) ** 2, axis=(0, 4))
    coordinate = np.stack(np.meshgrid(*header.axes, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = rho.ravel()
    center = np.average(coordinate, weights=weights, axis=0)
    relative = coordinate - center
    moments = (relative.T * weights) @ relative / weights.sum()
    for axis, component in enumerate(center):
        if abs(component) > 1e-12:
            spinors = translate(spinors, axis, -component, header.spacing_fm[axis])
    orbitals = spinors[:expected_number], spinors[expected_number:]
    gram_errors = []
    for species in orbitals:
        waves = species.reshape(expected_number, -1)
        gram_errors.append(np.max(np.abs(waves.conj() @ waves.T - np.eye(expected_number))))
    gram_error = float(max(gram_errors))
    if gram_error > 1e-9:
        raise ValueError(f"{path}: occupied orbitals are not orthonormal")
    return State(header, orbitals, {
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "converged_iteration": header.iteration,
        "center_before_alignment_fm": center.tolist(),
        "principal_rms_fm": np.sqrt(np.linalg.eigvalsh(moments)).tolist(),
        "cartesian_rms_fm": np.sqrt(np.diag(moments)).tolist(),
        "max_occupied_gram_error": gram_error,
    })


def axis_fourier(orbitals, axis):
    dimension = axis + 1
    transformed = np.moveaxis(fft(orbitals, axis=dimension, norm="ortho"), dimension, 0)
    return np.ascontiguousarray(transformed.reshape(transformed.shape[0], len(orbitals), -1))


def translated_overlap(left, right, momentum, displacement):
    """Calculate <left|T(displacement)|right> for all trial separations."""
    spectral = left.conj() @ right.swapaxes(1, 2)
    phases = np.exp(-1j * np.outer(displacement, momentum))
    return (phases @ spectral.reshape(len(momentum), -1)).reshape(len(displacement), left.shape[1], right.shape[1])


def fragment_shifts(first, second, separation):
    mass = first.mass + second.mass
    return -separation * second.mass / mass, separation * first.mass / mass


def scan_axis(target, first, second, axis):
    amount1, amount2 = fragment_shifts(first, second, SEPARATIONS)
    n = target.header.shape[axis]
    momentum = 2 * np.pi * fftfreq(n, d=target.header.spacing_fm[axis])
    probability = np.ones(len(SEPARATIONS))
    minimum = np.full(len(SEPARATIONS), np.inf)
    for ref, a, b in zip(target.orbitals, first.orbitals, second.orbitals, strict=True):
        ref_k, a_k, b_k = (axis_fourier(orbitals, axis) for orbitals in (ref, a, b))
        overlap = np.concatenate((
            translated_overlap(ref_k, a_k, momentum, amount1),
            translated_overlap(ref_k, b_k, momentum, amount2),
        ), axis=-1)
        cross = translated_overlap(a_k, b_k, momentum, SEPARATIONS)
        gram = np.repeat(np.eye(len(ref), dtype=np.complex128)[None, :, :], len(SEPARATIONS), axis=0)
        gram[:, :len(a), len(a):] = cross
        gram[:, len(a):, :len(a)] = cross.conj().swapaxes(1, 2)
        eigenvalues = np.linalg.eigvalsh(gram)
        smallest = eigenvalues[:, 0]
        minimum = np.minimum(minimum, smallest)
        usable = smallest > MIN_GRAM_EIGENVALUE
        _, log_amplitude = np.linalg.slogdet(overlap[usable])
        log_norm = np.log(eigenvalues[usable]).sum(axis=1)
        probability[usable] *= np.exp(2 * log_amplitude - log_norm)
        probability[~usable] = np.nan
    if np.any(probability > 1.0 + 1e-8):
        raise ValueError("normalized squared overlap exceeds one")
    return np.minimum(probability, 1.0), minimum


def explicit_template(target, first, second, axis, separation):
    """Cross-check the determinant formula with translated spinors and QR."""
    da, db = fragment_shifts(first, second, separation)
    spacing = target.header.spacing_fm[axis]
    occupied = []
    probability = 1.0
    for ref, a, b in zip(target.orbitals, first.orbitals, second.orbitals, strict=True):
        fragments = np.concatenate((translate(a, axis, da, spacing), translate(b, axis, db, spacing)))
        basis, _ = np.linalg.qr(fragments.reshape(len(ref), -1).T, mode="reduced")
        overlap = ref.reshape(len(ref), -1).conj() @ basis
        probability *= float(abs(np.linalg.det(overlap)) ** 2)
        occupied.append(basis.T.reshape(ref.shape))
    return probability, orbital_density(occupied, target.header.dv)


def peak_on_curve(probability, eligible=None):
    indices = np.flatnonzero(np.isfinite(probability) & (SEPARATIONS >= 0))
    if eligible is not None:
        indices = indices[eligible[indices]]
    index = indices[np.argmax(probability[indices])]
    return {"separation_fm": float(SEPARATIONS[index]), "squared_overlap": float(probability[index])}


def compare(target, first, second):
    if target.mass != first.mass + second.mass:
        raise ValueError("target and fragment masses differ")
    curves = {}
    summary = {}
    for axis, label in enumerate(AXES):
        probability, minimum = scan_axis(target, first, second, axis)
        peak = peak_on_curve(probability)
        wide_peak = peak_on_curve(probability, SEPARATIONS >= 4)
        matched, _ = explicit_template(target, first, second, axis, peak["separation_fm"])
        at_four = float(probability[np.argmin(np.abs(SEPARATIONS - 4.0))])
        checked_four, _ = explicit_template(target, first, second, axis, 4.0)
        error = max(abs(matched - peak["squared_overlap"]), abs(checked_four - at_four))
        if error > 1e-8:
            raise ValueError(f"{label}: Fourier-kernel and real-space QR results disagree by {error:g}")
        curves[label] = probability, minimum
        summary[label] = {
            "peak": peak,
            "peak_at_or_above_4_fm": wide_peak,
            "squared_overlap_at_4_fm": at_four,
            "squared_overlap_at_zero": float(probability[len(SEPARATIONS) // 2])
            if np.isfinite(probability[len(SEPARATIONS) // 2]) else None,
            "max_abs_sign_reversal_difference": float(np.nanmax(np.abs(probability - probability[::-1]))),
            "max_abs_qr_crosscheck_error": error,
        }
    return curves, summary


def density_section(grid, rho, axis, distance):
    x, z = np.meshgrid(distance, distance)
    transverse = next(j for j in range(3) if j != axis)
    coords = np.zeros((*x.shape, 3))
    coords[..., transverse] = x
    coords[..., axis] = z
    return RegularGridInterpolator(grid, rho)(coords)


def make_figure(target, carbon, alpha, curves, summaries, output):
    fig = plt.figure(figsize=(11.5, 7.2), facecolor="white")
    layout = fig.add_gridspec(
        2, 6, height_ratios=(1.0, 1.05), top=0.82, bottom=0.10, left=0.09, right=0.91,
        wspace=0.70, hspace=0.63,
    )
    fig.text(0.09, 0.945, "How closely does ¹⁶O resemble ¹²C + α?", fontsize=23, color="#171c25")
    fig.text(0.09, 0.90, "Static SLy5  ·  Antisymmetrized fragment determinants  ·  0.6 fm mesh",
             fontsize=10, color="#465262")
    panels = (("16o_12c_symmetric_seed", "¹⁶O vs ¹²C + α"),
              ("8be_two_alpha", "⁸Be vs α + α"))
    for index, (key, title) in enumerate(panels):
        ax = fig.add_subplot(layout[0, 3 * index:3 * index + 3])
        eligible = SEPARATIONS >= 0
        for axis, color in zip(AXES, AXIS_COLORS):
            ax.plot(SEPARATIONS[eligible], curves[key][axis][0][eligible], color=color,
                    label=f"Along {axis}", linewidth=1.65, alpha=0.8)
        if index == 0:
            alternate = np.maximum.reduce([v[0] for v in curves["16o_12c_oblate_seed"].values()])
            ax.plot(SEPARATIONS[eligible], alternate[eligible], linestyle="--", color="#252d38",
                    label="Oblate seed · axis maximum", linewidth=1.05)
        leading_axis, leading = max(
            ((axis, row["peak"]) for axis, row in summaries[key].items()),
            key=lambda pair: pair[1]["squared_overlap"],
        )
        peak_x, peak_y = leading["separation_fm"], leading["squared_overlap"]
        tint = AXIS_COLORS[AXES.index(leading_axis)]
        ax.scatter(peak_x, peak_y, color=tint, s=20, zorder=5)
        ax.annotate(f"{peak_y:.3f} at {peak_x:.1f} fm", (peak_x, peak_y),
                    xytext=(5, 9), textcoords="offset points", fontsize=8, color="#465262")
        ax.axvline(4, color="#b2beca", linewidth=0.9, linestyle=":")
        ax.set(xlim=(0, 8), ylim=(0, 1.04), xlabel="Fragment separation (fm)")
        ax.set_title(title, fontsize=12, loc="left")
        if index == 0:
            ax.set_ylabel("Squared overlap")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e6e9", linewidth=0.6)
        ax.set_axisbelow(True)

    key = "16o_12c_symmetric_seed"
    direction, peak = max(
        ((axis, item["peak"]) for axis, item in summaries[key].items()),
        key=lambda pair: pair[1]["squared_overlap"],
    )
    axis = AXES.index(direction)
    _, compact = explicit_template(target, carbon, alpha, axis, peak["separation_fm"])
    _, separated = explicit_template(target, carbon, alpha, axis, 4.0)
    distance = np.linspace(-6.0, 6.0, 241)
    fields = (
        ("Self-consistent ¹⁶O", orbital_density(target.orbitals, target.header.dv)),
        (f"Best template · {peak['separation_fm']:.1f} fm", compact),
        ("Template · 4.0 fm", separated),
    )
    contour_step = 0.02
    upper_density = contour_step * np.ceil(max(rho.max() for _, rho in fields) / contour_step)
    for column, (title, rho) in enumerate(fields):
        ax = fig.add_subplot(layout[1, 2 * column:2 * column + 2])
        data = density_section(target.header.axes, rho, axis, distance)
        image = ax.imshow(data, cmap=DENSITY_CMAP, vmin=0, vmax=upper_density,
                          origin="lower", extent=(-6, 6, -6, 6))
        ax.contour(distance, distance, data, levels=np.arange(contour_step, upper_density, contour_step),
                   colors="white", alpha=0.44, linewidths=0.43)
        ax.set(title=title, xlabel="Transverse (fm)", xticks=(-4, 0, 4), yticks=(-4, 0, 4))
        if column == 0:
            ax.set_ylabel(f"Along {direction} (fm)")
        else:
            ax.tick_params(labelleft=False)
    bar = fig.colorbar(image, cax=fig.add_axes([0.90, 0.13, 0.010, 0.22]),
                       ticks=np.arange(0, upper_density + 1e-12, 0.05))
    bar.ax.set_title("ρ (fm⁻³)", fontsize=8, pad=6, loc="left")
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_visible(False)
    fig.savefig(output, dpi=185)
    plt.close(fig)


def run_scan(static, fragments, results):
    states = {
        "16o": load_state(static / "16o", 8),
        "8be": load_state(static / "8be", 4),
        "4he": load_state(fragments / "4he", 2),
        "12c": load_state(fragments / "12c", 6),
        "12c-oblate": load_state(fragments / "12c-oblate", 6),
    }
    oxygen, beryllium, alpha, carbon, carbon_oblate = states.values()
    for name, state in states.items():
        # Allow roundoff from the CPU and CUDA-linked builds when constructing
        # otherwise identical Cartesian coordinates.
        grid = state.header
        reference = oxygen.header
        if grid.shape != reference.shape or not np.isclose(grid.dv, reference.dv, rtol=0, atol=1e-12) or any(
            not np.allclose(a, b, rtol=0, atol=1e-12)
            for a, b in zip(grid.axes, reference.axes, strict=True)
        ):
            raise ValueError(f"{name}: mesh differs from the oxygen-16 reference")
    pairs = {
        "16o_12c_symmetric_seed": (oxygen, carbon, alpha),
        "16o_12c_oblate_seed": (oxygen, carbon_oblate, alpha),
        "8be_two_alpha": (beryllium, alpha, alpha),
    }
    curves, summaries = {}, {}
    for key, triple in pairs.items():
        curves[key], summaries[key] = compare(*triple)
    core_fidelity = 1.0
    for a, b in zip(carbon.orbitals, carbon_oblate.orbitals, strict=True):
        overlap = a.reshape(len(a), -1).conj() @ b.reshape(len(b), -1).T
        core_fidelity *= float(abs(np.linalg.det(overlap)) ** 2)
    if core_fidelity > 1.0 + 1e-8:
        raise ValueError("carbon reference squared overlap exceeds one")
    results.mkdir(parents=True, exist_ok=True)
    make_figure(oxygen, carbon, alpha, curves, summaries, results / "cluster-overlap.png")
    with (results / "cluster-overlap.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("comparison", "axis", "signed_separation_fm", "squared_overlap", "min_gram_eigenvalue"))
        for key, axes in curves.items():
            for axis, (probability, minimum) in axes.items():
                writer.writerows((key, axis, f"{d:.1f}", f"{p:.12g}" if np.isfinite(p) else "", f"{g:.12g}")
                                 for d, p, g in zip(SEPARATIONS, probability, minimum, strict=True))
    (results / "cluster-overlap.json").write_text(json.dumps({
        "functional": oxygen.header.force,
        "grid": oxygen.header.shape,
        "spacing_fm": oxygen.header.spacing_fm,
        "fragment_executable_sha256": dict(zip(
            ("helium", "carbon"),
            [line.split()[0] for line in (fragments / "executable-sha256.txt").read_text().splitlines()],
            strict=True,
        )),
        "minimum_accepted_gram_eigenvalue": MIN_GRAM_EIGENVALUE,
        "squared_overlap_between_converged_carbon_seeds": min(core_fidelity, 1.0),
        "input_states": {name: state.diagnostics for name, state in states.items()},
        "comparisons": summaries,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", type=Path, default=PROJECT / "runs" / "static-study")
    parser.add_argument("--fragments", type=Path, default=PROJECT / "runs" / "overlap-adaptive")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    args = parser.parse_args()
    run_scan(args.static, args.fragments, args.results)


if __name__ == "__main__":
    main()
