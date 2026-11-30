"""Plot the converged static study and measure density lobes on the native mesh."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label

from cloud import BACKGROUND, DENSITY_CMAP, PROJECT, TEXT, VOLUME_BACKGROUND, density_figure
from sky3d_response.density import DensitySnapshot
from static_density import read_static_checkpoint, write_static_tdd


CASES = {"8be": "⁸Be", "16o": "¹⁶O", "20ne": "²⁰Ne", "8be-fine": "⁸Be · fine mesh"}
LINE_COLOR = {"8be": "#943a16", "16o": "#1e7374", "20ne": "#49407d", "8be-fine": "#943a16"}
CUTOFFS = np.round(np.arange(0.020, 0.161, 0.002), 3)
MIN_COMPONENT_MASS = 0.1
DISPLAY_MIN = 0.01
DISPLAY_MAX = 0.18
HALF_WIDTH = 6


@dataclass
class StudyCase:
    snapshot: DensitySnapshot
    center: np.ndarray
    rotation: np.ndarray
    distance: np.ndarray
    profile: np.ndarray
    summary: dict


def intrinsic_density(snapshot):
    axes = (snapshot.x_fm, snapshot.y_fm, snapshot.z_fm)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = snapshot.density_fm3.ravel()
    center = np.average(grid, axis=0, weights=weights)
    relative = grid - center
    moments, rotation = np.linalg.eigh((relative.T * weights) @ relative / weights.sum())
    if moments[-1] < 1.001 * moments[0]:
        rotation = np.eye(3)
    for direction in rotation.T:
        direction *= np.sign(direction[np.argmax(np.abs(direction))])
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1

    distance = np.linspace(-HALF_WIDTH, HALF_WIDTH, 241)
    line = center + np.outer(distance, rotation[:, 2])
    profile = RegularGridInterpolator(axes, snapshot.density_fm3)(line)
    props = {
        "center_xyz_fm": center.tolist(),
        "major_axis_xyz": rotation[:, 2].tolist(),
        "principal_rms_fm": np.sqrt(moments).tolist(),
    }
    return props, center, rotation, distance, profile


def superlevel_sweep(snapshot):
    rho = snapshot.density_fm3
    sweep = []
    for cutoff in CUTOFFS:
        groups, _ = label(rho >= cutoff)  # Default connectivity uses shared cell faces.
        masses = np.bincount(groups.ravel(), weights=rho.ravel())[1:] * snapshot.cell_volume_fm3
        sweep.append({
            "cutoff_fm-3": cutoff,
            "component_integrals": sorted(masses[masses >= MIN_COMPONENT_MASS], reverse=True),
        })
    return sweep


def measure(snapshot):
    props, center, rotation, distance, profile = intrinsic_density(snapshot)
    rho = snapshot.density_fm3
    middle = len(profile) // 2
    left_peak = int(np.argmax(profile[:middle + 1]))
    right_peak = middle + int(np.argmax(profile[middle:]))
    summary = {
        **props,
        "grid": list(rho.shape),
        "spacing_fm": list(snapshot.spacing_fm),
        "converged_iteration": snapshot.iteration,
        "particle_number": float(rho.sum() * snapshot.cell_volume_fm3),
        "max_density_fm-3": float(rho.max()),
        "axis_center_density_fm-3": profile[middle],
        "axis_side_peak_densities_fm-3": profile[[left_peak, right_peak]].tolist(),
        "axis_side_peak_positions_fm": distance[[left_peak, right_peak]].tolist(),
        "superlevel_sweep": superlevel_sweep(snapshot),
    }
    return StudyCase(snapshot, center, rotation, distance, profile, summary)


def density_interpolator(snapshot):
    return RegularGridInterpolator(
        (snapshot.x_fm, snapshot.y_fm, snapshot.z_fm),
        snapshot.density_fm3, bounds_error=False, fill_value=0.0,
    )


def volume_projection(interpolate, center, rotation, grid):
    """Composite interpolated density front-to-back along orthographic rays."""
    azimuth, elevation = np.deg2rad([19, 12])
    right = np.array([np.cos(azimuth), np.sin(azimuth), 0])
    forward = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
    vertical = np.array([0, 0, 1])
    up = np.cos(elevation) * vertical - np.sin(elevation) * forward
    ray = np.cos(elevation) * forward + np.sin(elevation) * vertical
    h, v = np.meshgrid(grid, grid)
    origins = center + h[..., None] * (rotation @ right) + v[..., None] * (rotation @ up)
    direction = rotation @ ray
    rgb = np.zeros(h.shape + (3,))
    transmittance = np.ones(h.shape)
    step = 0.12  # fm, finer than the native mesh for compositing.
    # Cover the simulation mesh along each ray, including material outside the image plane.
    corners = np.array(np.meshgrid(*[(axis[0], axis[-1]) for axis in interpolate.grid]))
    depths = (corners.reshape(3, -1).T - center) @ direction
    for depth in np.arange(depths.min() + step / 2, depths.max(), step):
        rho = interpolate(origins + depth * direction)
        opacity = -np.expm1(-step * 1.10 * (
            np.clip((rho - DISPLAY_MIN) / (DISPLAY_MAX - DISPLAY_MIN), 0, 1) ** 1.45
        ))
        rgb += (transmittance * opacity)[..., None] * DENSITY_CMAP(rho / DISPLAY_MAX)[..., :3]
        transmittance *= 1 - opacity
    return np.clip(rgb + transmittance[..., None] * to_rgb(VOLUME_BACKGROUND), 0, 1)


def comparison_figure(data, path):
    fig = plt.figure(figsize=(11.5, 10.1), facecolor=BACKGROUND)
    layout = fig.add_gridspec(
        4, 6, height_ratios=(1, 1, 0.10, 0.83), left=0.105, right=0.89,
        top=0.855, bottom=0.095, hspace=0.30, wspace=0.68,
    )
    norm = Normalize(0, DISPLAY_MAX)
    fig.text(0.105, 0.951, "Static nuclear density", color=TEXT, size=28, weight="medium")
    fig.text(
        0.105, 0.917, "Sky3D Hartree–Fock  ·  SLy5  ·  Total neutron + proton density",
        color="#465262", size=11,
    )
    fig.text(0.052, 0.75, "3D volume", rotation=90, va="center", color="#465262", size=10)
    fig.text(0.052, 0.51, "Central slice", rotation=90, va="center", color="#465262", size=10)
    extent = (-5, 5, -5, 5)
    pixels = 240
    grid = np.linspace(-5 + 5 / pixels, 5 - 5 / pixels, pixels)
    transverse, longitudinal = np.meshgrid(grid, grid)
    for column, key in enumerate(("8be", "16o", "20ne")):
        case = data[key]
        cols = slice(2 * column, 2 * column + 2)
        interpolate = density_interpolator(case.snapshot)
        volume = fig.add_subplot(layout[0, cols])
        volume.imshow(volume_projection(interpolate, case.center, case.rotation, grid),
                      extent=extent, origin="lower")
        volume.set_title(CASES[key], color=TEXT, size=16, pad=9)
        volume.set_axis_off()
        if column == 0:
            volume.plot([-4.1, -2.1], [-3.9, -3.9], color="white", linewidth=1.1)
            volume.text(-3.1, -4.2, "2 fm", ha="center", va="top", color="white", size=8)

        point = (case.center + transverse[..., None] * case.rotation[:, 0]
                 + longitudinal[..., None] * case.rotation[:, 2])
        density = interpolate(point)
        section = fig.add_subplot(layout[1, cols])
        section.imshow(density, extent=extent, origin="lower", cmap=DENSITY_CMAP, norm=norm)
        section.contour(grid, grid, density, levels=np.arange(0.02, DISPLAY_MAX, 0.02),
                        colors="white", linewidths=0.42, alpha=0.56)
        section.set(xlabel="Transverse (fm)", xticks=(-4, -2, 0, 2, 4), yticks=(-4, -2, 0, 2, 4))
        if column == 0:
            section.set_ylabel("Along principal axis (fm)")
        else:
            section.tick_params(labelleft=False)
        section.tick_params(colors="#465262", labelsize=8, length=3)
        for spine in section.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=DENSITY_CMAP),
                       cax=fig.add_axes([0.884, 0.425, 0.012, 0.188]),
                       ticks=np.arange(0, DISPLAY_MAX + 0.001, 0.03), format="%.2f")
    bar.set_label("ρ (fm⁻³)", color=TEXT, size=9)
    bar.ax.tick_params(colors="#465262", labelsize=8, length=2)
    bar.outline.set_visible(False)

    axial = fig.add_subplot(layout[3, :3])
    components = fig.add_subplot(layout[3, 3:])
    for axis in (axial, components):
        axis.set_facecolor(BACKGROUND)
        axis.tick_params(colors="#465262", labelsize=8, length=3)
        axis.grid(axis="y", color="#e1e5ea", linewidth=0.65)
        axis.set_axisbelow(True)
        for edge in ("top", "right"):
            axis.spines[edge].set_visible(False)
        for edge in ("left", "bottom"):
            axis.spines[edge].set_color("#adb7c2")
    for key in data:
        case = data[key]
        axial.plot(
            case.distance, case.profile, color=LINE_COLOR[key], label=CASES[key], linewidth=1.55,
            linestyle="--" if key == "8be-fine" else "-",
        )
    axial.set(xlim=(-5.1, 5.1), ylim=(0, 0.17))
    axial.set_title("Axial density profile", color=TEXT, loc="left", pad=10)
    axial.set_xlabel("Distance from density center (fm)", color=TEXT)
    axial.set_ylabel("ρ (fm⁻³)", color=TEXT)
    axial.legend(frameon=False, labelcolor=TEXT, fontsize=8, ncols=2, loc="lower center")

    for key, linestyle in (("8be", "-"), ("8be-fine", "--")):
        if key not in data:
            continue
        sweep = data[key].summary["superlevel_sweep"]
        components.step(
            [row["cutoff_fm-3"] for row in sweep],
            [len(row["component_integrals"]) for row in sweep],
            where="post", color=LINE_COLOR[key], label=CASES[key],
            linewidth=1.9, linestyle=linestyle,
        )
    components.set(xlim=(0.102, 0.147), ylim=(-0.12, 2.36), yticks=(0, 1, 2))
    components.set_title("⁸Be · Density connectivity", color=TEXT, loc="left", pad=10)
    components.set_xlabel("Density cutoff (fm⁻³)", color=TEXT)
    components.set_ylabel("Connected regions", color=TEXT)
    components.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="lower left")
    fig.text(0.89, 0.031, "Regions counted if ∫ρ d³r ≥ 0.1", color="#465262", size=8, ha="right")
    fig.savefig(path, dpi=180, facecolor=BACKGROUND)
    plt.close(fig)


def study(runs, output, results):
    output.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    data = {}
    summaries = {}
    for key, name in CASES.items():
        case = runs / key
        checkpoint = case / "state.tdhf"
        snapshot = read_static_checkpoint(checkpoint)
        log = (case / "sky3d.log").read_text()
        if f"Static convergence criterion met at iteration {snapshot.iteration}." not in log:
            raise ValueError(f"{case}: checkpoint iteration lacks a convergence record")
        measured = measure(snapshot)
        summary = measured.summary
        summary["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
        convergence = re.search(r"Final pre-gradient fluctuations \(MeV\): h\*\*2=\s*([^,]+)", log)
        if convergence:
            summary["final_h2_fluctuation_mev"] = float(convergence[1])
        summaries[key] = summary
        data[key] = measured
        write_static_tdd(output / f"{key}.tdd", snapshot)
        split_cutoffs = [
            row["cutoff_fm-3"] for row in summary["superlevel_sweep"]
            if len(row["component_integrals"]) == 2
        ]
        display_cutoffs = {0.04, 0.08, 0.12}
        if split_cutoffs:
            display_cutoffs.update((min(split_cutoffs), max(split_cutoffs)))
        figure = density_figure(
            [snapshot], title=f"{name} · Static Hartree–Fock", cutoff=DISPLAY_MIN,
            density_scale=DISPLAY_MAX, diameter=10, half_width=HALF_WIDTH,
            other_cutoffs=display_cutoffs,
        )
        figure.write_html(
            output / f"{key}.html", include_plotlyjs=True,
            config=dict(displaylogo=False, responsive=True, scrollZoom=True),
        )
    comparison_figure(data, results / "static-density.png")
    (results / "static-density.json").write_text(
        json.dumps({
            "model": "Static Sky3D HF, SLy5, Coulomb on, no pairing",
            "minimum_component_integral": MIN_COMPONENT_MASS,
            "connectivity": "6 neighbors sharing voxel faces",
            "cases": summaries,
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PROJECT / "runs" / "static-study")
    parser.add_argument("--output", type=Path, default=PROJECT / "output")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    args = parser.parse_args()
    study(args.runs, args.output, args.results)


if __name__ == "__main__":
    main()
