"""Plot the converged static study and measure density lobes on the native mesh."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label

from cloud import BACKGROUND, COLORS, PROJECT, TEXT, density_figure
from static_density import read_static_checkpoint, write_static_tdd


CASES = {"8be": "⁸Be", "16o": "¹⁶O", "20ne": "²⁰Ne", "8be-fine": "⁸Be · fine mesh"}
LINE_COLOR = {"8be": "#f7cc85", "16o": "#52c5cd", "20ne": "#aeb5f2", "8be-fine": "#f7cc85"}
CUTOFFS = np.round(np.arange(0.020, 0.161, 0.002), 3)
MIN_COMPONENT_MASS = 0.1
DISPLAY_MIN = 0.01
DISPLAY_MAX = 0.16
HALF_WIDTH = 6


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
    return props, relative @ rotation, distance, profile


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
    props, intrinsic_xyz, distance, profile = intrinsic_density(snapshot)
    rho = snapshot.density_fm3
    middle = len(profile) // 2
    left_peak = int(np.argmax(profile[:middle + 1]))
    right_peak = middle + int(np.argmax(profile[middle:]))
    return {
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
    }, intrinsic_xyz, distance, profile


def comparison_figure(data, path):
    fig = plt.figure(figsize=(13.2, 8.4), facecolor=BACKGROUND)
    layout = fig.add_gridspec(
        2, 6, height_ratios=(1.55, 1), left=0.08, right=0.91,
        top=0.84, bottom=0.10, hspace=0.50, wspace=0.65,
    )
    cmap = LinearSegmentedColormap.from_list("density", [tuple(color) for color in COLORS])
    norm = Normalize(0, DISPLAY_MAX)
    fig.text(0.08, 0.94, "Static Hartree–Fock density", color=TEXT, size=25, weight="medium")
    fig.text(
        0.08, 0.90, "SLy5 · Total neutron + proton density · Dot diameter ∝ ρ",
        color="#a9b9cd", size=11,
    )
    for column, key in enumerate(("8be", "16o", "20ne")):
        snapshot, xyz, _, _, _ = data[key]
        rho = snapshot.density_fm3.ravel()
        visible = rho >= DISPLAY_MIN
        ax = fig.add_subplot(layout[0, 2 * column:2 * column + 2], projection="3d")
        ax.set_facecolor(BACKGROUND)
        ax.set_title(CASES[key], color=TEXT, size=17, pad=2)
        dots = ax.scatter(
            *xyz[visible].T, c=rho[visible], cmap=cmap, norm=norm,
            s=(5.5 * rho[visible] / DISPLAY_MAX) ** 2, linewidths=0,
            depthshade=False, alpha=0.78,
        )
        ax.set(
            xlim=(-HALF_WIDTH, HALF_WIDTH), ylim=(-HALF_WIDTH, HALF_WIDTH),
            zlim=(-HALF_WIDTH, HALF_WIDTH), box_aspect=(1, 1, 1),
            xticks=(-4, 0, 4), yticks=(-4, 0, 4), zticks=(-4, 0, 4),
        )
        ax.set_proj_type("ortho")
        ax.view_init(elev=14, azim=-70)
        ax.tick_params(colors="#8fa3bd", labelsize=8, pad=-1)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color("#152238")
        ax.grid(False)
        ax.set_zlabel("fm", color="#8fa3bd", labelpad=-2)
    bar = fig.colorbar(dots, cax=fig.add_axes([0.927, 0.52, 0.012, 0.24]))
    bar.set_label("ρ (fm⁻³)", color=TEXT)
    bar.ax.tick_params(colors="#a9b9cd")
    bar.outline.set_visible(False)

    axial = fig.add_subplot(layout[1, :3])
    components = fig.add_subplot(layout[1, 3:])
    for axis in (axial, components):
        axis.set_facecolor(BACKGROUND)
        axis.tick_params(colors="#a9b9cd", labelsize=9)
        axis.grid(axis="y", color="#2a3a52", linewidth=0.6)
        for spine in axis.spines.values():
            spine.set_color("#425671")
    for key in data:
        _, _, distance, density, _ = data[key]
        axial.plot(
            distance, density, color=LINE_COLOR[key], label=CASES[key], linewidth=1.8,
            linestyle="--" if key == "8be-fine" else "-",
        )
    axial.set(xlim=(-5.1, 5.1), ylim=(0, 0.17))
    axial.set_title("Density along the longest principal axis", color=TEXT, loc="left", pad=10)
    axial.set_xlabel("Distance from density center (fm)", color=TEXT)
    axial.set_ylabel("ρ (fm⁻³)", color=TEXT)
    axial.legend(frameon=False, labelcolor=TEXT, fontsize=8, ncols=2, loc="lower center")

    for key, linestyle in (("8be", "-"), ("8be-fine", "--")):
        if key not in data:
            continue
        sweep = data[key][-1]["superlevel_sweep"]
        components.step(
            [row["cutoff_fm-3"] for row in sweep],
            [len(row["component_integrals"]) for row in sweep],
            where="post", color=LINE_COLOR[key], label=CASES[key],
            linewidth=1.9, linestyle=linestyle,
        )
    components.set(xlim=(0.102, 0.147), ylim=(-0.12, 2.36), yticks=(0, 1, 2))
    components.set_title("⁸Be regions above the density cutoff", color=TEXT, loc="left", pad=10)
    components.set_xlabel("Density cutoff (fm⁻³)", color=TEXT)
    components.set_ylabel("Connected regions", color=TEXT)
    components.legend(frameon=False, labelcolor=TEXT, fontsize=8, loc="lower left")
    fig.text(0.91, 0.03, "Regions counted if ∫ρ d³r ≥ 0.1", color="#a9b9cd", size=9, ha="right")
    fig.savefig(path, dpi=155, facecolor=BACKGROUND)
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
        summary, xyz, distance, profile = measure(snapshot)
        summary["checkpoint_sha256"] = sha256(checkpoint.read_bytes()).hexdigest()
        convergence = re.search(r"Final pre-gradient fluctuations \(MeV\): h\*\*2=\s*([^,]+)", log)
        if convergence:
            summary["final_h2_fluctuation_mev"] = float(convergence[1])
        summaries[key] = summary
        data[key] = snapshot, xyz, distance, profile, summary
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
