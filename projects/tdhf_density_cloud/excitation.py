"""Analyze the finite-time isoscalar density response of the oxygen-16 pilot."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, to_hex
import numpy as np
import plotly.graph_objects as go
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import find_peaks

from cloud import PROJECT, read_tdd_density
from sky3d_response.analysis import analyze_signal
from sky3d_response.constants import HBARC_MEV_FM
from sky3d_response.models import ChannelSpec, Spectrum, WindowSpec


AMPLITUDE = 0.002
FINAL_TIME = 800
SAMPLE_INTERVAL = 2.0
TIME = np.arange(0, FINAL_TIME + SAMPLE_INTERVAL, SAMPLE_INTERVAL)
CHANNELS = {"is0": (0, 6.05, "Isoscalar monopole"), "is2": (2, 6.92, "Isoscalar quadrupole")}
WINDOW = WindowSpec(name="causal cosine squared", kind="cosine", power=2)
COLOR = {"is0": "#aa3c2c", "is2": "#255ca0"}
SIGNED_CMAP = matplotlib.colormaps["RdBu_r"]


@dataclass
class ChannelResult:
    label: str
    target: float
    dominant: float
    spectrum: Spectrum
    alternative: Spectrum
    positive_only: Spectrum | None
    target_field: np.ndarray
    dominant_field: np.ndarray
    diagnostics: dict


def load_trajectory(directory, grid):
    files = sorted(directory.glob("*.tdd"))
    if len(files) != len(TIME):
        raise ValueError(f"{directory}: expected {len(TIME)} frames, found {len(files)}")
    values = np.empty((len(files), *grid.density_fm3.shape))
    for index, (path, time) in enumerate(zip(files, TIME)):
        sample = read_tdd_density(path)
        if abs(sample.time_fm_c - time) > 1e-8 or sample.iteration != index * 10:
            raise ValueError(f"{path}: unexpected iteration/time")
        if sample.cell_volume_fm3 != grid.cell_volume_fm3 or any(
            not np.array_equal(getattr(sample, axis), getattr(grid, axis))
            for axis in ("x_fm", "y_fm", "z_fm")
        ):
            raise ValueError(f"{path}: mesh differs from the control")
        if not np.isfinite(sample.density_fm3).all():
            raise ValueError(f"{path}: non-finite density")
        values[index] = sample.density_fm3
    return values


def operator(grid, multipole):
    x, y, z = np.ix_(grid.x_fm, grid.y_fm, grid.z_fm)
    # Sky3D multiplies the kick by sqrt(2L+1). Its L=0 radial factor is r².
    if multipole == 0:
        return (x*x + y*y + z*z) / np.sqrt(4*np.pi)
    return 5 * (2*z*z - x*x - y*y) / np.sqrt(16*np.pi)


def integral_over_space(values, grid, weight=1.0):
    if np.isscalar(weight):
        return values.sum(axis=(1, 2, 3)) * grid.cell_volume_fm3 * weight
    return np.einsum("tijk,ijk->t", values, weight) * grid.cell_volume_fm3


def invariants(directory, values, grid):
    energy = np.loadtxt(directory / "energies.res", usecols=(0, 3))
    if energy.shape != (len(TIME), 2) or not np.allclose(energy[:, 0], TIME) or not np.isfinite(energy).all():
        raise ValueError(f"{directory}: invalid energy history")
    number = integral_over_space(values, grid)
    return {
        "initial_energy_mev": energy[0, 1],
        "max_abs_energy_drift_mev": float(np.max(np.abs(energy[:, 1] - energy[0, 1]))),
        "max_abs_particle_number_error": float(np.max(np.abs(number - 16))),
    }


def sine_weights(spectrum, energy):
    # Im[exp(-iEt/hbar)] with Sky3D's exp(-i*eta*F) kick.
    weights = -np.sin(energy * spectrum.time_fm_c / HBARC_MEV_FM) * spectrum.window_values
    return weights * spectrum.sample_dt_fm_c / (np.pi * spectrum.boost_amplitude * HBARC_MEV_FM)


def analyze_channel(directory, control, grid, name, opposite_directory=None):
    multipole, target, label = CHANNELS[name]
    values = load_trajectory(directory, grid)
    diagnostics = invariants(directory, values, grid)
    field = operator(grid, multipole)
    control_moment = integral_over_space(control, grid, field)
    positive_moment = integral_over_space(values, grid, field)
    channel = ChannelSpec(name, directory / "000000.tdd", 0, multipole, strength_units="fm⁴/MeV")
    positive_only = None
    if opposite_directory is None:
        moment = positive_moment - control_moment
        values -= control
        diagnostics["response_estimator"] = "positive kick minus control"
    else:
        opposite = load_trajectory(opposite_directory, grid)
        opposite_moment = integral_over_space(opposite, grid, field)
        moment = (positive_moment - opposite_moment) * 0.5
        even_moment = (positive_moment + opposite_moment) * 0.5 - control_moment
        positive_only = analyze_signal(
            TIME, positive_moment, channel, WINDOW, boost_amplitude=AMPLITUDE,
            reference_signal=control_moment,
        )
        low_bins = (positive_only.energy_mev >= 4) & (positive_only.energy_mev <= 10)
        positive_peak = positive_only.energy_mev[low_bins][np.argmax(positive_only.signed_strength[low_bins])]
        low_weights = sine_weights(positive_only, positive_peak)
        diagnostics["response_estimator"] = "half difference of opposite kicks"
        diagnostics["opposite_kick"] = invariants(opposite_directory, opposite, grid)
        diagnostics["opposite_kick_comparison"] = {
            "positive_kick_4_to_10_mev_peak_mev": positive_peak,
            "positive_kick_strength_at_peak_fm4_per_mev": float(low_weights @ positive_only.delta_signal),
            "odd_strength_at_same_energy_fm4_per_mev": float(low_weights @ (moment - moment[0])),
            "even_strength_at_same_energy_fm4_per_mev": float(low_weights @ (even_moment - even_moment[0])),
            "even_to_odd_moment_rms_ratio": float(np.linalg.norm(even_moment - even_moment[0])
                                                  / np.linalg.norm(moment - moment[0])),
        }
        values -= opposite
        values *= 0.5
        del opposite

    spectrum = analyze_signal(
        TIME, moment, channel, WINDOW, boost_amplitude=AMPLITUDE,
    )
    energy, strength = spectrum.energy_mev, spectrum.signed_strength
    in_band = np.flatnonzero((energy >= 12) & (energy <= 40))
    peak_index = in_band[np.argmax(strength[in_band])]
    dominant = float(energy[peak_index])
    peaks, _ = find_peaks(strength)
    low_peaks = peaks[(energy[peaks] >= 4) & (energy[peaks] <= 10)]
    target_weights = sine_weights(spectrum, target)
    strength_at_target = float(target_weights @ spectrum.delta_signal)
    diagnostics.update({
        "kick_amplitude_fm-2": AMPLITUDE,
        "benchmark_energy_mev": target,
        "dominant_energy_mev_in_12_to_40_mev": dominant,
        "dominant_strength_fm4_per_mev": strength[peak_index],
        "strength_at_target_fm4_per_mev": strength_at_target,
        "low_energy_local_maxima": [
            {"energy_mev": float(energy[i]), "strength_relative_to_dominant": strength[i] / strength[peak_index]}
            for i in low_peaks
        ],
        "control_moment_excursion_fm2": float(np.max(np.abs(control_moment - control_moment[0]))),
        "response_moment_excursion_fm2": float(np.max(np.abs(spectrum.delta_signal))),
    })
    alternative = analyze_signal(
        TIME, moment, channel, WindowSpec(name="causal cosine fourth power", kind="cosine", power=4),
        boost_amplitude=AMPLITUDE,
    )
    diagnostics["cosine_fourth_power_check"] = {
        "strength_at_target_fm4_per_mev": float(sine_weights(alternative, target) @ alternative.delta_signal),
        "strongest_12_to_40_mev_fm4_per_mev": float(np.max(alternative.signed_strength[in_band])),
    }

    values -= values[0].copy()
    target_field = np.tensordot(target_weights, values, axes=1)
    dominant_field = np.tensordot(sine_weights(spectrum, dominant), values, axes=1)
    observed_strength = np.sum(dominant_field * field) * grid.cell_volume_fm3
    target_strength = np.sum(target_field * field) * grid.cell_volume_fm3
    if not (
        np.isclose(observed_strength, strength[peak_index], rtol=1e-7, atol=1e-10)
        and np.isclose(target_strength, strength_at_target, rtol=1e-7, atol=1e-10)
    ):
        raise ValueError(f"{name}: the space-integrated response disagrees with the spectrum")
    diagnostics.update({
        "target_field_peak_abs_fm-1_mev-1": float(np.max(np.abs(target_field))),
        "dominant_field_peak_abs_fm-1_mev-1": float(np.max(np.abs(dominant_field))),
        "dominant_strength_from_field_fm4_per_mev": observed_strength,
    })
    return ChannelResult(label, target, dominant, spectrum, alternative, positive_only,
                         target_field, dominant_field, diagnostics)


def signed_slice(grid, values, distance):
    x, z = np.meshgrid(distance, distance)
    interpolate = RegularGridInterpolator((grid.x_fm, grid.y_fm, grid.z_fm), values)
    return interpolate((x, np.zeros_like(x), z))


def plot_pilot(grid, results, output):
    fig = plt.figure(figsize=(11.3, 8.6), facecolor="white")
    rows = fig.add_gridspec(
        3, 10, height_ratios=(1.08, 0.92, 1), left=0.10, right=0.94,
        top=0.85, bottom=0.10, hspace=0.55, wspace=0.66,
    )
    fig.text(0.10, 0.955, "Oxygen-16 · Excitation pilot", fontsize=26, color="#171c25")
    fig.text(0.10, 0.918, "Sky3D TDHF  ·  SLy5  ·  800 fm/c  ·  IS0 from opposite kicks",
             fontsize=10, color="#465262")
    distance = np.linspace(-6, 6, 241)
    for column, (channel, result) in enumerate(results.items()):
        cols = slice(5 * column, 5 * column + 5)
        ax = fig.add_subplot(rows[0, cols])
        energy = result.spectrum.energy_mev
        strength = result.spectrum.signed_strength
        shown = energy <= 42
        ax.axvspan(4, 10, color="#e7edf4", lw=0)
        ax.plot(energy[shown], strength[shown], color=COLOR[channel], linewidth=1.5)
        ax.axvline(result.target, color="#78879a", linewidth=1, linestyle="--")
        ax.annotate(f"{result.dominant:.1f} MeV",
                    (result.dominant, np.interp(result.dominant, energy, strength)),
                    xytext=(5, 3), textcoords="offset points", fontsize=8, color=COLOR[channel])
        ax.set(xlim=(0, 42), xlabel="Excitation energy (MeV)")
        ax.margins(y=0.18)
        ax.set_title(result.label, fontsize=12, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

        zoom = fig.add_subplot(rows[1, cols])
        zoom.axhline(0, color="#adb7c2", linewidth=0.7)
        comparison = result.positive_only if result.positive_only is not None else result.alternative
        primary_label, comparison_label = (
            ("Opposite-kick response", "Positive kick alone") if result.positive_only is not None
            else ("cos² window", "cos⁴ window")
        )
        zoom.plot(energy, strength, color=COLOR[channel], linewidth=1.35, label=primary_label)
        zoom.plot(
            comparison.energy_mev, comparison.signed_strength,
            color=COLOR[channel], alpha=0.65, linewidth=1.1, linestyle="--", label=comparison_label,
        )
        zoom.axvline(result.target, color="#78879a", linewidth=1, linestyle="--")
        zoom.set_xlim(4, 10)
        low = (energy >= 4) & (energy <= 10)
        span = max(np.max(np.abs(strength[low])),
                   np.max(np.abs(comparison.signed_strength[low])),
                   1e-14) * 1.20
        zoom.set(ylim=(-span, span), xlabel="Excitation energy (MeV)")
        zoom.set_title(f"Low-energy window · Target {result.target:.2f} MeV",
                       fontsize=10, pad=16, loc="left")
        zoom.spines[["top", "right"]].set_visible(False)
        zoom.tick_params(labelsize=8)
        zoom.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        zoom.legend(loc="lower right", fontsize=7, frameon=False)
        if column == 0:
            ax.set_ylabel("Strength (fm⁴/MeV)")
            zoom.set_ylabel("Strength (fm⁴/MeV)")

        limit = max(np.max(np.abs(result.dominant_field)), np.max(np.abs(result.target_field)))
        pair = ((result.target, result.target_field), (result.dominant, result.dominant_field))
        for index, (selected, values) in enumerate(pair):
            start = 5 * column + 2 * index
            cut = fig.add_subplot(rows[2, start:start + 2])
            image = cut.imshow(
                signed_slice(grid, values, distance),
                origin="lower", extent=[-6, 6, -6, 6], cmap=SIGNED_CMAP,
                norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
            )
            cut.set(xlabel="x (fm)", xticks=(-4, 0, 4), yticks=(-4, 0, 4))
            if start == 0:
                cut.set_ylabel("z (fm)")
            else:
                cut.tick_params(labelleft=False)
            cut.set_title(f"{selected:.2f} MeV", fontsize=10)
            cut.tick_params(labelsize=8)
        cax = fig.add_subplot(rows[2, 5 * column + 4])
        box = cax.get_position()
        cax.set_position([box.x0 + 0.002, box.y0 + 0.018, 0.011, box.height - 0.036])
        bar = fig.colorbar(image, cax=cax)
        bar.set_ticks([-limit, 0.0, limit], labels=[f"{-limit:.3g}", "0", f"{limit:.3g}"])
        bar.ax.tick_params(labelsize=7)
    fig.text(0.10, 0.034, "Signed y = 0 response (fm⁻¹/MeV). Each channel uses the same scale at both energies.",
             fontsize=8, color="#465262")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def signed_volume(grid, field, title, output):
    region = tuple(np.abs(axis) <= 6.5 for axis in (grid.x_fm, grid.y_fm, grid.z_fm))
    xyz = np.meshgrid(grid.x_fm[region[0]], grid.y_fm[region[1]], grid.z_fm[region[2]], indexing="ij")
    values = field[np.ix_(*region)]
    limit = float(np.max(np.abs(values)))
    colors = [[level, to_hex(SIGNED_CMAP(level))] for level in np.linspace(0, 1, 33)]
    trace = go.Volume(
        x=xyz[0].ravel(), y=xyz[1].ravel(), z=xyz[2].ravel(), value=values.ravel(),
        isomin=-limit, isomax=limit, cmin=-limit, cmax=limit, colorscale=colors,
        opacity=0.24, opacityscale=[[0, 1], [0.32, 0.18], [0.45, 0], [0.55, 0], [0.68, 0.18], [1, 1]],
        surface_count=36, caps=dict(x_show=False, y_show=False, z_show=False),
        colorbar=dict(title="fm⁻¹/MeV", thickness=13, len=0.66),
        hovertemplate="x %{x:.2f} · y %{y:.2f} · z %{z:.2f} fm<br>%{value:.4g} fm⁻¹/MeV<extra></extra>",
    )
    fig = go.Figure(trace)
    fig.update_layout(
        title=dict(text=title, x=0.05),
        template="plotly_white",
        margin=dict(l=20, r=35, t=84, b=20),
        scene=dict(
            aspectmode="cube", dragmode="orbit",
            xaxis=dict(title="x (fm)", range=[-6, 6]),
            yaxis=dict(title="y (fm)", range=[-6, 6]),
            zaxis=dict(title="z (fm)", range=[-6, 6]),
            camera=dict(eye=dict(x=0.65, y=-1.7, z=0.48), projection=dict(type="orthographic")),
        ),
    )
    fig.write_html(output, config=dict(displaylogo=False, responsive=True, scrollZoom=True))


def analyze(runs, results_dir, output):
    grid = read_tdd_density(runs / "control" / "000000.tdd")
    control = load_trajectory(runs / "control", grid)
    results = {
        "is0": analyze_channel(runs / "is0", control, grid, "is0", runs / "is0-negative"),
        "is2": analyze_channel(runs / "is2", control, grid, "is2"),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    plot_pilot(grid, results, results_dir / "oxygen16-excitation.png")
    summary = {
        "source_revision": (runs / "source-revision.txt").read_text().strip(),
        "hf_checkpoint_sha256": sha256((runs / "hf" / "state.tdhf").read_bytes()).hexdigest(),
        "functional": "SLy5",
        "grid": list(grid.density_fm3.shape),
        "spacing_fm": list(grid.spacing_fm),
        "timestep_fm_c": 0.2,
        "propagation_time_fm_c": FINAL_TIME,
        "density_cadence_fm_c": SAMPLE_INTERVAL,
        "window": WINDOW.name,
        "rayleigh_resolution_mev": 2 * np.pi * HBARC_MEV_FM / FINAL_TIME,
        "executable_sha256": dict(zip(
            ("static_cpu", "tdhf"),
            [line.split()[0] for line in (runs / "input-sha256.txt").read_text().splitlines()[:2]],
        )),
        "control": invariants(runs / "control", control, grid),
        "channels": {},
    }
    for key, result in results.items():
        summary["channels"][key] = result.diagnostics
        signed_volume(
            grid, result.dominant_field,
            f"¹⁶O · {result.label} · {result.dominant:.2f} MeV"
            "<br><sup>Signed finite-time density response</sup>",
            output / f"oxygen16-{key}-response.html",
        )
    (results_dir / "oxygen16-excitation.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=PROJECT / "runs" / "excitation")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    parser.add_argument("--output", type=Path, default=PROJECT / "output")
    args = parser.parse_args()
    analyze(args.runs, args.results, args.output)


if __name__ == "__main__":
    main()
