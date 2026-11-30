"""Export an interactive volume from Sky3D density snapshots."""

import argparse
from glob import glob
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
from matplotlib import colormaps
from matplotlib.colors import to_hex

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parents[1] / "Utils" / "Strength_Calculation"))
from sky3d_response.density import read_tdd_density


BACKGROUND = "#ffffff"
TEXT = "#171c25"
DENSITY_CMAP = colormaps["inferno"]
COLORS = [[level, to_hex(DENSITY_CMAP(level))] for level in np.linspace(0, 1, 33)]
VOLUME_OPACITY = [[0., 0.], [0.25, 0.10], [0.50, 0.42], [0.75, 0.76], [1., 1.]]
VOLUME_BACKGROUND = "#0c0815"


def density_paths(inputs):
    paths = set()
    for entry in inputs:
        path = Path(entry)
        matches = list(path.glob("*.tdd")) if path.is_dir() else list(map(Path, glob(entry)))
        if not matches:
            raise ValueError(f"{entry}: no matching density snapshots")
        paths.update(match.resolve() for match in matches)
    return sorted(paths)


def marker_trace(snapshot, cutoff, density_scale, diameter):
    rho = snapshot.density_fm3
    i, j, k = np.nonzero(rho >= cutoff)
    point_density = rho[i, j, k]
    return go.Scatter3d(
        x=snapshot.x_fm[i],
        y=snapshot.y_fm[j],
        z=snapshot.z_fm[k],
        mode="markers",
        name="Total density",
        customdata=point_density,
        hovertemplate=(
            "x %{x:.2f} · y %{y:.2f} · z %{z:.2f} fm"
            "<br>ρ %{customdata:.4f} fm⁻³<extra></extra>"
        ),
        marker=dict(
            size=diameter * point_density / density_scale,
            sizemode="diameter",
            color=point_density,
            cmin=0,
            cmax=density_scale,
            colorscale=COLORS,
            opacity=0.75,
            showscale=True,
            colorbar=dict(title="ρ · fm⁻³", thickness=14, len=0.65, outlinewidth=0),
        ),
    )


def volume_trace(snapshot, cutoff, density_scale, upper_level, half_width):
    axes = (snapshot.x_fm, snapshot.y_fm, snapshot.z_fm)
    # Keep one mesh point outside each view bound so the isosurfaces interpolate
    # all the way to the displayed edges.
    region = tuple(slice(
        max(0, np.searchsorted(axis, -half_width) - 1),
        np.searchsorted(axis, half_width, side="right") + 1,
    ) for axis in axes)
    x, y, z = np.meshgrid(*(axis[part] for axis, part in zip(axes, region)), indexing="ij")
    return go.Volume(
        x=x.astype(np.float32).ravel(),
        y=y.astype(np.float32).ravel(),
        z=z.astype(np.float32).ravel(),
        value=snapshot.density_fm3[region].astype(np.float32).ravel(),
        name="Total density",
        isomin=cutoff,
        isomax=upper_level,
        cmin=0,
        cmax=density_scale,
        colorscale=COLORS,
        opacity=0.26,
        opacityscale=VOLUME_OPACITY,
        surface_count=24,
        caps=dict(x_show=False, y_show=False, z_show=False),
        lighting=dict(ambient=0.94, diffuse=0.2, specular=0.02),
        colorbar=dict(title="ρ (fm⁻³)", thickness=14, len=0.65, outlinewidth=0),
        hovertemplate=(
            "x %{x:.2f} · y %{y:.2f} · z %{z:.2f} fm"
            "<br>ρ %{value:.4f} fm⁻³<extra></extra>"
        ),
    )


def time_controls(frames, snapshots):
    def options(duration):
        return dict(
            mode="immediate",
            frame=dict(duration=duration, redraw=True),
            transition=dict(duration=0),
        )

    static = all(snap.time_fm_c == 0 for snap in snapshots)
    steps = [
        dict(
            method="animate",
            args=[[frame.name], options(0)],
            label=str(snap.iteration) if static else f"{snap.time_fm_c:g}",
        )
        for frame, snap in zip(frames, snapshots)
    ]
    return dict(
        sliders=[dict(
            pad=dict(t=20), x=0.23, len=0.75, steps=steps,
            currentvalue=dict(prefix="HF iteration  " if static else "Time (fm/c)  "),
        )],
        updatemenus=[dict(
            type="buttons", direction="right", showactive=False,
            x=0.01, xanchor="left", y=0, yanchor="top", pad=dict(t=28),
            bgcolor="#f0f2f4", bordercolor="#adb7c2",
            buttons=[
                dict(label="Play", method="animate", args=[None, {
                    **options(320), "fromcurrent": True,
                }]),
                dict(label="Pause", method="animate", args=[[None], options(0)]),
            ],
        )],
    )


def cutoff_controls(snapshot, cutoff, other_cutoffs, density_scale, diameter, render):
    steps = []
    thresholds = sorted({cutoff, *other_cutoffs})
    for threshold in thresholds:
        if render == "volume":
            fields = {"isomin": threshold}
        else:
            trace = marker_trace(snapshot, threshold, density_scale, diameter)
            fields = {name: [values.tolist()] for name, values in {
                "x": trace.x, "y": trace.y, "z": trace.z, "customdata": trace.customdata,
                "marker.size": trace.marker.size, "marker.color": trace.marker.color,
            }.items()}
        steps.append(dict(
            label=f"{threshold:g}", method="restyle",
            args=[fields, [0]],
        ))
    return dict(sliders=[dict(
        active=thresholds.index(cutoff), pad=dict(t=20), x=0.12, len=0.76,
        currentvalue=dict(prefix="Density cutoff (fm⁻³)  "), steps=steps,
    )])


def density_figure(snapshots, *, title, cutoff, density_scale, diameter, half_width,
                   other_cutoffs=(), render="volume"):
    if other_cutoffs and len(snapshots) != 1:
        raise ValueError("a cutoff slider requires a single snapshot")
    peak = max(s.density_fm3.max() for s in snapshots)
    if peak < cutoff:
        raise ValueError("no mesh points reach the display cutoff")
    if half_width is None:
        extent = max(
            np.max(np.abs(axis[indices]), initial=0)
            for s in snapshots
            for axis, indices in zip((s.x_fm, s.y_fm, s.z_fm), np.nonzero(s.density_fm3 >= cutoff))
        )
        half_width = max(1.0, float(np.ceil(extent + 0.5)))
    if render == "volume":
        upper_level = max(density_scale, peak, cutoff, *other_cutoffs) + 1e-8
        traces = [volume_trace(s, cutoff, density_scale, upper_level, half_width) for s in snapshots]
    else:
        traces = [marker_trace(s, cutoff, density_scale, diameter) for s in snapshots]
    axis_style = dict(
        range=[-half_width, half_width],
        showbackground=True,
        backgroundcolor="#eff1f4",
        gridcolor="#d5dbe2",
        zerolinecolor="#b9c3cf",
    )
    frames = [
        go.Frame(name=str(index), data=[trace], traces=[0])
        for index, trace in enumerate(traces)
    ] if len(traces) > 1 else []
    fig = go.Figure(data=[traces[0]], frames=frames)
    controls = {}
    subtitle = "Total neutron + proton density"
    if render == "points":
        subtitle += "  ·  Dot diameter ∝ ρ"
    if other_cutoffs:
        controls = cutoff_controls(snapshots[0], cutoff, other_cutoffs, density_scale, diameter, render)
    else:
        subtitle += f"  ·  ρ ≥ {cutoff:g} fm⁻³"
        if frames:
            controls = time_controls(frames, snapshots)
    fig.update_layout(
        template="plotly_white",
        title=dict(
            text=f"{title}<br><sup>{subtitle}</sup>",
            x=0.04,
            y=0.97,
            font=dict(size=26),
        ),
        font=dict(family="Segoe UI, Arial, sans-serif", color=TEXT),
        margin=dict(l=16, r=32, t=90, b=100 if controls else 24),
        paper_bgcolor=BACKGROUND,
        scene=dict(
            bgcolor=VOLUME_BACKGROUND if render == "volume" else BACKGROUND,
            domain=dict(x=[0.035, 0.93], y=[0.04, 0.98]),
            aspectmode="cube",
            camera=dict(
                eye=dict(x=0.62, y=-1.60, z=0.44),
                projection=dict(type="orthographic"),
            ),
            dragmode="orbit",
            xaxis=dict(title="x (fm)", **axis_style),
            yaxis=dict(title="y (fm)", **axis_style),
            zaxis=dict(title="z (fm)", **axis_style),
            uirevision="density-camera",
        ),
        **controls,
    )
    if render == "volume":
        dark_axis = dict(
            backgroundcolor="#181322", gridcolor="#3d3247", zerolinecolor="#59506a",
            tickfont=dict(color="#cbd0db"), title_font=dict(color="#e4e7ec"),
        )
        fig.update_scenes(xaxis=dark_axis, yaxis=dark_axis, zaxis=dark_axis)
    return fig


def positive_float(value):
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help=".tdd files, globs, or snapshot directories")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output HTML path")
    parser.add_argument("--title", default="Sky3D · TDHF density")
    parser.add_argument("--render", choices=("volume", "points"), default="volume")
    parser.add_argument("--min-density", type=positive_float, default=0.01, help="Cutoff in fm⁻³")
    parser.add_argument("--extra-cutoff", type=positive_float, action="append", default=[],
                        help="Add a cutoff to the slider for a single snapshot (repeatable)")
    parser.add_argument("--density-scale", type=positive_float, default=0.20,
                        help="Color scale maximum and marker diameter reference in fm⁻³")
    parser.add_argument("--diameter", type=positive_float, default=11,
                        help="Marker diameter in px at the reference density in point mode")
    parser.add_argument("--half-width", type=positive_float, help="Fixed axis half-width in fm")
    args = parser.parse_args()
    try:
        snapshots = [read_tdd_density(path) for path in density_paths(args.inputs)]
        snapshots.sort(key=lambda snapshot: (snapshot.time_fm_c, snapshot.iteration))
        timestamps = {(snap.time_fm_c, snap.iteration) for snap in snapshots}
        if len(timestamps) != len(snapshots):
            raise ValueError("duplicate time and iteration pairs; export each trajectory separately")
        fig = density_figure(
            snapshots, title=args.title, cutoff=args.min_density,
            density_scale=args.density_scale, diameter=args.diameter, half_width=args.half_width,
            other_cutoffs=args.extra_cutoff, render=args.render,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(
            args.output, include_plotlyjs=True, auto_play=False,
            config=dict(displaylogo=False, responsive=True, scrollZoom=True),
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.output} ({len(snapshots)} snapshots)")


if __name__ == "__main__":
    main()
