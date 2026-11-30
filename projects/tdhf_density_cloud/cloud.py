"""Export an interactive point cloud from Sky3D density snapshots."""

import argparse
from glob import glob
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT.parents[1] / "Utils" / "Strength_Calculation"))
from sky3d_response.density import read_tdd_density


BACKGROUND = "#0c1424"
TEXT = "#e4edf8"
COLORS = [
    [0.0, "#284469"],
    [0.25, "#417da8"],
    [0.50, "#55c4cf"],
    [0.75, "#b9e6bd"],
    [1.0, "#ffe4a0"],
]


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
            bgcolor="#18283d", bordercolor="#38506a",
            buttons=[
                dict(label="Play", method="animate", args=[None, {
                    **options(320), "fromcurrent": True,
                }]),
                dict(label="Pause", method="animate", args=[[None], options(0)]),
            ],
        )],
    )


def cutoff_controls(snapshot, cutoff, other_cutoffs, density_scale, diameter):
    steps = []
    thresholds = sorted({cutoff, *other_cutoffs})
    for threshold in thresholds:
        trace = marker_trace(snapshot, threshold, density_scale, diameter)
        fields = {
            "x": trace.x, "y": trace.y, "z": trace.z, "customdata": trace.customdata,
            "marker.size": trace.marker.size, "marker.color": trace.marker.color,
        }
        steps.append(dict(
            label=f"{threshold:g}", method="restyle",
            args=[{name: [values.tolist()] for name, values in fields.items()}, [0]],
        ))
    return dict(sliders=[dict(
        active=thresholds.index(cutoff), pad=dict(t=20), x=0.12, len=0.76,
        currentvalue=dict(prefix="Density cutoff (fm⁻³)  "), steps=steps,
    )])


def density_figure(snapshots, *, title, cutoff, density_scale, diameter, half_width,
                   other_cutoffs=()):
    if other_cutoffs and len(snapshots) != 1:
        raise ValueError("a cutoff slider requires a single snapshot")
    traces = [marker_trace(s, cutoff, density_scale, diameter) for s in snapshots]
    populated = [trace for trace in traces if len(trace.x)]
    if not populated:
        raise ValueError("no mesh points reach the display cutoff")
    if half_width is None:
        extent = max(
            np.abs(axis).max()
            for trace in populated for axis in (trace.x, trace.y, trace.z)
        )
        half_width = max(1.0, float(np.ceil(extent + 0.5)))
    axis_style = dict(
        range=[-half_width, half_width],
        showbackground=True,
        backgroundcolor="#111d30",
        gridcolor="#293b53",
        zerolinecolor="#516980",
    )
    frames = [
        go.Frame(name=str(index), data=[trace], traces=[0])
        for index, trace in enumerate(traces)
    ] if len(traces) > 1 else []
    fig = go.Figure(data=[traces[0]], frames=frames)
    controls = {}
    subtitle = "Total density  ·  Dot diameter ∝ ρ"
    if other_cutoffs:
        controls = cutoff_controls(snapshots[0], cutoff, other_cutoffs, density_scale, diameter)
    else:
        subtitle += f"  ·  ρ ≥ {cutoff:g} fm⁻³"
        if frames:
            controls = time_controls(frames, snapshots)
    fig.update_layout(
        template="plotly_dark",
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
            bgcolor=BACKGROUND,
            aspectmode="cube",
            camera=dict(
                eye=dict(x=0.84, y=-2.18, z=0.59),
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
    parser.add_argument("--min-density", type=positive_float, default=0.01, help="Cutoff in fm⁻³")
    parser.add_argument("--extra-cutoff", type=positive_float, action="append", default=[],
                        help="Add a cutoff to the slider for a single snapshot (repeatable)")
    parser.add_argument("--density-scale", type=positive_float, default=0.20,
                        help="Color scale maximum and marker diameter reference in fm⁻³")
    parser.add_argument("--diameter", type=positive_float, default=11,
                        help="Marker diameter in px at the reference density")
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
            other_cutoffs=args.extra_cutoff,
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
