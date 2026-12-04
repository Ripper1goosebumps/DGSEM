#!/usr/bin/env python3
"""Contact-stage close-ups, with 1D reconstruction and actual 3D kept distinct.

There is no actual 3D snapshot in the reference contact interval 75.5--76 us.
The spherical contact views below reconstruct reference_v3, clearly labelled;
69.375/81.25 us are the closest actual 3D saved states on either side.
Orange uses pressure gradient, so an initially isobaric composition interface
does not appear as a spurious orange density-gradient shock.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import render_3d_concentric_shock_bubble_mpi as volume
from plot_3d_concentric_shock_bubble_mpi import BubbleRun, ReferenceV3, impl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import map_coordinates


REFERENCE_TIMES_US = (75., 75.5, 76.)
ACTUAL_TIMES_US = (69.375, 81.25)
PGRAD_LOW, PGRAD_HIGH, ORANGE_GAIN = 4e7, 1.6e9, 30.
DARK, LIGHT, MUTED = volume.planar.DARK, volume.planar.LIGHT, volume.planar.MUTED
BLUE, ORANGE = volume.planar.BLUE, volume.planar.ORANGE


def integrate(view, sample, samples, *, radial_band=None, radius_scale=.0254):
    colour = np.zeros((*view.depth.shape, 3), dtype=np.float32)
    transmission = np.ones(view.depth.shape, dtype=np.float32)
    valid = view.depth > 0; step = view.depth/samples
    travelled = np.zeros_like(view.depth)
    max_steps = 6000 if radial_band is not None else samples
    for i in range(max_steps):
        active = valid & (transmission > .004)
        if radial_band is not None: active &= travelled < view.depth-1e-7
        if not active.any(): break
        if radial_band is None:
            ds = step[active]
            distance = view.entry[active]+(i+.5)*ds
        else:
            front = view.ray_origins[active]+(view.entry[active]+travelled[active])[:, None]*view.direction
            r = np.linalg.norm(front, axis=1)*radius_scale
            near = (r >= radial_band[0])&(r <= radial_band[1])
            # Resolve thin reference fronts by integration, not image filtering:
            # 6.35 μm near the front, 203.2 μm elsewhere (physical distances).
            ds = np.minimum(np.where(near, 6.35e-6, 203.2e-6)/radius_scale,
                            view.depth[active]-travelled[active])
            distance = view.entry[active]+travelled[active]+.5*ds
        point = view.ray_origins[active]+distance[:, None]*view.direction
        mole, gradient = sample(point)
        blue = 1.5*np.clip(mole, 0, 1)**.8
        orange = ORANGE_GAIN*np.clip((gradient-PGRAD_LOW)/(PGRAD_HIGH-PGRAD_LOW), 0, 1)**.7
        extinction = blue+orange
        # A clearly documented physical quarter-cut, matching earlier views.
        extinction = np.where((point[:, 1] < 0)&(point[:, 2] > 0), 0, extinction)
        opacity = -np.expm1(-ds*extinction)
        weight = transmission[active]*opacity/np.maximum(blue+orange, 1e-30)
        colour[active] += weight[:, None]*(blue[:, None]*BLUE+orange[:, None]*ORANGE)
        transmission[active] *= 1-opacity
        if radial_band is not None: travelled[active] += ds
        if i and i % 200 == 0:
            message = f"adaptive reference iteration {i}" if radial_band is not None else f"contact ray integration {i}/{samples}"
            print("  "+message, flush=True)
    if radial_band is not None and np.any(valid & (transmission > .004)&(travelled < view.depth-1e-7)):
        raise RuntimeError("Adaptive reference integration did not finish")
    return colour, transmission


def style(ax):
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values(): spine.set_color("#65758d")
    ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED)


def draw_volume(ax, rendered, view):
    volume.planar.draw(ax, rendered, view, np.array([5, 7, 11], dtype=np.float32)/255)
    low, high = view.extent[0], view.extent[1]
    x, y = low+.17, low+.19
    length = 10/25.4
    ax.plot([x, x+length], [y, y], color=MUTED, lw=1)
    ax.text(x+length/2, y-.12, "10 mm", ha="center", fontsize=8, color=MUTED)


def legend(fig):
    fig.legend(handles=[Patch(color=BLUE, label="Helium-rich volume / XHe"),
                        Patch(color=ORANGE, label="Pressure-gradient structure"),
                        Line2D([], [], color="#45dfff", lw=1, label="Slice outline: XHe=0.5")],
               loc="lower center", bbox_to_anchor=(.5, .015), ncol=3,
               fontsize=9, frameon=False, labelcolor=LIGHT)


def reference_patch(ax, ref, time, norm):
    x, y = np.meshgrid(np.linspace(21, 30, 550), np.linspace(-4, 4, 380))
    radius = np.hypot(x, y)*1e-3
    state = ref.profile(time, radius.ravel())
    pressure = state["pressure"].reshape(x.shape)*1e-6
    mole = state["X_He"].reshape(x.shape)
    artist = ax.pcolormesh(x, y, pressure, cmap="magma", norm=norm, shading="nearest", rasterized=True)
    ax.contour(x, y, mole, levels=[.5], colors="#45dfff", linewidths=1.3)
    b = ref.b.iloc[np.argmin(abs(ref.b.time-time))]
    for rad in [b.incident_radius, b.transmitted_radius]:
        if rad > 0:
            angle = np.linspace(-.22, .22, 400)
            ax.plot(rad*np.cos(angle)*1e3, rad*np.sin(angle)*1e3, "--", color="#ff9f4d", lw=1)
    ax.set(xlim=(21, 30), ylim=(-4, 4), xlabel="x (mm)", ylabel="y (mm)")
    ax.set_aspect("equal"); ax.grid(False); style(ax)
    return artist


def render_reference(ref, mesh, view, time, samples):
    # Dense evaluation represents the existing v3 piecewise conservative
    # interpolant; it is not a finer CFD solve or a new physical resolution.
    radius = np.linspace(0, impl.HALF, 16000)
    state = ref.profile(time, radius)
    gradient = np.abs(np.gradient(state["pressure"], radius, edge_order=2))
    def sample(point):
        r = np.linalg.norm(point, axis=1)*mesh.radius
        return np.interp(r, radius, state["X_He"]), np.interp(r, radius, gradient)
    support = radius[gradient > PGRAD_LOW]
    if not len(support): raise ValueError("No reference pressure-gradient front")
    band = (max(0, support.min()-.00035), support.max()+.00035)
    return integrate(view, sample, samples, radial_band=band, radius_scale=mesh.radius)


def reference_figures(ref, renderings, view, output, dpi):
    norm = Normalize(.1013, .75)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9), facecolor=DARK,
                             gridspec_kw={"height_ratios": [1.3, 1]})
    fig.subplots_adjust(left=.055, right=.92, top=.83, bottom=.105, wspace=.18, hspace=.18)
    for col, (time, rendering) in enumerate(zip(REFERENCE_TIMES_US, renderings)):
        draw_volume(axes[0, col], rendering, view)
        axes[0, col].set_title(f"{time:g} μs", color=LIGHT, fontsize=13)
        artist = reference_patch(axes[1, col], ref, time*1e-6, norm)
    cax = fig.add_axes([.945, .15, .012, .25]); bar = fig.colorbar(artist, cax=cax)
    bar.set_label("Pressure (MPa)", color=MUTED); bar.ax.tick_params(colors=MUTED)
    fig.text(.055, .956, "SHOCK REACHING THE HELIUM SURFACE", color=LIGHT, fontsize=20, weight="semibold")
    fig.text(.055, .912, "Spherical reconstruction of the 1D 4096-shell reference — not a 3D simulation snapshot",
             color="#f1be75", fontsize=10.5)
    fig.text(.055, .874, "Reference contact interval: approximately 75.5–76 μs  ·  lower panels: +x surface patch",
             color=MUTED, fontsize=10)
    legend(fig)
    volume.save_image(fig, output/"contact_reference_3d_sequence.png", dpi)

    # The central frame is the requested near-contact close-up. Its measured
    # gap is labelled instead of declaring a fabricated exact impact time.
    t = 75.5e-6; row = ref.b.iloc[np.argmin(abs(ref.b.time-t))]
    gap = (row.incident_radius-row.interface_radius)*1e3
    fig = plt.figure(figsize=(12, 6.5), facecolor=DARK)
    left = fig.add_axes([.02, .13, .49, .68]); draw_volume(left, renderings[1], view)
    right = fig.add_axes([.60, .28, .31, .45]); artist = reference_patch(right, ref, t, norm)
    cax = fig.add_axes([.935, .28, .012, .45]); bar = fig.colorbar(artist, cax=cax)
    bar.set_label("Pressure (MPa)", color=MUTED); bar.ax.tick_params(colors=MUTED)
    fig.text(.045, .95, "NEAR CONTACT  /  75.5 μs", color=LIGHT, fontsize=21, weight="semibold")
    fig.text(.045, .89, "1D reference reconstructed as concentric 3D fields; no actual 3D VTU exists at this time",
             color="#f1be75", fontsize=10)
    fig.text(.60, .77, "+x surface patch", color=LIGHT, fontsize=12)
    fig.text(.60, .12, f"Wave candidate: {row.incident_radius*1e3:.3f} mm\n"
             f"XHe=0.5 surface: {row.interface_radius*1e3:.3f} mm\nRadial separation: {gap:.3f} mm",
             color=MUTED, fontsize=9, linespacing=1.45)
    legend(fig)
    volume.save_image(fig, output/"contact_reference_075.500us_closeup.png", dpi)


def timing_figure(run, ref, output, dpi):
    b = ref.b; d = run.bubble
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)
    axes[0].plot(b.time*1e6, b.interface_radius*1e3, color="#1670a6", label="1D XHe=0.5 interface")
    axes[0].plot(b.time*1e6, impl.nonzero(b.incident_radius)*1e3, color="#d57725", label="Incident candidate")
    axes[0].plot(b.time*1e6, impl.nonzero(b.transmitted_radius)*1e3, "--", color="#b5402a", label="Transmitted candidate")
    axes[0].set_ylabel("Radius (mm)"); axes[0].set_ylim(12, 36); axes[0].legend(frameon=False, fontsize=9)
    valid = b.incident_radius > 0
    gap = ((b.incident_radius-b.interface_radius)*1e3).where(valid)
    axes[1].plot(b.time*1e6, gap, color="#d57725")
    axes[1].set_ylabel("Incident − interface radius (mm)"); axes[1].set_ylim(0, 12)
    for ax in axes:
        ax.axvspan(75.5, 76., color="#e8ba69", alpha=.25, label="Reference contact interval")
        for time in ACTUAL_TIMES_US:
            ax.axvline(time, color=".4", ls=":", lw=1)
        ax.set_xlim(67, 83); ax.grid(alpha=.2)
    axes[1].annotate("Closest actual 3D snapshots", xy=(69.375, 8), xytext=(72, 9.5),
                     arrowprops={"arrowstyle": "->"}, fontsize=9)
    axes[1].annotate("", xy=(81.25, 8), xytext=(75, 9.5), arrowprops={"arrowstyle": "->"})
    axes[1].set_xlabel("Absolute time (μs)")
    fig.suptitle("Contact timing in the bubble reference and availability of actual 3D fields")
    impl.save(fig, output, "contact_timing_and_saved_frames", dpi,
              "At 75.5 μs the incident candidate is 0.203 mm outside XHe=0.5; at 76 μs a transmitted candidate is detected. Zeros are omitted.")


def actual_figures(run, mesh, view, output, pixels, samples, dpi):
    renderings, planes, records = [], [], []
    for time in ACTUAL_TIMES_US:
        t = min(run.vtk, key=lambda v: abs(v*1e6-time))
        if abs(t*1e6-time) > 1e-6: raise ValueError("Missing exact neighboring VTU time")
        print(f"Rendering ACTUAL 3D snapshot {time:g} μs", flush=True)
        channels, stats = volume.read_channels(run, mesh, run.vtk[t], t,
                wave_field="pressure", air_weight=False, include_interface=True)
        def sample(point):
            coordinate = volume.planar.element_coordinates(point, mesh)
            return (map_coordinates(channels[2], coordinate, order=1, prefilter=False),
                    map_coordinates(channels[1], coordinate, order=1, prefilter=False))
        renderings.append(integrate(view, sample, samples))
        _, plane = impl.centre_planes(run, run.vtk[t], {"pressure", "X_He"})
        planes.append(plane[0]); records.append(stats)
    norm = Normalize(.1013, 1.)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10), facecolor=DARK)
    fig.subplots_adjust(left=.06, right=.91, top=.85, bottom=.10, wspace=.18, hspace=.20)
    for row, (time, rendered, plane) in enumerate(zip(ACTUAL_TIMES_US, renderings, planes)):
        draw_volume(axes[row, 0], rendered, view)
        axes[row, 0].set_title(f"ACTUAL 3D VTU  /  {time:g} μs", color=LIGHT, fontsize=11)
        _, grid, values = plane; ax = axes[row, 1]
        artist = ax.tripcolor(grid, values["pressure"]*1e-6, shading="gouraud", cmap="magma", norm=norm, rasterized=True)
        ax.tricontour(grid, values["X_He"], levels=[.5], colors="#45dfff", linewidths=1)
        ax.set(xlim=(-40, 40), ylim=(-40, 40), xlabel="x (mm)", ylabel="y (mm)")
        ax.set_aspect("equal"); ax.grid(False); style(ax)
        ax.set_title("Native xy pressure + XHe=0.5", color=LIGHT, fontsize=11)
    cax = fig.add_axes([.94, .19, .012, .54]); bar = fig.colorbar(artist, cax=cax)
    bar.set_label("Pressure (MPa)", color=MUTED); bar.ax.tick_params(colors=MUTED)
    fig.text(.06, .956, "CLOSEST SAVED 3D STATES AROUND REFERENCE CONTACT", color=LIGHT, fontsize=17, weight="semibold")
    fig.text(.06, .914, "Reference contact: about 75.5–76 μs; no actual 3D snapshot was saved in that interval",
             color="#f1be75", fontsize=10)
    fig.text(.06, .88, "These two times bracket the reference event; coarse 3D interaction can start at a different time.",
             color=MUTED, fontsize=9)
    legend(fig)
    volume.save_image(fig, output/"contact_actual_3d_neighboring_frames.png", dpi)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/Users/goose/Desktop/dgsem_runs/concentric_shock_bubble_mpi"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pixels", type=int, default=560)
    parser.add_argument("--samples", type=int, default=840)
    parser.add_argument("--dpi", type=int, default=190)
    parser.add_argument("--reference-only", action="store_true", help="Re-render reference views, preserving existing actual-3D statistics")
    args = parser.parse_args()
    if min(args.pixels, args.samples, args.dpi) <= 0: parser.error("Rendering resolution must be positive")
    output = args.output_dir or args.input_dir/"batch_001"/"plots"/"contact_stage"
    output.mkdir(parents=True, exist_ok=True)
    run = BubbleRun.load(args.input_dir/"batch_001", output)
    ref = ReferenceV3(args.input_dir/"reference_v3", [t*1e-6 for t in REFERENCE_TIMES_US])
    mesh = volume.mesh_for(run)
    view, _, _ = volume.make_view(mesh, args.pixels, half_view=1.55, half_depth=1.95)
    renderings = []
    for time in REFERENCE_TIMES_US:
        print(f"Rendering SPHERICAL 1D REFERENCE reconstruction {time:g} μs", flush=True)
        renderings.append(render_reference(ref, mesh, view, time*1e-6, args.samples))
    reference_figures(ref, renderings, view, output, args.dpi)
    timing_figure(run, ref, output, args.dpi)
    actual = []
    previous = output/"contact_render_settings.json"
    if args.reference_only and previous.is_file():
        actual = json.loads(previous.read_text()).get("actual_field_statistics", [])
    if not args.reference_only:
        actual = actual_figures(run, mesh, view, output, args.pixels, args.samples, args.dpi)
    (output/"contact_render_settings.json").write_text(json.dumps({
        "reference_contact_interval_us": [75.5, 76.], "reference_reconstruction_times_us": REFERENCE_TIMES_US,
        "actual_3d_times_us": ACTUAL_TIMES_US, "actual_3d_contact_snapshot_available": False,
        "orange_channel": "pressure-gradient magnitude (reference interpolant / actual-3D BR1 reconstruction)",
        "blue_channel": "helium mole fraction, with XHe=0.5 contours on the slices",
        "pressure_gradient_limits_Pa_per_m": [PGRAD_LOW, PGRAD_HIGH], "orange_gain": ORANGE_GAIN,
        "reference_integration": "adaptive: 6.35 micrometres near front, 203.2 micrometres elsewhere; no image smoothing",
        "pixels": args.pixels, "samples": args.samples, "actual_field_statistics": actual}, indent=2)+"\n")
    (output/"README.md").write_text(
        "# 激波接触气泡表面的阶段图\n\n"
        "含泡一维细参考在 75.5 μs 的入射候选半径为 25.5985 mm，XHe=0.5 界面为 25.3951 mm，径向间隔 0.2034 mm；距 XHe=0.1 外侧过渡带约 0.070 mm。到 76 μs 已检出氦侧透射候选。接触时段约 75.5–76 μs，不声称有精确零厚度碰撞时间。\n\n"
        "**当前三维 VTU 在这个时段没有保存快照。最近的是 69.375 和 81.25 μs，不能通过渲染恢复缺失的三维接触瞬间，也没有对两帧跨激波作时间插值。**\n\n"
        "- contact_reference_075.500us_closeup.png：接触附近 75.5 μs 的一维含泡参考球对称三维重建，附 +x 局部压力/界面图。图中已显著注明不是三维求解结果。\n"
        "- contact_reference_3d_sequence.png：75、75.5、76 μs 的同类参考重建；表明入射波靠近界面和随后透射的过程。\n"
        "- contact_actual_3d_neighboring_frames.png：真正的三维近邻帧，另配原生 LGL 中心压力切片与 XHe=0.5 线；它们只夹住参考事件，粗三维作用时刻未必相同。\n"
        "- contact_timing_and_saved_frames.png：接触阶段定位依据和实际三维快照时刻。\n\n"
        "蓝色使用氦摩尔分数突出气泡，橙色改用压力梯度，避免将等压材料层自身的密度梯度当成激波。参考场按 v3 守恒量规则插值后球对称映射，梯度取该径向插值场的导数；这不是新求解的细网格或真实三维场。三维橙色来自现有 VTU 的 BR1 压力梯度重建。透明度只是显示映射，不能当作激波强度定量测量。\n\n"
        "所有体图使用同一放大窗口、视角及透明度映射，剖去 y<0 且 z>0 四分之一域，以露出内部。切面蓝线为 XHe=0.5，参考图中橙色虚线为对应波候选。薄参考波面采用自适应射线积分（波面附近 6.35 μm，其他区域 203.2 μm 的积分步长）以减少采样条纹，没有对原始场作平滑或锐化。只生成 PNG。\n\n"
        "要得到真正的接触瞬间三维图，需要后续计算在约 74–77 μs 加密 VTK 输出，例如间隔 0.25–0.5 μs；当前程序的 snapshot-intervals 均匀覆盖整个时段，因此需检查实际输出时刻是否落在这一窗口。\n\n"
        "复现：python scripts/3d/navier_stokes/render_3d_concentric_shock_bubble_contact.py\n",
        encoding="utf-8")
    print("Completed", output, flush=True)


if __name__ == "__main__": main()
