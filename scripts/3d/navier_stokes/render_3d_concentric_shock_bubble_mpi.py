#!/usr/bin/env python3
"""Render concentric-bubble MPI data in the planar-bubble blue/orange style.

Reuses the existing element-local sampler and emission/absorption compositor.
Blue is helium partial density. Orange is (1-XHe)^2 times a post-processed BR1
density-gradient magnitude: element-local LGL differentiation plus central
interior-face lifting. Independent DG face values remain in the packed data.
The rendering is illustrative, not a shock-only detector or a convergence plot.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import render_3d_planar_shock_bubble_mpi as planar
from plot_3d_planar_shock_bubble_mpi import Mesh
from plot_3d_concentric_shock_bubble_mpi import BubbleRun, impl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates


TIMES_US = (10., 81.25, 105., 200.)
GRADIENT_LOW = 120.0
GRADIENT_HIGH = 2200.0
BLUE_GAIN = 1.15
ORANGE_GAIN = 3.0


def mesh_for(run):
    degree = run.n
    polynomial = np.polynomial.legendre.Legendre.basis(degree)
    reference = np.r_[-1., polynomial.deriv().roots(), 1.]
    return Mesh(np.full(3, -impl.HALF), np.full(3, impl.HALF), np.zeros(3), .0254, 0.,
                np.full(3, run.k), (reference+1)/2,
                1/(degree*(degree+1)*polynomial(reference)**2))


def derivative_matrix(nodes):
    separation = nodes[:, None]-nodes[None, :]
    np.fill_diagonal(separation, 1.)
    barycentric = 1/np.prod(separation, axis=1)
    derivative = barycentric[None, :]/barycentric[:, None]/separation
    np.fill_diagonal(derivative, 0.)
    np.fill_diagonal(derivative, -derivative.sum(axis=1))
    return derivative


def br1_gradient_magnitude(rho, mesh):
    """Central-trace BR1 scalar gradient; exterior trace=interior.

    The physical boundaries are outside the displayed sphere. This is an
    output-only reconstruction, not a claim to reproduce the solver RHS.
    Arrays are (ez,ey,ex,k,j,i), with every DG endpoint kept independently.
    """
    matrix = derivative_matrix(mesh.nodes).astype(np.float32)
    square = np.zeros_like(rho)
    for dimension in range(3):
        element_axis, node_axis = 2-dimension, 5-dimension
        values = np.moveaxis(rho, node_axis, -1)
        derivative = np.einsum("...j,ij->...i", values, matrix, optimize=True)
        derivative = np.moveaxis(derivative, -1, node_axis)/mesh.width[dimension]
        lower, upper = [slice(None)]*6, [slice(None)]*6
        lower[element_axis] = slice(None, -1); lower[node_axis] = -1
        upper[element_axis] = slice(1, None); upper[node_axis] = 0
        lower, upper = tuple(lower), tuple(upper)
        jump = .5*(rho[upper]-rho[lower])/mesh.width[dimension]
        derivative[lower] += jump/mesh.weights[-1]
        derivative[upper] += jump/mesh.weights[0]
        square += derivative*derivative
    return np.sqrt(square)


def read_channels(run, mesh, path, time, *, wave_field="density", air_weight=True, include_interface=False):
    if wave_field not in {"density", "pressure"}:
        raise ValueError("Supported wave channels are density or pressure")
    n = len(mesh.nodes); k = run.k
    fields = {name: np.empty((k, k, k, n, n, n), dtype=np.float32)
              for name in [wave_field, "rho_helium", "X_He"]}
    seen = np.zeros((k, k, k), dtype=np.int16)
    pieces = [p.attrib["Source"] for p in ET.parse(path).findall(".//Piece")]
    if len(pieces) != int(run.history.mpi_ranks.iloc[0]) or len(set(pieces)) != len(pieces):
        raise ValueError("Invalid MPI shard inventory")
    for piece in pieces:
        points, data, t, cells = impl.read_vtu_shard(path.with_name(piece), set(fields))
        if t is None or not np.isclose(t, time, rtol=0, atol=1e-15) or set(data) != set(fields):
            raise ValueError(f"VTU time/field mismatch: {piece}")
        coordinates = points.reshape(-1, n, n, n, 3)
        indices = np.rint((coordinates[:, 0, 0, 0]-mesh.lower)/mesh.width).astype(int)
        if cells != len(indices)*(n-1)**3 or np.any(indices < 0) or np.any(indices >= k):
            raise ValueError("Invalid tensor element inventory")
        for axis, ids in enumerate(indices.T):
            shape = [len(indices), 1, 1, 1]; shape[3-axis] = n
            expected = mesh.lower[axis]+mesh.width[axis]*(ids[:, None]+mesh.nodes)
            if not np.allclose(coordinates[..., axis], expected.reshape(shape), rtol=0, atol=1e-12):
                raise ValueError(f"Non-native LGL geometry: {piece}")
        ex, ey, ez = indices.T
        np.add.at(seen, (ez, ey, ex), 1)
        for name, values in data.items():
            if not np.isfinite(values).all(): raise ValueError(f"Nonfinite {name}")
            fields[name][ez, ey, ex] = values.reshape(-1, n, n, n)
    if not np.all(seen == 1): raise ValueError("Missing/duplicate Cartesian elements")
    magnitude = br1_gradient_magnitude(fields[wave_field], mesh)
    wave = (1-np.clip(fields["X_He"], 0, 1))**2*magnitude if air_weight else magnitude
    units_key = "weighted_gradient_quantiles_kg_per_m4" if wave_field == "density" else "pressure_gradient_quantiles_Pa_per_m"
    stats = {"time_us": time*1e6, "helium_max_kg_per_m3": float(fields["rho_helium"].max()),
             units_key: np.quantile(wave, [.9, .99, .999, 1]).tolist()}
    values = [fields["rho_helium"], wave]
    if include_interface:
        values.append(fields["X_He"])
    packed = tuple(v.transpose(0, 3, 1, 4, 2, 5).reshape(k*n, k*n, k*n)
                   for v in values)
    return packed, stats


def make_view(mesh, pixels, *, half_view=3.3, half_depth=3.7):
    # Default fixed window: +/-83.82 mm in the image; integration through
    # a +/-93.98 mm cube. Contact close-ups can supply a smaller fixed window.
    lower, upper = np.full(3, -half_depth), np.full(3, half_depth)
    direction = np.array([.35, .90, -.25], dtype=np.float32)
    direction /= np.linalg.norm(direction)
    right = np.cross(direction, [0., 0., 1.]); right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    lo, hi = -half_view, half_view
    u, v = np.meshgrid(np.linspace(lo, hi, pixels, dtype=np.float32),
                       np.linspace(lo, hi, pixels, dtype=np.float32))
    origins = u[..., None]*right+v[..., None]*up
    first, second = (lower-origins)/direction, (upper-origins)/direction
    entry = np.max(np.minimum(first, second), axis=-1).astype(np.float32)
    exit_ = np.min(np.maximum(first, second), axis=-1).astype(np.float32)
    corners = np.array(list(product(*zip(lower, upper))))
    outline = np.column_stack([corners@right, corners@up])
    edges = [(a, b)for a in range(8)for b in range(a+1, 8)
             if np.count_nonzero(corners[a] != corners[b]) == 1]
    view = planar.View((lo, hi, lo, hi), outline, edges, origins.astype(np.float32), direction,
                       entry, np.maximum(exit_-entry, 0))
    return view, up.astype(np.float32), right.astype(np.float32)


def render_pair(channels, mesh, view, up, samples, orange_gain):
    """Integrate full and quarter-cut versions with the same field sampling."""
    colors = [np.zeros((*view.depth.shape, 3), dtype=np.float32) for _ in range(2)]
    transmittance = [np.ones(view.depth.shape, dtype=np.float32) for _ in range(2)]
    valid = view.depth > 0
    steps = view.depth/samples
    for index in range(samples):
        active = valid & ((transmittance[0] > .004)|(transmittance[1] > .004))
        if not active.any(): break
        distance = view.entry[active]+(index+.5)*steps[active]
        positions = view.ray_origins[active]+distance[:, None]*view.direction
        coordinate = planar.element_coordinates(positions, mesh)
        helium = map_coordinates(channels[0], coordinate, order=1, prefilter=False)
        gradient = map_coordinates(channels[1], coordinate, order=1, prefilter=False)
        blue = BLUE_GAIN*np.clip(helium/.166453614444, 0, 8)**.8
        orange = orange_gain*np.clip((gradient-GRADIENT_LOW)/(GRADIENT_HIGH-GRADIENT_LOW), 0, 1)**.9
        # Physical coordinate planes give an oblique, recognisable cut face
        # instead of an image-aligned horizontal discontinuity.
        cut_out = (positions[:, 1] < 0)&(positions[:, 2] > 0)
        for mode in range(2):
            extinction = blue+orange
            if mode: extinction = np.where(cut_out, 0, extinction)
            opacity = -np.expm1(-steps[active]*extinction)
            weight = transmittance[mode][active]*opacity/np.maximum(blue+orange, np.finfo(np.float32).tiny)
            colors[mode][active] += weight[:, None]*(blue[:, None]*planar.BLUE+orange[:, None]*planar.ORANGE)
            transmittance[mode][active] *= 1-opacity
        if index and index % 100 == 0:
            print(f"  ray integration {index}/{samples}", flush=True)
    return [(c, tr)for c, tr in zip(colors, transmittance)]


def colour_legend(fig):
    handles = [Patch(color=planar.BLUE, label=r"Helium partial density $\rho_{He}$"),
               Patch(color=planar.ORANGE, label=r"Weighted BR1 density-gradient magnitude $(1-X_{He})^2|\nabla\rho|$")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .024), ncol=2, frameon=False,
               fontsize=9, labelcolor="#d8e3f1", columnspacing=2)


def orientation_and_scale(ax, view):
    right = np.cross(view.direction, [0., 0., 1.]); right /= np.linalg.norm(right)
    up = np.cross(right, view.direction)
    root = np.array([2.65, -2.65])
    for axis, label in zip(np.eye(3), "xyz"):
        delta = .45*np.array([axis@right, axis@up])
        ax.annotate("", root+delta, root, arrowprops={"arrowstyle": "->", "color": "#91a6c1", "lw": .8})
        endpoint = root+1.2*delta
        ax.text(*endpoint, label, ha="center", va="center", color=planar.MUTED, fontsize=8)
    ax.plot([-2.85, -1.85], [-2.8, -2.8], color=planar.MUTED, lw=1)
    ax.text(-2.35, -3.0, "25.4 mm", ha="center", color=planar.MUTED, fontsize=8)


def save_image(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=planar.DARK, bbox_inches="tight")
    plt.close(fig); print("Saved", path.name, flush=True)


def sequence(renderings, view, times, output, dpi, cutaway=False):
    fig, axes = plt.subplots(2, 2, figsize=(12, 11), facecolor=planar.DARK)
    fig.subplots_adjust(left=.04, right=.96, top=.86, bottom=.10, hspace=.15, wspace=.07)
    for ax, rendering, t in zip(axes.flat, renderings, times):
        planar.draw(ax, rendering, view, np.array([5, 7, 11], dtype=np.float32)/255)
        orientation_and_scale(ax, view)
        ax.set_title(f"{t*1e6:g} μs", fontsize=12, color="#c7d6e9", pad=5)
    fig.text(.065, .95, "CONCENTRIC SHOCK–BUBBLE", fontsize=20, weight="semibold", color=planar.LIGHT)
    description = "Upper-front quadrant omitted to reveal the interior" if cutaway else "Transparent full-volume rendering"
    fig.text(.065, .916, description+"  ·  fixed camera and transfer functions", fontsize=10, color=planar.MUTED)
    fig.text(.065, .889, "Spherical implosion  ·  32³ DG elements, N=3  ·  absolute physical time", fontsize=9.5, color=planar.MUTED)
    colour_legend(fig)
    filename = "concentric_bubble_3d_cutaway_evolution.png" if cutaway else "concentric_bubble_3d_volume_evolution.png"
    save_image(fig, output/filename, dpi)


def frame(rendered, view, time, output, dpi, cutaway=False):
    fig, ax = plt.subplots(figsize=(8, 8), facecolor=planar.DARK)
    fig.subplots_adjust(left=.02, right=.98, bottom=.10, top=.88)
    planar.draw(ax, rendered, view, np.array([5, 7, 11], dtype=np.float32)/255)
    orientation_and_scale(ax, view)
    fig.text(.06, .945, "CONCENTRIC SHOCK–BUBBLE", fontsize=17, weight="semibold", color=planar.LIGHT)
    fig.text(.06, .905, f"{time*1e6:g} μs  ·  "+("quarter cutaway" if cutaway else "transparent volume"),
             fontsize=11, color=planar.MUTED)
    colour_legend(fig)
    mode = "cutaway" if cutaway else "volume"
    save_image(fig, output/f"concentric_bubble_{mode}_{time*1e6:08.3f}us.png", dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/Users/goose/Desktop/dgsem_runs/concentric_shock_bubble_mpi/batch_001"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pixels", type=int, default=640)
    parser.add_argument("--samples", type=int, default=360)
    parser.add_argument("--dpi", type=int, default=190)
    parser.add_argument("--times-us", type=float, nargs="+", default=TIMES_US)
    parser.add_argument("--orange-gain", type=float, default=ORANGE_GAIN)
    args = parser.parse_args()
    if min(args.pixels, args.samples, args.dpi) <= 0: parser.error("Resolution values must be positive")
    if len(args.times_us) > 4: parser.error("The montage supports at most four actual states")
    output = args.output_dir or args.input_dir/"plots"/"volume_rendering"
    run = BubbleRun.load(args.input_dir, output)
    mesh = mesh_for(run)
    view, up, right = make_view(mesh, args.pixels)
    full, cuts, times, statistics = [], [], [], []
    for target in args.times_us:
        t = min(run.vtk, key=lambda t: abs(t*1e6-target))
        if abs(t*1e6-target) > 1e-6: raise ValueError(f"No actual VTU at {target} μs")
        print(f"Reading native VTUs at {target:g} μs", flush=True)
        channels, stats = read_channels(run, mesh, run.vtk[t], t)
        print(json.dumps(stats), flush=True)
        rendered = render_pair(channels, mesh, view, up, args.samples, args.orange_gain)
        times.append(t); statistics.append(stats)
        full.append(rendered[0]); cuts.append(rendered[1])
        frame(rendered[0], view, t, output, args.dpi)
        frame(rendered[1], view, t, output, args.dpi, True)
    if len(times) == 4:
        sequence(full, view, times, output, args.dpi)
        sequence(cuts, view, times, output, args.dpi, True)
    notes = {"absolute_times_us": [t*1e6 for t in times], "pixels": args.pixels, "samples_per_ray": args.samples,
             "camera_direction": view.direction.tolist(), "camera_up": up.tolist(), "camera_right": right.tolist(),
             "cutaway_omitted_region": "y<0 and z>0",
             "blue_gain": BLUE_GAIN, "orange_gain": args.orange_gain,
             "gradient_low_kg_per_m4": GRADIENT_LOW, "gradient_high_kg_per_m4": GRADIENT_HIGH,
             "field_statistics": statistics}
    (output/"render_settings.json").write_text(json.dumps(notes, indent=2)+"\n", encoding="utf-8")
    (output/"README.md").write_text(
        "# 同心内爆–氦气泡三维体渲染\n\n"
        "复用平面激波–球泡渲染器的单元内采样、蓝橙配色和吸收/发射合成方式，数据来自当前 batch001 的真实三维 VTU。仅输出 PNG。\n\n"
        "- 蓝色：氦偏密度 rho_helium；橙色：(1-XHe)^2 加权密度梯度幅值。XHe 为摩尔分数。\n"
        "- 本算例没有直接输出密度梯度，本脚本以 LGL 求导矩阵和相邻单元中心迹提升重建 BR1 密度梯度；外域边界取内部迹。显示窗口内的球形波面不接触外边界。\n"
        "- 保留单元面两侧独立 DG 数据；沿射线只在当前单元内部作线性采样，没有跨面平均、平滑或锐化。像素间只作显示插值。\n"
        "- 橙色是梯度可视化，可能包含材料界面和其他梯度，不能全部认定为激波。空气权重会减弱纯氦区域内的波，须结合此前的压力和径向剖面判断透射波。\n"
        "- 四时刻使用同一相机、物理窗口及透明度映射。时间为绝对 μs，不使用平面算例的 tau。\n"
        "- 完整体渲染保留全部显示域；剖开版只在渲染时略去 y<0 且 z>0 的四分之一域，便于看内部，并未修改求解结果。坐标轴和 25.4 mm 标尺辅助判断尺寸。\n"
        "- 可见网格纹理与粗网格结构被保留。图像表现为示意性体渲染，不作为定量误差或网格收敛判据。\n\n"
        "复现：\n\n```sh\npython scripts/3d/navier_stokes/render_3d_concentric_shock_bubble_mpi.py\n```\n",
        encoding="utf-8")
    print("Completed", output, flush=True)


if __name__ == "__main__":
    main()
