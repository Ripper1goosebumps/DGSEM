#!/usr/bin/env python3
"""Three helium mass-fraction surfaces with saved Pullin pressure sections.

PNG postprocessing only. Fixed material colours follow the heavy (air)
component: cyan YHe=.75, green .50, red .25. Existing single-level figures
are retained. Native DG traces and a labelled continuous display field are
rendered separately; no surface displacement or geometric smoothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

import render_3d_pullin_air_helium_cutaway as raw
import render_3d_pullin_air_helium_continuous as continuous
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.spatial import cKDTree


LEVELS = (.75, .50, .25)
COLOURS = (raw.CYAN, np.array([.12, .82, .18]), np.array([.94, .10, .08]))
LABELS = [rf'$Y_{{\rm He}}={q:.2f}$ / $Y_{{\rm air}}={1-q:.2f}$' for q in LEVELS]


def fraction_field(air, helium, level):
    """Positive multiples of (1-q)*rhoHe-q*rhoAir, not mole fraction."""
    if level == .75: return helium-3*air
    if level == .50: return helium-air
    if level == .25: return 3*helium-air
    raise ValueError('This renderer uses the three specified quarter levels')


def extract_native_surface(phi, m):
    """Adjacent-LGL tetrahedra retain independent traces at DG faces."""
    k, n = m['k'], m['n']
    selected = (phi.min(axis=(3, 4, 5)) < 0) & (phi.max(axis=(3, 4, 5)) >= 0)
    ez, ey, ex = np.indices((k, k, k))
    selected &= (ex >= k//2) & (ey < k//2) & (ez >= k//2)
    cells = np.column_stack([ex[selected], ey[selected], ez[selected]])
    result = []
    for begin in range(0, len(cells), 256):
        ids = cells[begin:begin+256]
        values = phi[ids[:, 2], ids[:, 1], ids[:, 0]]
        coords = np.empty((*values.shape, 3))
        for a in range(3):
            shape = [len(ids), 1, 1, 1]; shape[3-a] = n
            x = -m['half']+m['h']*(ids[:, a, None]+(m['nodes']+1)/2)
            coords[..., a] = x.reshape(shape)
        vertices = np.stack([coords[:, dz:dz+n-1, dy:dy+n-1, dx:dx+n-1]
                             for dx, dy, dz in raw.CORNERS], axis=-2)
        signs = np.stack([values[:, dz:dz+n-1, dy:dy+n-1, dx:dx+n-1]
                          for dx, dy, dz in raw.CORNERS], axis=-1)
        active = (signs.min(axis=-1) < 0) & (signs.max(axis=-1) >= 0)
        for v, f in zip(vertices[active], signs[active]):
            for tet in raw.TETS:
                result.extend(raw.tetra_surface(v[list(tet)], f[list(tet)]))
    if not result: raise ValueError('No native isosurface found')
    return np.asarray(result)*1e3


def compare_half_surface(surface, old):
    a, b = surface.reshape(-1, 3), old.reshape(-1, 3)
    error = max(float(cKDTree(a).query(b)[0].max()), float(cKDTree(b).query(a)[0].max()))
    if len(surface) != len(old) or error > 1e-8:
        raise ValueError(f'Existing 50% contour changed: {len(surface)}, {len(old)}, {error} mm')
    return dict(triangle_count_unchanged=True, maximum_nearest_vertex_difference_mm=error)


def load_surfaces(run, row, original, args, radius_mm):
    identity = raw.fingerprint(run, row)+f':multilevel-v1:radius={radius_mm:.12g}'
    path = args.cache_dir/(row.stem+'.npz') if args.cache_dir else None
    if path and path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['fingerprint']) == identity:
                print('Using verified three-level cache:', row.stem, flush=True)
                return ({mode: [z[f'{mode}_{i}'] for i in range(3)] for mode in ('native', 'continuous')},
                        [z[f'normal_{i}'] for i in range(3)], json.loads(str(z['metrics'])))
    print('Reading both partial densities:', row.stem, flush=True)
    independent, shared, mass = continuous.read_reconstructed_fields(run, row, return_partial_densities=True)
    surfaces = {'native': [], 'continuous': []}; normals = []; metrics = dict(mass=mass, levels=[])
    for level in LEVELS:
        print(f'Extracting YHe={level:.2f}: {row.stem}', flush=True)
        native = (original['vertices'][original['plane_count']:].copy() if level == .5
                  else extract_native_surface(fraction_field(*independent, level), run.meta))
        phi = fraction_field(*shared, level)
        low, high = continuous.continuous_element_bounds(phi, run.meta)
        cg = continuous.extract_continuous_surface(phi, low, high, run.meta)
        native_topology, _ = continuous.topology_and_normals(native)
        topology, normal = continuous.topology_and_normals(cg)
        if topology['internal_open_edges'] or topology['nonmanifold_edges']:
            raise ValueError(f'Continuous YHe={level} is not watertight away from intended cuts: {topology}')
        level_metrics = dict(Y_He=level, Y_air=1-level, native=native_topology, continuous=topology)
        if level == .5:
            level_metrics['native_half_surface_baseline'] = compare_half_surface(native, original['vertices'][original['plane_count']:])
            if args.continuous_cache_dir:
                old_path = args.continuous_cache_dir/(row.stem+'.npz')
                if old_path.exists():
                    with np.load(old_path, allow_pickle=False) as old:
                        # Validate the existing reconstruction cache against source data.
                        table = continuous.pd.read_csv(run.folder/'pullin_0000_interface.csv', float_precision='round_trip')
                        direction = table[['direction_x', 'direction_y', 'direction_z']].to_numpy()
                        angular_hash = hashlib.sha256(direction.tobytes()+table.weight.to_numpy().tobytes()).hexdigest()
                        old_identity = raw.fingerprint(run, row)+':continuous-LGL-v1:'+angular_hash
                        if str(old['fingerprint']) != old_identity:
                            raise ValueError('Existing continuous cache is stale')
                        old_xyz = old['surface']
                        level_metrics['continuous_half_surface_baseline'] = compare_half_surface(cg, old_xyz)
        surfaces['native'].append(native); surfaces['continuous'].append(cg)
        normals.append(normal); metrics['levels'].append(level_metrics)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {f'{mode}_{i}': v for mode, arrays in surfaces.items() for i, v in enumerate(arrays)}
        payload.update({f'normal_{i}': v for i, v in enumerate(normals)})
        np.savez_compressed(path, fingerprint=identity, metrics=json.dumps(metrics), **payload)
    return surfaces, normals, metrics


def assemble(original, surfaces, normals=None, indices=(0, 1, 2)):
    n = original['plane_count']; selected = [surfaces[i] for i in indices]
    frame = dict(original)
    frame.update(vertices=np.concatenate([original['vertices'][:n], *selected]),
                 pressure=np.concatenate([original['pressure'][:n], np.zeros((sum(map(len, selected)), 3))]),
                 surface_count=sum(map(len, selected)),
                 surface_colours=np.concatenate([np.tile(COLOURS[i], (len(surfaces[i]), 1)) for i in indices]))
    if normals is not None:
        frame.update(surface_normals=np.concatenate([normals[i] for i in indices]), continuous_reconstruction=True)
    if not np.array_equal(frame['pressure'][:n], original['pressure'][:n]):
        raise ValueError('Pressure sections changed')
    return frame


def legend(fig, y=.035):
    fig.legend(handles=[Patch(facecolor=c, label=s) for c, s in zip(COLOURS, LABELS)],
               loc='lower center', bbox_to_anchor=(.5, y), ncol=3, frameon=False, fontsize=9)


def description(display):
    return ('Continuous display reconstruction; smooth normals; no vertex movement' if display == 'continuous'
            else 'Independent DG traces; adjacent-LGL tetrahedra; no geometric smoothing')


def save_frame(image, frame, limits, scale, output, args, display):
    fig = plt.figure(figsize=(9, 8.3))
    ax = fig.add_axes([.025, .12, .79, .74])
    ax.imshow(image, interpolation='nearest'); ax.axis('off'); raw.tripod(ax, args.camera, args.roll)
    raw.pressure_bar(fig, fig.add_axes([.845, .27, .03, .45]), limits)
    fig.text(.05, .95, f"Three composition surfaces + pressure · t={frame['time']*1e6:g} μs", fontsize=15)
    fig.text(.05, .907, description(display), fontsize=9, color='.3')
    fig.text(.05, .878, 'Shared saved-time pressure range' if scale == 'shared' else 'Independent saved-frame pressure range', fontsize=9, color='.3')
    legend(fig, .042)
    fig.text(.5, .018, 'Fixed surface colours identify composition; the colour bar applies only to pressure sections.',
             ha='center', fontsize=8)
    path = output/f"pullin_three_levels_{frame['index']:04d}_{scale}.png"
    fig.savefig(path, dpi=args.dpi, facecolor='white'); plt.close(fig)


def save_montage(images, frames, ranges, scale, output, args, display):
    rows = (len(frames)+3)//3
    fig, axes = plt.subplots(rows, 3, figsize=(14, 5.05*rows), squeeze=False)
    fig.subplots_adjust(left=.015, right=.98, top=.85, bottom=.10, wspace=.025, hspace=.12)
    for ax, image, frame, limits in zip(axes.flat, images, frames, ranges):
        if scale == 'local':
            b = ax.get_position(); ax.set_position([b.x0, b.y0, .78*b.width, b.height])
            raw.pressure_bar(fig, fig.add_axes([b.x0+.84*b.width, b.y0+.24*b.height, .035*b.width, .46*b.height]), limits)
        ax.imshow(image, interpolation='nearest'); ax.axis('off')
        ax.set_title(f"t={frame['time']*1e6:g} μs", fontsize=13)
        raw.tripod(ax, args.camera, args.roll)
    for ax in axes.flat[len(frames):]: ax.axis('off')
    if scale == 'shared':
        raw.pressure_bar(fig, axes.flat[len(frames)].inset_axes([.12, .2, .07, .65]), ranges[0])
    fig.text(.04, .966, f'Pullin {args.run.name} · three composition surfaces + pressure', fontsize=18)
    fig.text(.04, .929, description(display), fontsize=10, color='.3')
    fig.text(.04, .904, 'Shared pressure scale across saved times' if scale == 'shared'
             else 'Independent saved-frame pressure scales; compare each colour bar', fontsize=10, color='.3')
    legend(fig, .037)
    fig.text(.5, .018, 'Opaque surfaces with depth-tested occlusion · fixed view and geometry scale · actual saved times only',
             ha='center', fontsize=9)
    path = output/f'pullin_three_levels_evolution_{scale}.png'
    fig.savefig(path, dpi=args.dpi, facecolor='white'); plt.close(fig)
    print('Saved', path.name, display, flush=True)


def save_separate(original, surfaces, normals, limits, output, args, display, radius_mm):
    """Expose occluded levels without transparency, geometry offsets or scaling."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.8))
    fig.subplots_adjust(left=.01, right=.91, top=.77, bottom=.11, wspace=.01)
    for i, ax in enumerate(axes):
        frame = assemble(original, surfaces, normals, (i,))
        buffers = raw.rasterize(frame, radius_mm, args.pixels, args.camera, args.roll)
        ax.imshow(raw.colour_image(buffers, limits), interpolation='nearest'); ax.axis('off')
        ax.set_title(LABELS[i], fontsize=11); raw.tripod(ax, args.camera, args.roll)
    raw.pressure_bar(fig, fig.add_axes([.93, .23, .018, .39]), limits)
    fig.text(.035, .95, f"Individual surfaces · t={original['time']*1e6:g} μs", fontsize=17)
    fig.text(.035, .892, description(display), fontsize=10, color='.3')
    fig.text(.035, .842, 'Same field, camera, geometry scale and pressure range; each panel exposes one composition level.', fontsize=10)
    fig.text(.5, .04, 'No artificial separation or geometric smoothing; surface separation depends on reconstruction and mesh resolution.',
             ha='center', fontsize=9)
    path = output/f"pullin_three_levels_separate_{original['index']:04d}.png"
    fig.savefig(path, dpi=args.dpi, facecolor='white'); plt.close(fig)
    print('Saved', path.name, display, flush=True)


def write_reports(run, output, args, display, reports, limits, radius_mm):
    command = [sys.executable, str(Path(__file__).resolve()), str(args.run.resolve()),
               '--output-root', str(args.run.resolve()/'plots'), '--display', display,
               '--times-us', *map(str, args.times_us), '--pixels', str(args.pixels), '--dpi', str(args.dpi),
               '--camera', *map(str, args.camera), '--roll', str(args.roll), '--radius-r0', str(args.radius_r0)]
    (output/'render_command.txt').write_text(shlex.join(command)+'\n')
    summary = dict(source=str(run.folder.resolve()), display=display,
                   levels=[dict(Y_He=q, Y_air=1-q, colour=c.tolist()) for q, c in zip(LEVELS, COLOURS)],
                   contour_equation='(1-YHe)*rho_helium - YHe*rho_air = 0; mass fraction, not mole fraction',
                   pressure_shared_range_Pa=limits, display_disk_radius_mm=radius_mm,
                   camera=args.camera, roll_degrees=args.roll, raster_pixels=args.pixels,
                   geometry_smoothing=False, geometry_scale_factor=1,
                   pressure_sections='Unchanged native y=0 negative trace and z=0 positive trace',
                   occlusion='Opaque per-pixel orthographic depth buffer; no layer displacement or transparency',
                   frames=reports, png_files=sorted(p.name for p in output.glob('*.png')))
    (output/'render_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    text = f'''# 三层组分等值面 / {args.run.name} / {display}

从真实保存的三维偏密度场提取同一混合层的三个质量分数等值面，与原有两个正交压力切面叠加。没有合成时刻，也没有改动求解器或流场文件。原来的50%单层图保留。

| 固定曲面颜色 | 氦质量分数 YHe | 重组分空气质量分数 Yair |
|---|---|---|
| 青色 | 0.75 | 0.25 |
| 绿色 | 0.50 | 0.50 |
| 红色 | 0.25 | 0.75 |

本例氦在内、空气在外，较外侧的红面通常遮挡内侧绿、青面；不强行错开曲面、不放大厚度、不使用透明度改变遮挡。`separate`初、末三联图逐层显示，可检查三层在同一相机、同一尺度下的位置。它们不是三道独立材料膜。

方法：{description(display)}。各相邻LGL小六面体分为6个四面体，线性提取等值面。native保留单元面两侧独立DG迹；continuous先按物理LGL求积权重平均共享节点的两种偏密度，再提取等值面，只平滑光照法向，不移动顶点。这是显示重构，不是原始DG多项式加密采样，也没有重新启用已撤销的高阶采样方案。

压力切面保留原始DG迹和数值。两个固定圆盘位于y=0和z=0，显示半径{radius_mm:g} mm，不代表激波或材料边界；保留x≥0、y≤0、z≥0的一个八分体。曲面颜色只表示组成，压力色标只适用于平面。shared共用{limits[0]:.7g}–{limits[1]:.7g} Pa范围，local逐帧独立范围。

三层分离可辅助展示0.25–0.75组分过渡，但包含网格、界面初始化、数值耗散和显示重构的影响，不能仅凭图面距离判定真实扩散厚度。细小结构不能超出保存数据的分辨能力。

`render_summary.json`包含每层三角形数、内部开边、非流形边、偏密度LGL积分核对，以及50%面与原有结果的一致性检查。法向平滑的顶点位移严格为0。PNG只使用实际保存的{', '.join(f'{t:g}' for t in args.times_us)} μs；无额外矢量图。

脚本：`{Path(__file__).resolve()}`。优先查看`pullin_three_levels_evolution_local.png`和`pullin_three_levels_evolution_shared.png`。
'''
    (output/'README.md').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--original-cache-dir', type=Path)
    parser.add_argument('--continuous-cache-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--display', choices=['native', 'continuous', 'both'], default='both')
    parser.add_argument('--montages-only', action='store_true', help='Refresh montage layout using the same source geometry')
    parser.add_argument('--times-us', nargs='+', type=float, default=[0, 10, 20, 30, 40])
    parser.add_argument('--pixels', type=int, default=1200)
    parser.add_argument('--dpi', type=int, default=190)
    parser.add_argument('--camera', nargs=3, type=float, default=[-1.6, -2.8, 1.8])
    parser.add_argument('--roll', type=float, default=-5)
    parser.add_argument('--radius-r0', type=float, default=1.8)
    args = parser.parse_args()
    if args.pixels < 200 or args.dpi < 60 or args.radius_r0 <= 1: parser.error('Invalid display parameters')
    if len(args.times_us) != len(set(args.times_us)): parser.error('Duplicate requested times')
    root = args.output_root or args.run/'plots'
    run = raw.base.Run.load(args.run, root, args.dpi)
    radius_mm = run.meta['radius']*args.radius_r0*1e3
    if radius_mm > run.meta['half']*1e3: parser.error('Display disks leave the cube')
    rows = []
    for t in args.times_us:
        selected = run.samples[(run.samples.vtk_written == 1) & np.isclose(run.samples.time*1e6, t, atol=1e-7, rtol=0)]
        if len(selected) != 1: parser.error(f'No actual saved volume at {t:g} μs')
        rows.append(next(selected.itertuples(index=False)))
    originals = [raw.read_frame(run, row, radius_mm, args.original_cache_dir) for row in rows]
    limits = [min(f['report']['global_field_extrema']['pressure'][0] for f in originals),
              max(f['report']['global_field_extrema']['pressure'][1] for f in originals)]
    modes = ['native', 'continuous'] if args.display == 'both' else [args.display]
    state = {}
    for mode in modes:
        output = root/('pressure_cutaway_three_levels' if mode == 'native' else 'pressure_cutaway_continuous_three_levels')
        output.mkdir(parents=True, exist_ok=True)
        state[mode] = dict(output=output, images={'shared': [], 'local': []}, ranges={'shared': [], 'local': []}, frames=[], reports=[])
    for j, (row, original) in enumerate(zip(rows, originals)):
        surfaces, normals, metrics = load_surfaces(run, row, original, args, radius_mm)
        for mode in modes:
            s = state[mode]; nn = normals if mode == 'continuous' else None
            frame = assemble(original, surfaces[mode], nn)
            print('Rasterizing', mode, f'{row.time*1e6:g} μs', flush=True)
            buffers = raw.rasterize(frame, radius_mm, args.pixels, args.camera, args.roll)
            for scale in ('shared', 'local'):
                norm = limits if scale == 'shared' else original['report']['global_field_extrema']['pressure']
                image = raw.colour_image(buffers, norm)
                s['images'][scale].append(image); s['ranges'][scale].append(norm)
                if not args.montages_only:
                    save_frame(image, frame, norm, scale, s['output'], args, mode)
            s['frames'].append(dict(index=frame['index'], time=frame['time']))
            s['reports'].append(dict(index=int(row.index), time_us=float(row.time*1e6), metrics=metrics,
                                     source_fingerprint=raw.fingerprint(run, row), pressure_triangles=frame['plane_count'],
                                     pressure_values_unchanged=True))
            if not args.montages_only and j in (0, len(rows)-1):
                save_separate(original, surfaces[mode], nn, original['report']['global_field_extrema']['pressure'],
                              s['output'], args, mode, radius_mm)
    for mode, s in state.items():
        for scale in ('shared', 'local'):
            save_montage(s['images'][scale], s['frames'], s['ranges'][scale], scale, s['output'], args, mode)
        write_reports(run, s['output'], args, mode, s['reports'], limits, radius_mm)
        print('Completed', s['output'], 'PNGs:', len(list(s['output'].glob('*.png'))), flush=True)


if __name__ == '__main__': main()
