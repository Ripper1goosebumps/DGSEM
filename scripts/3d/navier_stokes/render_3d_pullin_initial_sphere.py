#!/usr/bin/env python3
"""Render complete green initial Pullin interfaces from saved data, PNG only.

The prescribed angular surface and the initial DG volume reconstruction are
distinct outputs. No CFD calculation, geometry amplification or mesh smoothing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shlex
import sys

import render_3d_pullin_air_helium_continuous as continuous
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, PngImagePlugin
from scipy.spatial import ConvexHull


def angular_statistics(table):
    radius = table.radius.to_numpy()*1e3
    weight = table.weight.to_numpy()
    mean = float(np.average(radius, weights=weight))
    return dict(mean_radius_mm=mean,
                angular_radius_rms_mm=float(np.sqrt(np.average((radius-mean)**2, weights=weight))),
                min_radius_mm=float(radius.min()), max_radius_mm=float(radius.max()))


def geometry_statistics(vertices):
    cross = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
    return dict(area_mm2=float(np.linalg.norm(cross, axis=1).sum()/2),
                enclosed_mesh_volume_m3=float(np.einsum('ij,ij->', vertices[:, 0],
                    np.cross(vertices[:, 1], vertices[:, 2]))/6*1e-9),
                vertex_radius_range_mm=[float(np.linalg.norm(vertices, axis=-1).min()),
                                        float(np.linalg.norm(vertices, axis=-1).max())])


def prescribed_mesh(table):
    directions = table[['direction_x', 'direction_y', 'direction_z']].to_numpy()
    xyz = table[['x', 'y', 'z']].to_numpy()*1e3
    if not np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=1e-12):
        raise ValueError('Non-unit angular directions')
    if not np.allclose(xyz, directions*table.radius.to_numpy()[:, None]*1e3, rtol=0, atol=1e-10):
        raise ValueError('Saved initial coordinates do not match radii')
    # The hull supplies angular connectivity ONLY, before mapping the given radii.
    # It does not form the convex hull of the perturbed physical coordinates.
    faces = ConvexHull(directions).simplices
    vertices = xyz[faces]
    normal = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
    reverse = np.einsum('ij,ij->i', normal, vertices.mean(axis=1)) < 0
    vertices[reverse] = vertices[reverse][:, [0, 2, 1]]
    return vertices


def load_geometry(run, row, table, cache_path):
    fingerprint = continuous.raw.fingerprint(run, row)+':full-initial-sphere-v1:'
    fingerprint += hashlib.sha256((run.folder/'initial_interface_surface.csv').read_bytes()).hexdigest()
    if cache_path and cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            if str(data['fingerprint']) == fingerprint:
                print('Using source-verified full-sphere geometry cache', flush=True)
                return (data['actual'], data['actual_normals'], data['prescribed'],
                        data['prescribed_normals'], json.loads(str(data['report'])))
    print('Reading saved t=0 air/helium partial densities', flush=True)
    original, phi, mass = continuous.read_reconstructed_fields(run, row)
    del original
    low, high = continuous.continuous_element_bounds(phi, run.meta)
    actual = continuous.extract_continuous_surface(phi, low, high, run.meta, octant=False)
    del phi, low, high
    gc.collect()
    actual_topology, actual_normals = continuous.topology_and_normals(actual)
    prescribed = prescribed_mesh(table)
    prescribed_topology, prescribed_normals = continuous.topology_and_normals(prescribed)
    for topology in [actual_topology, prescribed_topology]:
        if topology['open_edges'] or topology['nonmanifold_edges'] or topology['connected_components'] != 1:
            raise ValueError(f'Expected one closed manifold sphere: {topology}')
    report = dict(source_fingerprint=fingerprint, LGL_partial_density_mass_check=mass,
                  actual_topology=actual_topology, prescribed_topology=prescribed_topology,
                  actual_geometry=geometry_statistics(actual), prescribed_geometry=geometry_statistics(prescribed))
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, fingerprint=fingerprint, actual=actual, actual_normals=actual_normals,
                            prescribed=prescribed, prescribed_normals=prescribed_normals, report=json.dumps(report))
    print('Closed full surfaces:', actual_topology['triangles'], '/', prescribed_topology['triangles'],
          'triangles (DG reconstruction / prescribed)', flush=True)
    return actual, actual_normals, prescribed, prescribed_normals, report


def rasterize(vertices, normals, pixels, supersample, camera, roll, radius_mm, *, two_sided=False, material_colour=None):
    eye, right, up = continuous.raw.view_basis(camera, roll)
    raster_size = pixels*supersample
    span = 2*radius_mm*1.075
    face_normal = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
    keep = np.ones(len(vertices), dtype=bool) if two_sided else face_normal@eye > 1e-14
    vertices, normals = vertices[keep], normals[keep]
    screen = np.stack([(vertices@right/span+.5)*raster_size,
                       (.5-vertices@up/span)*raster_size], axis=-1)
    z = vertices@eye
    depth = np.full((raster_size, raster_size), -np.inf)
    image = np.ones((raster_size, raster_size, 3), dtype=np.float32)
    light = .8*eye-.45*right+.65*up
    light /= np.linalg.norm(light)
    fill = .8*eye+.6*right-.3*up
    fill /= np.linalg.norm(fill)
    halfway = eye+light
    halfway /= np.linalg.norm(halfway)
    green = np.array([.018, .96, .008]) if material_colour is None else np.asarray(material_colour)
    for triangle, heights, vertex_normals in zip(screen, z, normals):
        low = np.maximum(np.floor(triangle.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(triangle.max(axis=0)).astype(int), raster_size-1)
        if np.any(low > high):
            continue
        (x0, y0), (x1, y1), (x2, y2) = triangle
        denominator = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(denominator) < 1e-10:
            continue
        xx, yy = np.meshgrid(np.arange(low[0], high[0]+1)+.5,
                             np.arange(low[1], high[1]+1)+.5)
        a = ((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/denominator
        b = ((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/denominator
        c = 1-a-b
        heights = a*heights[0]+b*heights[1]+c*heights[2]
        region = np.s_[low[1]:high[1]+1, low[0]:high[0]+1]
        visible = (a >= -1e-9)&(b >= -1e-9)&(c >= -1e-9)&(heights >= depth[region]-1e-10)
        if not np.any(visible):
            continue
        depth[region][visible] = heights[visible]
        interpolated = (a[visible, None]*vertex_normals[0]+b[visible, None]*vertex_normals[1]
                        +c[visible, None]*vertex_normals[2])
        interpolated /= np.maximum(np.linalg.norm(interpolated, axis=1, keepdims=True), 1e-30)
        if two_sided:
            interpolated *= np.where(interpolated@eye < 0, -1., 1.)[:, None]
        intensity = (.28+.58*np.maximum(interpolated@light, 0)
                     +.14*np.maximum(interpolated@fill, 0))
        specular = .065*np.maximum(interpolated@halfway, 0)**36
        image[region][visible] = np.clip(green*intensity[:, None]+specular[:, None], 0, 1)
    result = Image.fromarray(np.rint(image*255).astype(np.uint8))
    if supersample > 1:
        result = result.resize((pixels, pixels), Image.Resampling.LANCZOS)
    return result


def save_clean(image, path, description, dpi):
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text('Description', description)
    metadata.add_text('Geometry scale factor', '1; no vertex smoothing or artificial roughness')
    image.save(path, pnginfo=metadata, dpi=(dpi, dpi))
    print('Saved', path.name, flush=True)


def save_annotated(actual, prescribed, dg, run):
    fig, ax = plt.subplots(figsize=(8, 8.7))
    fig.subplots_adjust(left=.025, right=.975, bottom=.105, top=.9)
    ax.imshow(actual, interpolation='nearest')
    ax.axis('off')
    fig.suptitle('Pullin air–helium: initial 3D interface', fontsize=16, y=.965)
    fig.text(.5, .918, 't = 0 μs  ·  YHe = 0.5  ·  complete surface', ha='center', fontsize=11)
    fig.text(.5, .061, f'Saved {run.meta["k"]}³ DG volume, N={run.meta["degree"]}  ·  continuous display reconstruction',
             ha='center', fontsize=9)
    fig.text(.5, .028, 'Green identifies the material surface; geometry amplitude ×1; white background.',
             ha='center', fontsize=8, color='.35')
    fig.savefig(run.output/'pullin_initial_sphere_annotated.png', dpi=run.dpi, facecolor='white')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.8))
    fig.subplots_adjust(left=.01, right=.99, top=.82, bottom=.14, wspace=.02)
    for ax, image, title in zip(axes, [prescribed, dg, actual],
            ['Prescribed initial surface\nSaved angular geometry',
             f"Raw numerical contour\n{run.meta['contour']} angular samples",
             'Initial DG volume\nContinuous display reconstruction']):
        ax.imshow(image, interpolation='nearest')
        ax.axis('off')
        ax.set_title(title, fontsize=13, pad=10)
    fig.suptitle('Initial material interface · t = 0 μs', y=.97, fontsize=19)
    fig.text(.5, .918, 'Same view, lighting and physical scale · green: equal mass fractions', ha='center', fontsize=11)
    fig.text(.5, .083, 'Left: prescribed geometry. Middle: solver contour CSV. Right: shared-node display of saved partial densities.',
             ha='center', fontsize=9)
    fig.text(.5, .045, 'The prescribed geometry and projected numerical initial state are distinct. No geometry amplification or vertex smoothing.',
             ha='center', fontsize=9, color='.3')
    fig.savefig(run.output/'pullin_initial_sphere_comparison.png', dpi=run.dpi, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--cache-path', type=Path)
    parser.add_argument('--pixels', type=int, default=1800)
    parser.add_argument('--supersample', type=int, default=2)
    parser.add_argument('--dpi', type=int, default=200)
    parser.add_argument('--camera', type=float, nargs=3, default=[-1.6, -2.8, 1.8])
    parser.add_argument('--roll', type=float, default=-5)
    args = parser.parse_args()
    if args.pixels < 200 or args.supersample not in [1, 2, 3] or args.dpi < 60:
        parser.error('Invalid raster parameters')
    if np.linalg.norm(args.camera[:2]) == 0:
        parser.error('Camera must have a nonzero xy component')
    output = args.output_dir or args.run/'plots'/'initial_sphere'
    run = continuous.raw.base.Run.load(args.run, output, args.dpi)
    rows = run.samples[(run.samples.vtk_written == 1)&np.isclose(run.samples.time, 0, rtol=0, atol=1e-16)]
    if len(rows) != 1:
        parser.error('One actual t=0 saved volume is required')
    row = next(rows.itertuples(index=False))
    table = pd.read_csv(run.folder/'initial_interface_surface.csv', float_precision='round_trip')
    if len(table) != run.meta['polar']*run.meta['azimuthal']:
        raise ValueError('Incomplete saved prescribed surface')
    actual, normals, prescribed, prescribed_normals, report = load_geometry(run, row, table, args.cache_path)
    dg_table = run.surfaces[row.index]
    if not (dg_table.valid == 1).all():
        raise ValueError('Cannot form a closed angular DG surface when contour rays are missing')
    dg = prescribed_mesh(dg_table)
    dg_topology, dg_normals = continuous.topology_and_normals(dg)
    print('Rasterizing full t=0 surfaces', flush=True)
    actual_image = rasterize(actual, normals, args.pixels, args.supersample, args.camera, args.roll,
                             run.meta['radius']*1e3)
    prescribed_image = rasterize(prescribed, prescribed_normals, args.pixels, args.supersample,
                                 args.camera, args.roll, run.meta['radius']*1e3)
    dg_image = rasterize(dg, dg_normals, args.pixels, args.supersample,
                         args.camera, args.roll, run.meta['radius']*1e3)
    for name, image, description in [
            ('pullin_initial_sphere_vtu_continuous.png', actual_image,
             't=0 actual saved DG volume, quadrature-weighted continuous display; rho_He-rho_air=0; YHe=0.5'),
            ('pullin_initial_sphere_prescribed.png', prescribed_image,
             'Saved prescribed initial surface from initial_interface_surface.csv; not the projected DG volume'),
            ('pullin_initial_sphere_raw_dg.png', dg_image,
             f"Solver {run.meta['contour']} contour; triangulated angular samples, no shared-node averaging")]:
        save_clean(image, output/name, description, args.dpi)
    save_annotated(actual_image, prescribed_image, dg_image, run)
    report.update(source=str(run.folder.resolve()), actual_time_s=float(row.time),
                  initial_volume_stem=row.stem, nominal_radius_mm=run.meta['radius']*1e3,
                  original_angular_grid=[run.meta['polar'], run.meta['azimuthal']],
                  prescribed_angular_statistics=angular_statistics(table),
                  original_DG_angular_statistics=angular_statistics(run.surfaces[row.index]),
                  raw_contour_method=run.meta['contour'], raw_contour_topology=dg_topology,
                  prescribed_connectivity='Convex hull of unit directions, mapped to original saved physical coordinates; no added vertices',
                  interface='rho_helium-rho_air=0 (YHe=0.5 mass fraction)',
                  camera_toward_viewer=args.camera, roll_degrees=args.roll,
                  camera='Orthographic; same view and physical scale for both surfaces',
                  raster_pixels=args.pixels, antialias_supersample=args.supersample,
                  geometry_scale_factor=1, vertex_position_smoothing=False,
                  material='Fixed green; vertex-normal lighting only; not pressure or composition magnitude',
                  png_files=sorted(p.name for p in output.glob('*.png')))
    (output/'render_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    command = [sys.executable, str(Path(__file__).resolve()), str(args.run.resolve()),
               '--output-dir', str(args.run.resolve()/'plots'/'initial_sphere'),
               '--pixels', str(args.pixels), '--supersample', str(args.supersample), '--dpi', str(args.dpi),
               '--camera', *map(str, args.camera), '--roll', str(args.roll)]
    (output/'render_command.txt').write_text(' '.join(shlex.quote(s) for s in command)+'\n')
    mass_change = max(abs(x) for x in report['LGL_partial_density_mass_check']['LGL_mass_relative_change_due_to_reconstruction'])
    (output/'README.md').write_text(f'''# Pullin 初始完整三维球面

以用户附件的绿色、白底和表面光照为呈现参考，绘制本批 t=0 初始状态。采用同一正交相机、同一物理尺度，几何幅度×1。只读已有数据，仅生成PNG；没有运行CFD、修改求解器或输入数据。

- `pullin_initial_sphere_vtu_continuous.png`：**实际保存的三维初始场**，完整YHe=0.5材料面。复用连续重构脚本，按物理LGL求积权重统一共享节点上的空气/氦偏密度，随后用相邻LGL小六面体的6四面体分片线性提取。从完整球面提取，没有八分体复制或径向拟合。重构保持全局LGL求积质量，相对变化最大{mass_change:.6g}；会改变局部界面位置，口径与此前 `pressure_cutaway_continuous` 一致。
- `pullin_initial_sphere_prescribed.png`：**给定的初始扰动几何**，来自 `initial_interface_surface.csv`，不是投影后的三维初值。连接原{run.meta['polar']}×{run.meta['azimuthal']}角向采样点；只对单位方向求凸包以建立球面拓扑，然后映射回文件中的原始坐标，并非对物理曲面求凸包。极区小帽也只连接原有采样点，没有补充新半径或球谐细节。
- `pullin_initial_sphere_annotated.png`：三维初始场版本，附时间、网格和重构标识。
- `pullin_initial_sphere_raw_dg.png`：求解器角向射线CSV，方法为{run.meta['contour']}，按角向点连接三角面。没有跨单元平均；仍有角向采样和三角面显示误差，并非体场所有等值面分支。
- `pullin_initial_sphere_comparison.png`：给定几何、原始数值轮廓、连续显示三者同视角并列。

表面颜色固定为绿色，不是压力或组分数值色标。面积加权顶点法向、弱高光和{args.supersample}×像素超采样仅用于光照及边缘抗锯齿，没有移动曲面顶点、几何平滑、人工粗糙度或放大扰动。

本批名义R0={run.meta['radius']*1e3:g} mm，网格{run.meta['k']}³、N={run.meta['degree']}。给定几何与投影后的初始界面原本就不同；绿球不能用来声称粗网格已经保留了论文图中的所有小尺度纹理。定量失稳分析仍以原始数值场和原始角向统计为准。

曲面连通性、开边数、质量检查、三角形数、表面积、网格包围体积及原始角向统计见 `render_summary.json`。其中网格包围体积不是氦组分质量，也不是气体的 ∫XHe dV。

脚本：`{Path(__file__).resolve()}`；复现命令见 `render_command.txt`。原有图不覆盖，不生成矢量图。
''')
    print(json.dumps({k: report[k] for k in ['actual_topology', 'prescribed_topology',
                                             'prescribed_angular_statistics', 'original_DG_angular_statistics']}, indent=2), flush=True)
    print('Completed:', output, flush=True)


if __name__ == '__main__':
    main()
