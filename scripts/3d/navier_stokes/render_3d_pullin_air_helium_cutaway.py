#!/usr/bin/env python3
"""Pressure section disks and a native YHe=0.5 interface octant, PNG only.

Uses saved MPI VTU and the existing Pullin field validator. The interface is
extracted independently within each LGL subcell by marching tetrahedra.
An orthographic CPU z-buffer preserves pressure interpolation and occlusion.
No new CFD states, global grid resampling, smoothing or dependency installs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

import plot_3d_pullin_air_helium_implosion_mpi as base
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import ScalarFormatter
import numpy as np

TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6),
        (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
           (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CYAN = np.array([.24, .81, .88])


def tetra_surface(x, f):
    inside = np.flatnonzero(f >= 0)
    outside = np.flatnonzero(f < 0)
    if not len(inside) or not len(outside): return []
    def point(a, b):
        fraction = f[a]/(f[a]-f[b])
        return x[a]+fraction*(x[b]-x[a])
    if len(inside) == 1:
        triangles = [np.array([point(inside[0], b) for b in outside])]
    elif len(outside) == 1:
        triangles = [np.array([point(a, outside[0]) for a in inside])]
    else:
        a, b = inside; c, d = outside
        p, q, r, s = point(a, c), point(a, d), point(b, c), point(b, d)
        triangles = [np.array([p, q, s]), np.array([p, s, r])]
    outward = x[outside].mean(axis=0)-x[inside].mean(axis=0)
    result = []
    for triangle in triangles:
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        if np.linalg.norm(normal) < 1e-20: continue
        if normal@outward < 0: triangle = triangle[[0, 2, 1]]
        result.append(triangle)
    return result


def clip_polygon(vertices, normal, bound):
    result = []
    previous = vertices[-1]
    d0 = previous[:3]@normal-bound
    for current in vertices:
        d1 = current[:3]@normal-bound
        if (d0 <= 1e-10) != (d1 <= 1e-10):
            result.append(previous+(current-previous)*np.clip(d0/(d0-d1), 0, 1))
        if d1 <= 1e-10: result.append(current)
        previous, d0 = current, d1
    return result


def pressure_disk(coordinates, pressure, n, radius_mm, wall):
    """Clip native element-local triangles, carrying affine pressure values."""
    local = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i
            local.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
    local = np.array(local)
    xyz = coordinates[:, local].reshape(-1, 3, 3)*1e3
    values = pressure[:, local].reshape(-1, 3)
    retained = (xyz[..., 0].min(axis=1) >= -1e-8) & (xyz[..., 1].max(axis=1) <= 1e-8) & (xyz[..., 2].min(axis=1) >= -1e-8)
    xyz, values = xyz[retained], values[retained]
    a, b = xyz[..., 0], xyz[..., 2] if wall else -xyz[..., 1]
    r2 = a*a+b*b
    divisions = 96
    delta = np.pi/(2*divisions)
    apothem = radius_mm*np.cos(delta/2)
    full = r2.max(axis=1) <= apothem**2
    result_xyz, result_p = [xyz[full]], [values[full]]
    near = (~full) & (a.min(axis=1)**2+b.min(axis=1)**2 < radius_mm**2)
    theta = (np.arange(divisions)+.5)*delta
    normals = (np.c_[np.cos(theta), np.zeros(divisions), np.sin(theta)] if wall
               else np.c_[np.cos(theta), -np.sin(theta), np.zeros(divisions)])
    for triangle, p in zip(xyz[near], values[near]):
        polygon = list(np.c_[triangle, p])
        for normal in normals:
            if not polygon: break
            polygon = clip_polygon(polygon, normal, apothem)
        for j in range(1, len(polygon)-1):
            data = np.array([polygon[0], polygon[j], polygon[j+1]])
            if np.linalg.norm(np.cross(data[1, :3]-data[0, :3], data[2, :3]-data[0, :3])) > 1e-12:
                result_xyz.append(data[None, :, :3]); result_p.append(data[None, :, 3])
    return np.concatenate(result_xyz), np.concatenate(result_p)


class Collector:
    def __init__(self, run):
        self.run = run
        self.wall_xyz, self.wall_p = [], []
        self.floor_xyz, self.floor_p = [], []
        self.surface = []

    def __call__(self, coords, fields, ids):
        m = self.run.meta; n, k = m['n'], m['k']
        # Kept octant: x>=0, y<=0, z>=0. Both cut planes use its interior trace.
        wall = (ids[:, 1] == k//2-1, slice(None), -1, slice(None))
        floor = (ids[:, 2] == k//2, 0, slice(None), slice(None))
        self.wall_xyz.append(coords[wall].reshape(-1, n*n, 3).copy())
        self.wall_p.append(fields['pressure'][wall].reshape(-1, n*n).copy())
        self.floor_xyz.append(coords[floor].reshape(-1, n*n, 3).copy())
        self.floor_p.append(fields['pressure'][floor].reshape(-1, n*n).copy())
        phi = fields['rho_helium']-fields['rho_air']
        selected = (ids[:, 0] >= k//2) & (ids[:, 1] < k//2) & (ids[:, 2] >= k//2)
        selected &= (phi.min(axis=(1, 2, 3)) < 0) & (phi.max(axis=(1, 2, 3)) >= 0)
        if not np.any(selected): return
        x, f = coords[selected], phi[selected]
        vertices = np.stack([x[:, dz:dz+n-1, dy:dy+n-1, dx:dx+n-1] for dx, dy, dz in CORNERS], axis=-2)
        signs = np.stack([f[:, dz:dz+n-1, dy:dy+n-1, dx:dx+n-1] for dx, dy, dz in CORNERS], axis=-1)
        active = (signs.min(axis=-1) < 0) & (signs.max(axis=-1) >= 0)
        for points, value in zip(vertices[active], signs[active]):
            for tet in TETS:
                self.surface.extend(tetra_surface(points[list(tet)], value[list(tet)]))

    def finish(self, radius_mm):
        n = self.run.meta['n']
        wall, wall_p = pressure_disk(np.concatenate(self.wall_xyz), np.concatenate(self.wall_p), n, radius_mm, True)
        floor, floor_p = pressure_disk(np.concatenate(self.floor_xyz), np.concatenate(self.floor_p), n, radius_mm, False)
        surface = np.asarray(self.surface)*1e3
        if surface.ndim != 3 or len(surface) == 0: raise ValueError('No native material interface was found')
        return np.concatenate([wall, floor, surface]), np.concatenate([wall_p, floor_p, np.zeros((len(surface), 3))]), len(wall)+len(floor), len(surface)


def fingerprint(run, row):
    pvtu = run.folder/(row.stem+'.pvtu')
    digest = hashlib.sha256(str(pvtu.resolve()).encode()+pvtu.read_bytes()+(run.folder/'run_parameters.txt').read_bytes())
    for p in ET.parse(pvtu).getroot().findall('.//Piece'):
        path = pvtu.with_name(p.get('Source')); stat = path.stat()
        digest.update(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def read_frame(run, row, radius_mm, cache_dir):
    identity = fingerprint(run, row)+f':v2-face-consistent:radius={radius_mm:.12g}'
    path = cache_dir/(row.stem+'.npz') if cache_dir else None
    if path and path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache['fingerprint']) == identity:
                print('Using verified geometry cache:',row.stem,flush=True)
                return dict(index=int(row.index), time=float(row.time), vertices=cache['vertices'], pressure=cache['pressure'],
                            plane_count=int(cache['plane_count']), surface_count=int(cache['surface_count']), report=json.loads(str(cache['report'])))
    collector = Collector(run)
    snapshot = base.read_native_snapshot(run, row, {}, element_callback=collector)
    xyz, p, plane_count, surface_count = collector.finish(radius_mm)
    frame = dict(index=int(row.index), time=float(row.time), vertices=xyz, pressure=p,
                 plane_count=plane_count, surface_count=surface_count, report=snapshot['report'])
    if path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, fingerprint=identity, vertices=xyz, pressure=p, plane_count=plane_count,
                            surface_count=surface_count, report=json.dumps(frame['report']))
    print(f'Extracted {row.stem}: {plane_count} pressure triangles, {surface_count} native interface triangles',flush=True)
    return frame


def view_basis(camera, roll):
    eye = np.asarray(camera, dtype=float)
    eye /= np.linalg.norm(eye)
    right = np.cross(-eye, [0., 0., 1.]); right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    angle = np.deg2rad(roll)
    return eye, np.cos(angle)*right+np.sin(angle)*up, -np.sin(angle)*right+np.cos(angle)*up


def rasterize(frame, radius_mm, pixels, camera, roll):
    eye, right, up = view_basis(camera, roll)
    def extent(v):
        b = v*np.asarray(frame.get('octant_signs', [1., -1., 1.]))
        return -radius_mm*np.linalg.norm(np.minimum(b, 0)), radius_mm*np.linalg.norm(np.maximum(b, 0))
    if 'view_bounds' in frame:
        lo, hi = np.asarray(frame['view_bounds'])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        ulo, uhi = (corners@right).min(), (corners@right).max()
        vlo, vhi = (corners@up).min(), (corners@up).max()
    else:
        ulo, uhi = extent(right); vlo, vhi = extent(up)
    span = max(uhi-ulo, vhi-vlo)*1.06
    uc, vc = (ulo+uhi)/2, (vlo+vhi)/2
    umin, vmax = uc-span/2, vc+span/2
    vertices = frame['vertices']
    u, v = vertices@right, vertices@up
    screen = np.stack([(u-umin)/span*(pixels-1), (vmax-v)/span*(pixels-1)], axis=-1)
    depth_values = vertices@eye
    depth = np.full((pixels, pixels), -np.inf)
    pressure = np.full((pixels, pixels), np.nan)
    material = np.zeros((pixels, pixels), dtype=bool)
    colour = np.ones((pixels, pixels, 3), dtype=np.float32)
    light = np.array([-.35, -.7, 1.]); light /= np.linalg.norm(light)
    for i, (triangle, z) in enumerate(zip(screen, depth_values)):
        low = np.maximum(np.floor(triangle.min(axis=0)).astype(int), 0)
        high = np.minimum(np.ceil(triangle.max(axis=0)).astype(int), pixels-1)
        if np.any(low > high): continue
        (x0, y0), (x1, y1), (x2, y2) = triangle
        denominator = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(denominator) < 1e-10: continue
        xx, yy = np.meshgrid(np.arange(low[0], high[0]+1)+.5, np.arange(low[1], high[1]+1)+.5)
        a = ((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/denominator
        b = ((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/denominator
        c = 1-a-b
        interpolated_depth = a*z[0]+b*z[1]+c*z[2]
        index = np.s_[low[1]:high[1]+1, low[0]:high[0]+1]
        visible = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9) & (interpolated_depth >= depth[index]-1e-9)
        if not np.any(visible): continue
        depth[index][visible] = interpolated_depth[visible]
        if i < frame['plane_count']:
            p = frame['pressure'][i]
            pressure[index][visible] = (a*p[0]+b*p[1]+c*p[2])[visible]
            material[index][visible] = False
        else:
            surface_colour = (frame['surface_colours'][i-frame['plane_count']]
                              if 'surface_colours' in frame else CYAN)
            if 'surface_normals' in frame:
                vertex_normals = frame['surface_normals'][i-frame['plane_count']]
                normal = a[..., None]*vertex_normals[0]+b[..., None]*vertex_normals[1]+c[..., None]*vertex_normals[2]
                normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-30)
                normal *= np.where(normal@eye < 0, -1., 1.)[..., None]
                intensity = .55+.45*np.maximum(normal@light, 0)
                halfway = eye+light; halfway /= np.linalg.norm(halfway)
                specular = .035*np.maximum(normal@halfway, 0)**24
                rgb = np.clip(surface_colour*intensity[..., None]+specular[..., None], 0, 1)
                colour[index][visible] = rgb[visible]
            else:
                world = vertices[i]
                normal = np.cross(world[1]-world[0], world[2]-world[0])
                length = np.linalg.norm(normal)
                if length == 0: continue
                normal /= length
                if normal@eye < 0: normal = -normal
                intensity = .38+.62*max(float(normal@light), 0.)
                halfway = eye+light; halfway /= np.linalg.norm(halfway)
                specular = .18*max(float(normal@halfway), 0.)**24
                colour[index][visible] = np.clip(surface_colour*intensity+specular, 0, 1)
            material[index][visible] = True
    return pressure, material, colour, dict(camera_toward_viewer=eye.tolist(), screen_right=right.tolist(),
                                           screen_up=up.tolist(), roll_degrees=roll, image_span_mm=span)


def colour_image(buffers, limits):
    p, material, colour, _ = buffers
    result = np.ones_like(colour)
    active = np.isfinite(p) & ~material
    palette = plt.get_cmap('jet')(np.linspace(0, 1, 4096))[:, :3]
    index = np.clip((p[active]-limits[0])/(limits[1]-limits[0])*4095, 0, 4095).astype(int)
    result[active] = palette[index]
    result[material] = colour[material]
    return np.rint(np.clip(result, 0, 1)*255).astype(np.uint8)


def pressure_bar(fig, cax, limits):
    bar = fig.colorbar(ScalarMappable(norm=Normalize(*limits), cmap='jet'), cax=cax)
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    bar.formatter = formatter; bar.update_ticks()
    cax.set_title('Pressure\n[Pa]', fontsize=10, pad=12)


def tripod(ax, camera, roll):
    _, right, up = view_basis(camera, roll)
    root = np.array([.12, .12])
    for direction, label in [(np.array([1., 0, 0]), 'x'), (np.array([0., -1, 0]), '−y'), (np.array([0., 0, 1]), 'z')]:
        delta = .065*np.array([direction@right, direction@up])
        ax.annotate('', xy=root+delta, xytext=root, xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='.35', lw=.8))
        ax.text(*(root+delta*1.3), label, transform=ax.transAxes, fontsize=8, color='.35', ha='center', va='center')


def save_frame(image, frame, limits, mode, output, dpi, camera, roll, radius_mm):
    fig = plt.figure(figsize=(8.5, 8))
    ax = fig.add_axes([.02, .08, .8, .79])
    ax.imshow(image, interpolation='nearest'); ax.axis('off')
    tripod(ax, camera, roll)
    pressure_bar(fig, fig.add_axes([.84, .26, .035, .48]), limits)
    fig.text(.055, .95, f"Pressure sections + material interface · t={frame['time']*1e6:g} μs", fontsize=15)
    subtitle = 'Uniform saved-time pressure range' if mode == 'shared' else 'Pressure range of this saved frame'
    if frame.get('continuous_reconstruction'): subtitle = 'Continuous reconstruction · smooth normals · '+subtitle.lower()
    fig.text(.055, .91, subtitle, fontsize=9.5, color='.3')
    interface_label = 'continuous-field YHe=0.5' if frame.get('continuous_reconstruction') else 'native YHe=0.5'
    fig.text(.055, .04, f'Cyan: {interface_label} · retained octant x≥0, y≤0, z≥0 · radius {radius_mm:g} mm', fontsize=8)
    path = output/f"pullin_pressure_cutaway_{frame['index']:04d}_{mode}.png"
    fig.savefig(path, dpi=dpi, facecolor='white'); plt.close(fig)
    print('Saved',path.name,flush=True)


def save_montage(images, frames, ranges, mode, output, dpi, camera, roll):
    columns = 3; rows = (len(frames)+columns)//columns
    fig, axes = plt.subplots(rows, columns, figsize=(14, 5.1*rows), squeeze=False)
    fig.subplots_adjust(left=.02, right=.98, top=.9, bottom=.07, wspace=.03, hspace=.12)
    for ax, image, frame, limits in zip(axes.flat, images, frames, ranges):
        if mode == 'local':
            box = ax.get_position()
            ax.set_position([box.x0, box.y0, .79*box.width, box.height])
            pressure_bar(fig, fig.add_axes([box.x0+.84*box.width, box.y0+.24*box.height,
                                           .035*box.width, .46*box.height]), limits)
        ax.imshow(image, interpolation='nearest'); ax.axis('off')
        ax.set_title(f"t={frame['time']*1e6:g} μs", fontsize=13)
        tripod(ax, camera, roll)
    for ax in axes.flat[len(frames):]: ax.axis('off')
    if mode == 'shared': pressure_bar(fig, axes.flat[len(frames)].inset_axes([.13, .2, .08, .65]), ranges[0])
    fig.text(.04, .965, 'Pullin air–helium implosion · pressure cutaway', fontsize=19)
    subtitle = 'Shared pressure scale across saved times' if mode == 'shared' else 'Independent saved-frame pressure scales; compare each colour bar'
    if frames[0].get('continuous_reconstruction'): subtitle = 'Continuous reconstruction · smooth normals · '+subtitle.lower()
    fig.text(.04, .929, subtitle, fontsize=10.5, color='.3')
    source_label = 'Cyan: YHe=0.5 of continuous display field' if frames[0].get('continuous_reconstruction') else 'Cyan: YHe=0.5 from native LGL data'
    fig.text(.04, .028, source_label+' · fixed camera and geometry scale · actual saved times only', fontsize=9)
    path = output/f'pullin_pressure_cutaway_evolution_{mode}.png'
    fig.savefig(path, dpi=dpi, facecolor='white'); plt.close(fig)
    print('Saved',path.name,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--times-us',nargs='+',type=float,default=[0,10,20,30,40])
    parser.add_argument('--pixels',type=int,default=1200)
    parser.add_argument('--dpi',type=int,default=190)
    parser.add_argument('--camera',nargs=3,type=float,default=[-1.6,-2.8,1.8])
    parser.add_argument('--roll',type=float,default=-5)
    parser.add_argument('--radius-r0',type=float,default=1.8)
    args = parser.parse_args()
    if args.pixels < 200 or args.dpi < 60 or args.radius_r0 <= 1: parser.error('Invalid display parameters')
    output = args.output_dir or args.run/'plots'/'pressure_cutaway'
    output.mkdir(parents=True,exist_ok=True)
    run = base.Run.load(args.run,output,args.dpi)
    rows = []
    for t in args.times_us:
        selected = run.samples[(run.samples.vtk_written == 1)&np.isclose(run.samples.time*1e6,t,atol=1e-7,rtol=0)]
        if len(selected) != 1: parser.error(f'No actual saved volume at {t:g} μs')
        rows.append(next(selected.itertuples(index=False)))
    radius_mm = run.meta['radius']*args.radius_r0*1e3
    if radius_mm > run.meta['half']*1e3: parser.error('Section disks must lie inside the cube')
    frames = [read_frame(run,row,radius_mm,args.cache_dir) for row in rows]
    global_range = [min(f['report']['global_field_extrema']['pressure'][0] for f in frames),
                    max(f['report']['global_field_extrema']['pressure'][1] for f in frames)]
    images = {'shared':[],'local':[]}; ranges = {'shared':[],'local':[]}
    reports = []
    for frame in frames:
        print('Rasterizing actual frame:',frame['time']*1e6,'μs',flush=True)
        buffers = rasterize(frame,radius_mm,args.pixels,args.camera,args.roll)
        for mode in ['shared','local']:
            limits = global_range if mode == 'shared' else frame['report']['global_field_extrema']['pressure']
            image = colour_image(buffers,limits)
            images[mode].append(image);ranges[mode].append(limits)
            save_frame(image,frame,limits,mode,output,args.dpi,args.camera,args.roll,radius_mm)
        reports.append(dict(index=frame['index'],time_us=frame['time']*1e6,pressure_triangles=frame['plane_count'],
                            native_interface_triangles=frame['surface_count'],native_field_validation=frame['report']))
    for mode in ['shared','local']: save_montage(images[mode],frames,ranges[mode],mode,output,args.dpi,args.camera,args.roll)
    summary = dict(source=str(run.folder.resolve()),actual_times_us=[f['time']*1e6 for f in frames],
                   retained_octant='x>=0, y<=0, z>=0',wall='y=0 negative-side DG trace',floor='z=0 positive-side DG trace',
                   display_disk_radius_mm=radius_mm,geometry_scale_factor=1,pressure_shared_range_Pa=global_range,
                   camera=args.camera,roll_degrees=args.roll,raster_pixels=args.pixels,
                   interface='rho_helium-rho_air=0, equivalent to YHe=0.5; six tetrahedra per native adjacent-LGL hex subcell',
                   pressure_display='Affine pressure on native element-local triangles; convex clipping at the display disk boundary',
                   occlusion='Per-pixel orthographic z-buffer; no per-object painter ordering',
                   interface_material='Fixed cyan, two-sided fixed lighting; cyan is not a pressure value',frames=reports)
    (output/'render_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--pixels',str(args.pixels),'--dpi',str(args.dpi),
             '--camera',*map(str,args.camera),'--roll',str(args.roll),'--radius-r0',str(args.radius_r0),'--times-us',*map(str,args.times_us),
             '--output-dir',str(args.run.resolve()/'plots'/'pressure_cutaway')]
    (output/'render_command.txt').write_text(' '.join(shlex.quote(x) for x in command)+'\n')
    text=f'''# Pressure cutaway / Pullin {args.run.name}

以附件的呈现方式为参考，使用本批真实的{', '.join(f'{t:g}' for t in args.times_us)} μs三维VTK，生成两个相交的压力圆盘切面，加原始材料界面的一个八分体。不是重画附件中的数值，也没有合成缺失时刻。

- 保留区域：x≥0、y≤0、z≥0；两个截面分别为y=0和z=0。y=0取负侧DG迹，z=0取正侧DG迹，均来自所保留区域。只截取半径{radius_mm:g} mm的显示圆盘，不代表固体边界或计算域形状。
- 青色面由原始偏密度rhoHe−rhoAir=0提取，等价于YHe=0.5质量分数。每个相邻LGL节点构成的小六面体分成6个四面体后做线性等值面提取。没有使用径向界面CSV拟合，没有跨DG面平均、平滑或填补缝隙，没有放大扰动几何。
- 材料面上可见的条纹、块状结构和部分缝隙包含独立DG迹与局部重构的影响；本图没有用全局平滑将它们抹掉。
- 本批64³、N=3。l0=40和薄界面未必被充分解析，当前材料面细节反映已有数据分辨率，不能人为补成参考图的细小卷吸。
- 两个切面使用实际p_theta，单位Pa。每个DG内部的相邻LGL三角形内按重心权重插值压力；圆盘边界做凸几何裁剪，不跨面插值。透视遮挡使用逐像素深度缓冲，避免整体排序导致的错误遮挡。
- 青色为材料标识，光照用于显示几何；不按压力着色。压力色标只适用于两个截面。
- shared版本共用{global_range[0]:.6g}–{global_range[1]:.6g} Pa色标，便于跨时刻比较；local版本使用各保存帧的全域压力范围，呈现方式更接近附件。local版本不能仅凭相同颜色跨时刻比较压力。
- 相机、正交投影和几何尺度始终相同。没有26 μs三维场，也没有声称其中任何一帧是精确的首次接触瞬间。
- 输出{2*len(frames)+2}张PNG（每时刻shared/local各一张，另加两张演化总图）。未生成矢量图，未安装依赖或运行CFD。

推荐先看 `pullin_pressure_cutaway_evolution_shared.png` 和 `pullin_pressure_cutaway_evolution_local.png`。

脚本：`{Path(__file__).resolve()}`。`render_command.txt`为复现命令，`render_summary.json`保存几何、色标及原始场求积核对。
'''
    (output/'README.md').write_text(text)
    print('Completed cutaway rendering:',output,flush=True)


if __name__=='__main__': main()
