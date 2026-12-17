#!/usr/bin/env python3
"""Animate verified planar shock/bubble AMR postprocessing; no CFD operations.

Reuse the plotter's source-verified derived cache, camera, transfer functions,
and slice helpers. All GIFs share actual saved times and physical-time pacing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
from types import SimpleNamespace

import plot_3d_planar_shock_bubble_amr_mpi as amr
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from PIL import Image

CASE_TITLE = 'PLANAR SHOCK / HELIUM BUBBLE'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timeline(fig, sample, samples, index, dark=False, monochrome=False):
    start, end = samples[0].time, samples[-1].time
    positions = [.08+.83*(s.time-start)/(end-start) for s in samples]
    muted = '#a5b8cf' if dark else '#526171'
    highlight = '#ffffff' if dark else ('#111111' if monochrome else '#e97922')
    fig.add_artist(Line2D([.08,.91],[.105,.105],transform=fig.transFigure,color=muted,lw=1))
    fig.add_artist(Line2D(positions,[.105]*len(samples),transform=fig.transFigure,
                          linestyle='none',marker='o',markersize=3,color=muted))
    fig.add_artist(Line2D([positions[index]],[.105],transform=fig.transFigure,
                          linestyle='none',marker='o',markersize=7,color=highlight))
    fig.text(.08,.064,f'{start*1e6:.1f} μs',color=muted,fontsize=9)
    fig.text(.91,.064,f'{end*1e6:.1f} μs',color=muted,fontsize=9,ha='right')
    fig.text(.50,.064,'Playback proportional to physical time · end pause · saved states only',
             color=muted,fontsize=9,ha='center')
    fig.text(.945,.865,f'{index+1:02d} / {len(samples):02d}    ·    t = {sample.time*1e6:.1f} μs    ·    τ = {sample.tau:g}',
             color='#eef4fe' if dark else '#26394c',fontsize=12,ha='right')


def canvas_image(fig):
    # Figure labels identify the physical case; mesh-method names stay in
    # provenance, never in the exported GIF image (also used by closeups).
    for label in fig.findobj(match=Text):
        if re.search(r'\bamr\b',label.get_text(),flags=re.IGNORECASE):
            raise ValueError('GIF image labels must not contain AMR')
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy())
    plt.close(fig)
    return image


def slice_frame(run, sample, samples, index, quantity, density_norm, gradient_reference, dpi):
    monochrome = quantity == 'mock_schlieren'
    plane = sample.planes['xy']
    if monochrome:
        values = {**plane.values,'mock_schlieren':np.exp(-12*plane.values['density_gradient_magnitude']/gradient_reference)}
        plane = amr.old.Plane(plane.x,plane.r,values)
    nominal = run.mesh.shock_x+run.speed*sample.time
    shifted = amr.old.Plane(plane.x-nominal,plane.r,plane.values)
    norm,cmap = (Normalize(0,1),'gray') if monochrome else (density_norm,'viridis')
    fig = plt.figure(figsize=(12,6.6),dpi=dpi,facecolor='white')
    axes = [fig.add_axes([.065,.25,.48,.48]),fig.add_axes([.605,.25,.30,.48])]
    for ax,p in zip(axes,[plane,shifted]):
        image = amr.old.draw_plane(ax,p,quantity,norm,cmap)
        if not monochrome:amr.old.helium_contour(ax,p,.001)
        ax.set_ylabel('y [mm]');ax.tick_params(labelsize=9)
    axes[0].set(xlabel='x [mm]',title='Laboratory frame')
    axes[1].set(xlabel='ξ = x − xincident(t) [mm]',title='Incident-shock frame',
                xlim=(-4*run.mesh.radius*1e3,2*run.mesh.radius*1e3),
                ylim=(-2*run.mesh.radius*1e3,2*run.mesh.radius*1e3))
    colourbar = fig.colorbar(image,cax=fig.add_axes([.936,.315,.015,.345]))
    colourbar.set_label('Mock schlieren' if monochrome else 'Density [kg/m³]',fontsize=10)
    colourbar.ax.tick_params(labelsize=9)
    quantity_label = 'BLACK–WHITE MOCK SCHLIEREN' if monochrome else 'DENSITY · CENTER XY PLANE'
    fig.text(.06,.944,CASE_TITLE,fontsize=18,weight='semibold',color='#1a1a1a' if monochrome else '#182f46')
    fig.text(.06,.895,quantity_label+' · fixed coordinate ranges and shared display scale',
             fontsize=10,color='#454545' if monochrome else '#526171')
    note = (f'S = exp(−12 |∇ρ| / Gref), Gref = {gradient_reference:.3f} kg/m⁴ · exported BR1 gradient'
            if monochrome else 'White outlined contour: XHe = 0.5 · shared density colour scale')
    fig.text(.50,.192,note,fontsize=10,ha='center',color='#454545' if monochrome else '#526171')
    timeline(fig,sample,samples,index,monochrome=monochrome)
    return canvas_image(fig)


def volume_frame(rendering, view, sample, samples, index, dpi):
    fig = plt.figure(figsize=(12,6.6),dpi=dpi,facecolor=amr.volume.DARK)
    ax = fig.add_axes([.035,.235,.93,.57])
    amr.volume.draw(ax,rendering,view,np.array([5,7,11])/255,frame=True)
    fig.text(.06,.944,CASE_TITLE,fontsize=18,color=amr.volume.LIGHT,weight='semibold')
    fig.text(.06,.895,'3D volume rendering · fixed camera and transfer functions · shock propagates toward +x',
             fontsize=10,color=amr.volume.MUTED)
    amr.volume.legend(fig,dark=True,anchor=(.5,.177))
    timeline(fig,sample,samples,index,dark=True)
    return canvas_image(fig)


def encode_gif(frames, path, durations, monochrome=False):
    if len(frames) != len(durations) or len({im.size for im in frames}) != 1:
        raise ValueError('Inconsistent frame sizes or timing')
    if monochrome:
        indexed = [im.convert('L').convert('P') for im in frames]
    else:
        width = 480; height = round(width*frames[0].height/frames[0].width)
        atlas = Image.new('RGB',(width,height*len(frames)))
        for i,im in enumerate(frames):atlas.paste(im.resize((width,height),Image.Resampling.BILINEAR),(0,i*height))
        palette = atlas.quantize(colors=256,method=Image.Quantize.MEDIANCUT)
        indexed = [im.quantize(palette=palette,dither=Image.Dither.NONE) for im in frames]
    indexed[0].save(path,save_all=True,append_images=indexed[1:],duration=durations,
                    loop=0,disposal=2,optimize=False)
    with Image.open(path) as result:
        if result.n_frames != len(frames) or result.info.get('loop') != 0:
            raise ValueError('GIF lost frames or loop metadata')
        actual = []
        for i,expected in enumerate(indexed):
            result.seek(i);actual.append(result.info['duration'])
            decoded = result.convert('RGB')
            if not np.array_equal(np.asarray(decoded),np.asarray(expected.convert('RGB'))):
                raise ValueError('GIF disposal/palette changed a composited frame')
            if monochrome:
                pixels = np.asarray(decoded)
                if not np.array_equal(pixels[:,:,0],pixels[:,:,1]) or not np.array_equal(pixels[:,:,1],pixels[:,:,2]):
                    raise ValueError('Schlieren GIF is not grayscale')
        if actual != durations:raise ValueError('GIF timing changed')
    report = dict(file=path.name,frames=len(frames),size=list(frames[0].size),duration_ms=actual,
                  loop=0,shared_palette=True,decoded_frames_verified=True,bytes=path.stat().st_size,sha256=sha256(path))
    print(f'Wrote {path.name}: {len(frames)} frames, {path.stat().st_size/2**20:.2f} MiB',flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--plots-dir',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--dpi',type=int,default=120)
    parser.add_argument('--playback-seconds',type=float,default=6.)
    parser.add_argument('--end-pause-ms',type=int,default=1400)
    args = parser.parse_args()
    if args.dpi < 60 or not np.isfinite(args.playback_seconds) or args.playback_seconds <= 0 or args.end_pause_ms < 10:
        parser.error('Use dpi>=60, positive playback-seconds and end-pause-ms>=10')
    plots = args.plots_dir or args.run/'plots';output = args.output_dir or plots/'animations'
    summary = json.loads((plots/'postprocess_summary.json').read_text())
    if Path(summary['source']).resolve() != args.run.resolve():raise ValueError('Plot source differs from requested batch')
    if args.cache_dir is None:
        command = shlex.split((plots/'plot_command.txt').read_text())
        if '--cache-dir' in command:args.cache_dir = Path(command[command.index('--cache-dir')+1])
    if args.cache_dir is None or not args.cache_dir.is_dir():
        raise ValueError('Run the AMR plotter with --cache-dir first, then pass that verified cache here')
    original_hashes = json.loads((plots/'output_sha256.json').read_text())
    for name in ['postprocess_summary.json','plot_command.txt']:
        if sha256(plots/name) != original_hashes[name]:raise ValueError('Existing plot provenance changed: '+name)
    amr.old.configure_plot_style();run = amr.load_run(args.run,output,args.dpi)
    cache_args = SimpleNamespace(volume_pixels=summary['volume']['pixels'],ray_steps=summary['volume']['ray_steps'],skip_volume=False)
    cache_checks = [];all_samples = [];renderings = {}
    for row in run.manifest.itertuples(index=False):
        fingerprint = amr.cache_identity(run,row,cache_args)
        cached = amr.load_sample_cache(args.cache_dir/(row.stem+'.npz'),fingerprint,row)
        if cached is None:raise ValueError('Missing or stale derived cache for '+row.stem+'; rerun the AMR plotter')
        sample,report,edges,image,closeup = cached
        if report != next(v for v in summary['validation'] if v['stem'] == row.stem):
            raise ValueError('Cache validation differs from the saved plot report')
        all_samples.append(sample);renderings[row.stem] = image
        cache_checks.append(dict(stem=row.stem,source_fingerprint=fingerprint,verified=True))
    samples = [s for s in all_samples if any(abs(s.tau-tau)<1e-8 for tau in amr.old.FIGURE7_TAUS)]
    if len(samples) != 6 or any(renderings[s.stem] is None for s in samples):
        raise ValueError('All six actual Figure 7 states and their volume renderings are required')
    times = np.array([s.time for s in samples]);gref = float(summary['schlieren_gradient_reference'])
    if gref <= 0 or not np.isfinite(gref):raise ValueError('Invalid shared schlieren scale')
    rho = [s.planes['xy'].values['density'] for s in all_samples]
    norm = Normalize(min(float(v.min()) for v in rho),max(float(v.max()) for v in rho))
    durations = (np.maximum(1,np.rint(np.diff(times)/(times[-1]-times[0])*args.playback_seconds*100)).astype(int)*10).tolist()
    durations.append(max(10,round(args.end_pause_ms/10)*10))
    results = []
    for quantity,name in [('density','planar_amr_density.gif'),('mock_schlieren','planar_amr_mock_schlieren.gif')]:
        frames = [slice_frame(run,s,samples,i,quantity,norm,gref,args.dpi) for i,s in enumerate(samples)]
        results.append(encode_gif(frames,output/name,durations,monochrome=quantity=='mock_schlieren'))
    view = amr.volume.make_view(run.mesh,cache_args.volume_pixels,downstream=11.8,transverse=2.65)
    frames = [volume_frame(renderings[s.stem],view,s,samples,i,args.dpi) for i,s in enumerate(samples)]
    results.append(encode_gif(frames,output/'planar_amr_volume_rendering.gif',durations))
    command = [sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--plots-dir',str(plots.resolve()),
               '--output-dir',str((plots/'animations').resolve()),'--cache-dir',str(args.cache_dir.resolve()),
               '--dpi',str(args.dpi),'--playback-seconds',str(args.playback_seconds),'--end-pause-ms',str(args.end_pause_ms)]
    (output/'animation_command.txt').write_text(shlex.join(command)+'\n')
    manifest = dict(source=str(args.run.resolve()),plots=str(plots.resolve()),script_sha256=sha256(Path(__file__)),
                    frames=[dict(stem=s.stem,time_us=s.time*1e6,tau=s.tau,duration_ms=d) for s,d in zip(samples,durations)],
                    density_limits_kg_m3=[float(norm.vmin),float(norm.vmax)],schlieren_gradient_reference=gref,
                    source_cache_checks=cache_checks,source_plot_summary_sha256=sha256(plots/'postprocess_summary.json'),
                    coordinate_windows=dict(laboratory_x_mm=[float(run.mesh.lower[0]*1e3),float(run.mesh.upper[0]*1e3)],
                                            laboratory_y_mm=[float(all_samples[0].planes['xy'].r[0]*1e3),float(all_samples[0].planes['xy'].r[-1]*1e3)],
                                            shock_frame_x_mm=[-4*run.mesh.radius*1e3,2*run.mesh.radius*1e3],shock_frame_y_mm=[-2*run.mesh.radius*1e3,2*run.mesh.radius*1e3]),
                    volume=summary['volume'],gifs=results,temporal_interpolation=False,solver_executed=False,original_data_modified=False)
    (output/'animation_summary.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    rows = '\n'.join(f'| {s.tau:g} | {s.time*1e6:.4f} | {d} |' for s,d in zip(samples,durations))
    (output/'README.md').write_text(f'''# 平面激波–氦气泡 AMR / {args.run.name} 动图

- [密度](planar_amr_density.gif)：中心 xy 平面，全域与名义入射激波随动放大窗口，共享密度色标；白色描边为 XHe=0.5。
- [黑白纹影](planar_amr_mock_schlieren.gif)：相同切面与窗口，S=exp(−12|∇ρ|/Gref)，Gref={gref:.6f} kg/m⁴，与已有 PNG 采用同一归一化。该量是导出 BR1 密度梯度的显示，不是光学沿程积分。
- [三维体绘制](planar_amr_volume_rendering.gif)：复用原有已校验的三维光线积分；蓝色为氦偏密度，橙色为 (1−XHe)²|∇ρ|。相机和传递函数跨帧固定。

三份 GIF 使用相同六个实际保存时刻。各帧停留时间与相邻物理时间间隔成比例，GIF 精度为 10 ms；末帧停留 {durations[-1]/1000:g} s 后循环。没有时间插值。下方进度点按真实物理时间定位，所有图均标注绝对时间 μs 和 τ。

| τ | 绝对时间 μs | GIF 停留 ms |
|---|---|---|
{rows}

密度色标 {norm.vmin:.6g}～{norm.vmax:.6g} kg/m³，与已有中心 xy 密度 PNG 一致。两张二维视图分别固定坐标范围；右图横轴 ξ=x−xincident(t)，不是实验室绝对坐标。原始 {len(samples[0].planes['xy'].x)}×{len(samples[0].planes['xy'].r)} 切片采样直接绘制，没有跨单元平滑或锐化。

动画脚本复用现有作图模块及按源文件和参数校验的派生缓存；不重新运行 CFD。每份 GIF 解码后已逐帧检查帧数、尺寸、停留时间、循环标记、调色板及合成图像；黑白纹影还检查了三个 RGB 通道完全相等。原始流场和此前 PNG 保持不变。复现命令见 animation_command.txt；若临时缓存被清理，先按原 plots/plot_command.txt 重建缓存。
''')
    hashes = {str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='animation_sha256.json'}
    (output/'animation_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('Completed three GIFs:',output,flush=True)


if __name__ == '__main__':main()
