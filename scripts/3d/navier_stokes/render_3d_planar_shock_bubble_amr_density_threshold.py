#!/usr/bin/env python3
"""Actual-density colour split of 3D AMR mock schlieren, PNG plus GIF.

At each ray sample, interpolate density and its exported BR1 gradient first.
Use blue for rho < cutoff and orange for rho >= cutoff. The same gradient
opacity is used on both sides; there are no composition weights or fill.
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

import render_3d_planar_shock_bubble_amr_closeups as zoom
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

amr = zoom.amr
animation = zoom.animation
VERSION = 'planar-amr-density-threshold-schlieren-v1'
OPACITY = dict(gain=.75,lower_fraction=.04,span_fraction=.50,power=1.35)


def air_platforms(run):
    temperature = float(re.search(r'Ambient\s*:\s*p\s*=\s*([\d.eE+-]+), T\s*=\s*([\d.eE+-]+)',run.parameters)[2])
    mach = float(re.search(r'Shock\s*:\s*x\s*=\s*([\d.eE+-]+), Mach\s*=\s*([\d.eE+-]+)',run.parameters)[2])
    gamma = float(re.search(r'Gas gamma\s*:\s*([\d.eE+-]+)',run.parameters)[1])
    upstream = run.p0/(run.gas[0]*temperature)
    downstream = upstream*(gamma+1)*mach**2/((gamma-1)*mach**2+2)
    return dict(upstream_air_kg_m3=upstream,postshock_air_kg_m3=downstream,
                midpoint_kg_m3=(upstream+downstream)/2,rounded_midpoint_kg_m3=round((upstream+downstream)/2,1),
                formula='rho2/rho1 = (gamma+1) M^2 / ((gamma-1) M^2 + 2)',gamma_air=gamma,mach=mach)


def region_statistics(sampler,bounds,cutoffs,bins):
    lower,upper = np.array(bounds)
    selected = np.flatnonzero(np.all(sampler.lower+sampler.width[:,None]>=lower,axis=1)&np.all(sampler.lower<=upper,axis=1))
    lo=sampler.lower[selected];width=sampler.width[selected];nodes=sampler.run.mesh.nodes
    x=lo[:,0,None]+width[:,None]*nodes;y=lo[:,1,None]+width[:,None]*nodes;z=lo[:,2,None]+width[:,None]*nodes
    mask=((x>=lower[0])&(x<=upper[0]))[:,None,None,:]
    mask=mask&((y>=lower[1])&(y<=upper[1]))[:,None,:,None]
    mask=mask&((z>=lower[2])&(z<=upper[2]))[:,:,None,None]
    w=sampler.run.m['weights'];quad=np.einsum('i,j,k->kji',w,w,w)/8
    density=sampler.fields['density'][selected];gradient=sampler.fields['density_gradient_magnitude'][selected]
    weight=gradient*width[:,None,None,None]**3*quad[None]*mask
    total=float(weight.sum())
    if total<=0:raise ValueError('No gradient weight inside the local view')
    fractions={f'{cut:g}':float(weight[density<cut].sum()/total) for cut in cutoffs}
    histogram=np.histogram(density.ravel(),bins=bins,weights=weight.ravel())[0]/total
    return dict(method='Native LGL volume quadrature of |grad rho| with node inclusion in the display box; independent DG traces',
                blue_gradient_weight_fractions=fractions,density_histogram_gradient_weight=histogram.tolist(),
                density_histogram_sum=float(histogram.sum()))


def raycast(sampler,view,steps,reference,cutoffs,*,skip_empty=False):
    colours=np.zeros((len(cutoffs),*view.depth.shape,3),dtype=np.float32)
    transmission=np.ones(view.depth.shape,dtype=np.float32)
    valid=view.depth>0;delta=view.depth/steps
    skip_report=dict(enabled=False,initial_rays=int(valid.sum()),retained_rays=int(valid.sum()))
    if skip_empty and np.array_equal(view.direction,[0.,0.,-1.]):
        # A convex leaf-local interpolant cannot exceed its nodal maximum.
        # Maximize over ALL z leaves to obtain a conservative XY-ray bound.
        # This only removes provably zero-opacity rays, without changing any
        # field, gradient threshold, or contributing ray calculation.
        maxima=sampler.fields['density_gradient_magnitude'].max(axis=(1,2,3))
        projected_max=maxima[sampler.owner].max(axis=0)
        indices=np.flatnonzero(valid);points=view.ray_origins.reshape(-1,3)[indices,:2]*sampler.run.mesh.radius
        logical=(points-sampler.run.mesh.lower[:2])/sampler.run.mesh.width[:2]
        logical=np.where(abs(logical-np.rint(logical))<2e-12,np.rint(logical),logical)
        cells=np.clip(np.floor(logical).astype(int),0,sampler.run.mesh.counts[:2]-1)
        bound=projected_max[cells[:,1],cells[:,0]]
        guard=1e-10*max(reference,float(maxima.max()))
        keep=bound>=OPACITY['lower_fraction']*reference-guard
        valid.ravel()[indices[~keep]]=False
        skip_report.update(enabled=True,retained_rays=int(valid.sum()),
                           method='Conservative all-z nodal gradient maximum; convex native-node interpolation',guard=guard)
        print(f"  Nonzero-opacity ray bound: {valid.sum()}/{len(indices)} rays retained",flush=True)
    counts=np.zeros((len(cutoffs),2),dtype=np.int64)
    for i in range(steps):
        active=valid&(transmission>.003)
        if not active.any():break
        distance=view.entry[active]+(i+.5)*delta[active]
        points=(view.ray_origins[active]+distance[:,None]*view.direction)*sampler.run.mesh.radius
        values=zoom.fast_sample(sampler,points)
        strength=OPACITY['gain']*np.clip((values['density_gradient_magnitude']-OPACITY['lower_fraction']*reference)/(OPACITY['span_fraction']*reference),0,1)**OPACITY['power']
        opacity=-np.expm1(-delta[active]*strength);weight=transmission[active]*opacity
        for k,cut in enumerate(cutoffs):
            blue=values['density']<cut
            colours[k,active] += weight[:,None]*np.where(blue[:,None],zoom.BLUE,zoom.ORANGE)
            emitting=strength>0;counts[k,0]+=np.count_nonzero(blue&emitting);counts[k,1]+=np.count_nonzero(~blue&emitting)
        transmission[active]*=1-opacity
        if (i+1)%80==0 or i==steps-1:print(f'  Density-split ray samples: {i+1}/{steps}',flush=True)
    if not np.isfinite(colours).all() or not np.isfinite(transmission).all():raise ValueError('Nonfinite render')
    if np.any(counts==0):raise ValueError('A density cutoff leaves one colour without emitting samples')
    return colours,transmission,counts.tolist(),skip_report


def comparison(colours,transmission,view,cutoffs,sample,output,canvas_width_scale=1.):
    fig,axes=plt.subplots(1,len(cutoffs),figsize=(16*canvas_width_scale,6.3),facecolor='black')
    fig.subplots_adjust(left=.02,right=.98,top=.82,bottom=.12,wspace=.025)
    for ax,colour,cut in zip(np.atleast_1d(axes),colours,cutoffs):
        amr.volume.draw(ax,(colour*zoom.DISPLAY_EXPOSURE,transmission),view,np.zeros(3))
        ax.set_title(f'Blue: ρ < {cut:.2f}   |   Orange: ρ ≥ {cut:.2f} kg/m³',color='#dce6f4',fontsize=10)
    fig.text(.035,.945,'DENSITY CUTOFF COMPARISON',color='#edf3ff',fontsize=18,weight='semibold')
    fig.text(.035,.89,f'{sample.label} · same fields, camera, opacity and exposure · colour split only',color='#aab9ca',fontsize=11)
    fig.text(.5,.05,'Colour is determined by sampled density; brightness and opacity are determined by |∇ρ|.',color='#aab9ca',ha='center',fontsize=10)
    fig.savefig(output/'density_cutoff_comparison.png',dpi=150,facecolor='black');plt.close(fig)


def diagnostics(reports,bins,cutoffs,chosen,platforms,output):
    fig,axes=plt.subplots(1,2,figsize=(13,5.2),layout='constrained')
    centres=(bins[:-1]+bins[1:])/2
    for r in reports:axes[0].plot(centres,np.array(r['region_statistics']['density_histogram_gradient_weight'])/np.diff(bins),label=f"τ={r['tau']:g}")
    axes[0].axvline(chosen,color='black',ls='--',label=f'Chosen {chosen:g} kg/m³')
    axes[0].set(xlabel='Density [kg/m³]',ylabel='Normalized gradient-weight density',xlim=(bins[0],bins[-1]))
    axes[0].legend(fontsize=8,ncol=2)
    for cut in cutoffs:
        values=[r['region_statistics']['blue_gradient_weight_fractions'][f'{cut:g}'] for r in reports]
        axes[1].plot([r['time_us'] for r in reports],values,'o-',lw=2 if cut==chosen else 1,label=f'ρ*={cut:g} kg/m³')
    axes[1].set(xlabel='Absolute time [μs]',ylabel='Fraction of |∇ρ| quadrature weight with ρ < ρ*',ylim=(0,1));axes[1].legend(fontsize=9)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle(f"Density cutoff selection · upstream air {platforms['upstream_air_kg_m3']:.3f}, postshock air {platforms['postshock_air_kg_m3']:.3f} kg/m³\n"
                 'Native quadrature nodes inside the local display window; these weights are not mass or volume fractions',fontsize=12)
    fig.savefig(output/'density_cutoff_diagnostics.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    parser.add_argument('--output-dir',type=Path);parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--pixels',type=int,default=1280);parser.add_argument('--ray-steps',type=int,default=320)
    parser.add_argument('--view',choices=['oblique','side-z'],default='oblique',help='side-z: exact -z view, +x right and +y up; preserve the oblique image-plane scale')
    parser.add_argument('--window',choices=['bubble','fixed'],default='bubble',help='fixed: one laboratory-coordinate window for every saved state')
    parser.add_argument('--lab-x-mm',type=float,nargs=2,metavar=('XMIN','XMAX'),help='Fixed laboratory x bounds; default is the union of selected bubble windows rounded outward to 5 mm')
    parser.add_argument('--density-cutoff',type=float,help='Default: initial upstream/postshock air-density midpoint rounded to 0.1 kg/m³')
    parser.add_argument('--compare-cutoffs',type=float,nargs='+',default=[1.2,2.4])
    parser.add_argument('--taus',type=float,nargs='+',default=list(amr.old.FIGURE7_TAUS))
    args=parser.parse_args()
    if args.pixels<300 or args.ray_steps<80:parser.error('Use pixels>=300 and ray-steps>=80')
    if args.window=='fixed' and args.view!='side-z':parser.error('The fixed laboratory window currently requires --view side-z')
    if args.lab_x_mm is not None and args.window!='fixed':parser.error('--lab-x-mm requires --window fixed')
    default_folder='volume_closeups_density_threshold_zview' if args.view=='side-z' else 'volume_closeups_density_threshold'
    if args.window=='fixed':default_folder='volume_density_threshold_fixed_view'
    amr.old.configure_plot_style();output=args.output_dir or args.run/'plots'/default_folder
    run=amr.load_run(args.run,output,150);args.cache_dir.mkdir(parents=True,exist_ok=True)
    platforms=air_platforms(run);chosen=platforms['rounded_midpoint_kg_m3'] if args.density_cutoff is None else args.density_cutoff
    cutoffs=sorted(set([chosen,*args.compare_cutoffs]))
    original=json.loads((args.run/'plots/postprocess_summary.json').read_text());reference=float(original['schlieren_gradient_reference'])
    rho_min=min(v['global_field_extrema']['density'][0] for v in original['validation']);rho_max=max(v['global_field_extrema']['density'][1] for v in original['validation'])
    if not all(np.isfinite(c) and rho_min<c<rho_max for c in cutoffs):raise ValueError('Every density cutoff must be inside the observed density range')
    rows=[r for r in run.manifest.itertuples(index=False) if any(abs(r.tau-t)<1e-8 for t in args.taus)]
    if len(rows)!=len(args.taus) or np.any(np.diff([r.time for r in rows])<=0):raise ValueError('Select distinct actual saved times')
    comparison_row=min(rows,key=lambda r:abs(r.tau-9.9));bins=np.linspace(0,np.ceil(rho_max*10)/10,81)
    source_args=SimpleNamespace(volume_pixels=original['volume']['pixels'],ray_steps=original['volume']['ray_steps'],skip_volume=False)
    fixed_view=None;fixed_bounds=None;canvas_width_scale=1.;gif_name='planar_amr_density_threshold_closeup.gif'
    if args.window=='fixed':
        centres=np.array([float(run.h.loc[abs(run.h.time-row.time)<1e-15,'helium_center_x'].iloc[0]) for row in rows])
        anchor_view,reference_bounds=zoom.local_view(run,float(centres[0]),args.pixels)
        reference_span=np.array([anchor_view.extent[1]-anchor_view.extent[0],anchor_view.extent[3]-anchor_view.extent[2]])
        if args.lab_x_mm is None:
            xmin=np.floor((centres.min()+zoom.BOUNDS_RB[0,0]*run.mesh.radius)*1e3/5)*5
            xmax=np.ceil((centres.max()+zoom.BOUNDS_RB[1,0]*run.mesh.radius)*1e3/5)*5
            args.lab_x_mm=[float(xmin),float(xmax)]
        xmin,xmax=np.array(args.lab_x_mm)/1e3
        fixed_bounds=np.array([[xmin,reference_bounds[0][1],reference_bounds[0][2]],
                               [xmax,reference_bounds[1][1],reference_bounds[1][2]]])
        padding=reference_span-(np.array(reference_bounds[1])-reference_bounds[0])[:2]/run.mesh.radius
        fixed_span=(fixed_bounds[1]-fixed_bounds[0])[:2]/run.mesh.radius+padding
        ray_pixels=round(anchor_view.depth.shape[0]*fixed_span[0]/fixed_span[1])
        fixed_view,fixed_bounds=zoom.local_view(run,0.,ray_pixels,direction=[0.,0.,-1.],up_axis=[0.,1.,0.],
                                              projected_span=fixed_span,bounds_m=fixed_bounds)
        canvas_width_scale=max(1.,float(np.ceil(fixed_span[0]/fixed_span[1]/(12.8*.97/(7.2*.82)))))
        gif_name='planar_amr_density_threshold_fixed_view.gif'
        del anchor_view
        print('Fixed laboratory bounds [m]:',fixed_bounds,'render pixels:',list(fixed_view.depth.shape[::-1]),flush=True)
    frames=[];samples=[];reports=[]
    print(f'Shared density cutoff: {chosen:g} kg/m³; candidate cutoffs: {cutoffs}',flush=True)
    for row in rows:
        hist=run.h.loc[abs(run.h.time-row.time)<1e-15].iloc[0];sample=amr.old.Snapshot(row.stem,row.time,row.tau)
        if args.window=='fixed':
            view,bounds=fixed_view,fixed_bounds;reference_span=fixed_span
        else:
            reference_view,bounds=zoom.local_view(run,float(hist.helium_center_x),args.pixels)
            reference_span=np.array([reference_view.extent[1]-reference_view.extent[0],reference_view.extent[3]-reference_view.extent[2]])
            if args.view=='side-z':
                view,bounds=zoom.local_view(run,float(hist.helium_center_x),args.pixels,
                                          direction=[0.,0.,-1.],up_axis=[0.,1.,0.],projected_span=reference_span)
            else:view=reference_view
            del reference_view
        render_cuts=cutoffs if row.stem==comparison_row.stem else [chosen]
        key=dict(version=VERSION,source=amr.cache_identity(run,row,source_args),pixels=args.pixels,steps=args.ray_steps,
                 center_x=float(hist.helium_center_x),bounds_Rb=zoom.BOUNDS_RB.tolist(),direction=zoom.DIRECTION.tolist(),
                 cutoffs=render_cuts,diagnostic_cutoffs=cutoffs,bins=bins.tolist(),opacity=OPACITY,gradient_reference=reference,
                 blue=zoom.BLUE.tolist(),orange=zoom.ORANGE.tolist())
        if args.view=='side-z':key.update(view=args.view,direction=[0.,0.,-1.],up_axis=[0.,1.,0.],projected_span=reference_span.tolist())
        if args.window=='fixed':
            key.pop('center_x');key.update(window='fixed',bounds_m=fixed_bounds,ray_pixels=ray_pixels,conservative_empty_ray_skip=True)
        fingerprint=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest();path=args.cache_dir/(row.stem+'.npz');cached=False
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                if str(data['fingerprint'])==fingerprint:
                    colours,transmission=data['colours'],data['transmission'];report=json.loads(str(data['report']));cached=True
        if not cached:
            print('Reading native density and gradient:',sample.label,flush=True)
            sampler,report=amr.read_volume(run,row);previous=next(v for v in original['validation'] if v['stem']==row.stem)
            for q in ['mesh_revision','mpi_pieces','leaf_elements','global_field_extrema']:
                if report[q]!=previous[q]:raise ValueError('Source changed since the original plotting: '+q)
            fields={q:sampler.fields[q] for q in ['density','density_gradient_magnitude']}
            light=amr.Sampler(run,sampler.owner,sampler.lower,sampler.width,fields,sampler.ids);del sampler
            report['fast_sampling_check']=zoom.check_sampling(light)
            report['region_statistics']=region_statistics(light,bounds,cutoffs,bins)
            colours,transmission,counts,skip_report=raycast(light,view,args.ray_steps,reference,render_cuts,skip_empty=args.window=='fixed');del light,fields
            report['ray_skip']=skip_report
            report['emitting_sample_counts_by_cutoff']={f'{c:g}':dict(blue=v[0],orange=v[1]) for c,v in zip(render_cuts,counts)}
            np.savez_compressed(path,fingerprint=fingerprint,report=json.dumps(report),colours=colours,transmission=transmission)
        else:print('Using verified density-threshold cache:',sample.label,flush=True)
        report.update(source_fingerprint=key['source'],render_fingerprint=fingerprint,window_bounds_m=bounds,
                      maximum_ray_step_mm=float(view.depth.max()*run.mesh.radius/args.ray_steps*1e3),render_pixels=list(view.depth.shape[::-1]),
                      projected_span_Rb=[view.extent[1]-view.extent[0],view.extent[3]-view.extent[2]],image_plane_extent_Rb=list(view.extent))
        window_label=(f'fixed laboratory window x={args.lab_x_mm[0]:g}–{args.lab_x_mm[1]:g} mm' if args.window=='fixed' else 'bubble-following window')
        image=zoom.frame_image((colours[render_cuts.index(chosen)],transmission),view,sample,run.mesh.radius,
                    title=('DENSITY-SPLIT SCHLIEREN · FIXED LAB VIEW' if args.window=='fixed' else 'DENSITY-SPLIT SCHLIEREN · LOCAL 3D VIEW'),
                    view_note=f'Blue: ρ < {chosen:.2f} kg/m³   |   Orange: ρ ≥ {chosen:.2f} kg/m³   ·   {window_label}; fixed scale and opacity',
                    canvas_width_scale=canvas_width_scale,
                    colour_note=f'BLUE: ρ < {chosen:.2f} kg/m³     |     ORANGE: ρ ≥ {chosen:.2f} kg/m³     |     Common |∇ρ| opacity; no composition weighting')
        image.save(output/(row.stem+'_density_split.png'));frames.append(image);samples.append(sample);reports.append(report)
        if row.stem==comparison_row.stem:comparison(colours,transmission,view,render_cuts,sample,output,canvas_width_scale)
    diagnostics(reports,bins,cutoffs,chosen,platforms,output)
    if len(frames)>1:
        times=np.array([s.time for s in samples]);durations=(np.maximum(1,np.rint(np.diff(times)/(times[-1]-times[0])*600)).astype(int)*10).tolist()+[1400]
        gifs=[animation.encode_gif([f.resize((round(1440*canvas_width_scale),810),Image.Resampling.LANCZOS) for f in frames],output/gif_name,durations)]
    else:gifs=[]
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str((args.run/'plots'/default_folder).resolve()),
             '--cache-dir',str(args.cache_dir.resolve()),'--pixels',str(args.pixels),'--ray-steps',str(args.ray_steps),'--density-cutoff',str(chosen),
             '--compare-cutoffs',*map(str,args.compare_cutoffs),'--taus',*map(str,args.taus)]
    command+=['--view',args.view]
    if args.window=='fixed':command+=['--window','fixed','--lab-x-mm',*map(str,args.lab_x_mm)]
    (output/'plot_command.txt').write_text(shlex.join(command)+'\n')
    selection=dict(platforms=platforms,chosen_kg_m3=chosen,candidates_kg_m3=cutoffs,observed_density_range_kg_m3=[rho_min,rho_max],
                   rationale='Default cutoff is the initial unshocked/postshock air-density midpoint rounded to 0.1 kg/m³; fixed at all saved times',
                   colour_rule='Blue iff interpolated density < cutoff; orange otherwise, including equality',
                   opacity='Same function of interpolated |grad rho| for both colours; no species weighting or density fill',
                   histogram_bin_edges_kg_m3=bins.tolist(),classification_after_interpolation=True)
    summary=dict(source=str(args.run.resolve()),script_sha256=animation.sha256(Path(__file__)),helper_sha256=animation.sha256(Path(zoom.__file__)),
                 algorithm_version=VERSION,threshold_selection=selection,opacity=OPACITY,gradient_reference=reference,display_exposure=zoom.DISPLAY_EXPOSURE,
                 blue=zoom.BLUE.tolist(),orange=zoom.ORANGE.tolist(),actual_taus=[s.tau for s in samples],actual_times_us=[s.time*1e6 for s in samples],
                 validation=reports,gifs=gifs,fixed_physical_magnification=True,temporal_interpolation=False,geometry_smoothing=False,
                 camera=dict(view=args.view,direction=([0.,0.,-1.] if args.view=='side-z' else (zoom.DIRECTION/np.linalg.norm(zoom.DIRECTION)).tolist()),
                             up_axis=([0.,1.,0.] if args.view=='side-z' else [0.,0.,1.]),
                             screen_axes=('+x right, +y up; z perpendicular to image' if args.view=='side-z' else 'Oblique projection'),
                             projected_scale_matches_original_oblique=args.window!='fixed',
                             vertical_projection_scale_matches_previous=True,window=args.window,
                             follows_helium_centroid=args.window=='bubble',fixed_bounds_m=fixed_bounds,
                             canvas_width_scale=canvas_width_scale),
                 solver_executed=False,original_data_modified=False)
    (output/'density_threshold_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'README.md').write_text(f'''# 按实际密度分色的三维局部纹影 / {args.run.name}

本版按附件左上角的规则：蓝色 ρ<{chosen:.2f} kg/m³，橙色 ρ≥{chosen:.2f} kg/m³；严格包含等于阈值的橙色侧。不再用组分或氦偏密度决定颜色，也不叠加氦密度填充。透明度和发光强度统一由同一个 |∇ρ| 函数决定；两种颜色的增益相同。沿光线的不同层叠加后，图像像素可能呈混合色，并非第三种分类。

视角模式：{args.view}。{'从 +z 沿 −z 正交观察，屏幕横向 +x、竖向 +y；z 轴严格垂直画面，平面激波侧视为竖直线。' if args.view=='side-z' else '沿用原斜视方向。'}
{'固定实验室坐标视窗，不跟随质心、不逐帧平移或自动缩放。x 范围为 '+str(args.lab_x_mm)+' mm，横向两轴范围沿用 ±38.1 mm。加宽画布以容纳运动全过程，图像高度、竖向物理投影跨度、标尺、颜色、透明度、曝光、分界值和时刻保持原值。' if args.window=='fixed' else '物理裁剪框随氦质心沿 x 平移，投影倍率跨帧固定。'}

当前全部保存帧的节点密度范围为 {rho_min:.6f}～{rho_max:.6f} kg/m³，阈值 4 会使橙色为空。未受激波空气密度为 {platforms['upstream_air_kg_m3']:.6f} kg/m³；按初始 Mach 数和空气 γ 的法向激波关系，波后空气密度为 {platforms['postshock_air_kg_m3']:.6f} kg/m³。两平台中点为 {platforms['midpoint_kg_m3']:.6f} kg/m³，默认取一位小数得到 {platforms['rounded_midpoint_kg_m3']:.2f} kg/m³，本次采用 {chosen:.2f} kg/m³。此阈值是可解释的显示分界，不是材料界面或激波的唯一判据。

各帧、候选阈值对照均使用相同视角、倍率、曝光及梯度不透明度。先在实际 AMR 叶内插值得到 ρ 与导出的 BR1 梯度幅值，再按 ρ 分类，没有先把节点染色再插值。严格保留 DG 迹的独立性，没有几何平滑、时间插值或流场重算。

- *_density_split.png：{len(frames)} 张 {round(1920*canvas_width_scale)}×1080、统一密度分界的实际时刻图。
- {gif_name}：对应实际帧的循环动图；帧间停留按物理时间间隔设置，末帧停留 1.4 s。
- density_cutoff_comparison.png：{comparison_row.time*1e6:.1f} μs 时刻，在同一份原始场上对比 {', '.join(f'{c:.2f}' for c in cutoffs)} kg/m³。
- density_cutoff_diagnostics.png：显示窗口内，按原生 LGL 体积求积权重和 |∇ρ| 加权的密度分布及蓝色侧权重比例；边界用节点落点选择。这些是可视化选阈值的辅助量，不是氦含量、质量分数或低密度区域体积比例。

σ(G)={OPACITY['gain']}×clip[(G−{OPACITY['lower_fraction']}Gref)/({OPACITY['span_fraction']}Gref),0,1]^{OPACITY['power']}，Gref={reference:.6f} kg/m⁴；归一化光程用 Rb。低于下阈值的弱梯度不发光，因此不能根据不可见判断波不存在。颜色与密度分区一致，亮度不能定量代替梯度值。

{'视窗固定于实验室坐标，各帧使用完全相同的物理裁剪框、投影中心和倍率，气泡与激波在画面中的移动直接反映整体位移。' if args.window=='fixed' else '视窗沿 x 跟随氦质心，范围相对质心为 x/Rb∈[-1.6,3.6]，横向两轴/Rb∈[-1.5,1.5]。'}显示框会截断波面的可见范围；后期气泡与主波的真实间距保留。规则横纵纹理仍可能包含 DG/AMR 及节点采样影响，不能单独视为物理失稳证据。原来的组分加权版、全域图、GIF 和原始流场均保留。

复现命令见 plot_command.txt；阈值依据、逐帧分片/体积分/采样核验及 GIF 解码结果见 density_threshold_summary.json。
''')
    hashes={str(p.relative_to(output)):animation.sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='output_sha256.json'}
    (output/'output_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('Completed actual-density threshold rendering:',output,flush=True)


if __name__=='__main__':main()
