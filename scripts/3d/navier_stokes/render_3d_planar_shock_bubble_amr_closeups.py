#!/usr/bin/env python3
"""Bubble-following, fixed-scale AMR volume closeups from saved native VTUs.

Blue emphasizes XHe²|grad rho| with faint helium-density context. Orange
emphasizes (1-XHe)²|grad rho|. No time interpolation or geometry smoothing.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import plot_3d_planar_shock_bubble_amr_mpi as amr
import animate_3d_planar_shock_bubble_amr_mpi as animation
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

VERSION = 'planar-amr-volume-closeup-v2'
BLUE = np.array([.42,.72,1.],dtype=np.float32)
ORANGE = np.array([.99,.55,.24],dtype=np.float32)
GAINS = dict(helium_gradient=2.0,air_gradient=.75,helium_density=.025)
DIRECTION = np.array([.18,.98,-.10])
BOUNDS_RB = np.array([[-1.6,-1.5,-1.5],[3.6,1.5,1.5]])
DISPLAY_EXPOSURE = 1.6


def local_view(run, center_x, pixels, *, direction=None, up_axis=None, projected_span=None, bounds_m=None):
    if bounds_m is None:
        center = np.array([center_x,run.mesh.center[1],run.mesh.center[2]])/run.mesh.radius
        lower,upper = center+BOUNDS_RB
    else:
        bounds=np.asarray(bounds_m,dtype=float)
        if bounds.shape!=(2,3) or np.any(bounds[1]<=bounds[0]):raise ValueError('Invalid fixed laboratory bounds')
        lower,upper=bounds/run.mesh.radius
    if np.any(lower < run.mesh.lower/run.mesh.radius) or np.any(upper > run.mesh.upper/run.mesh.radius):
        raise ValueError('Requested fixed-scale closeup leaves the saved domain')
    direction = np.asarray(DIRECTION if direction is None else direction,dtype=float)
    direction = direction/np.linalg.norm(direction)
    up_axis = np.asarray([0.,0.,1.] if up_axis is None else up_axis,dtype=float)
    right = np.cross(direction,up_axis)
    if np.linalg.norm(right)<1e-12:raise ValueError('Camera direction and up axis must be independent')
    right /= np.linalg.norm(right)
    up = np.cross(right,direction)
    corners = np.array(list(product(*zip(lower,upper))))
    outline = np.column_stack((corners@right,corners@up))
    low,high = outline.min(axis=0),outline.max(axis=0)
    if projected_span is None:
        margin = .025*(high-low).max();low -= margin;high += margin
    else:
        span=np.asarray(projected_span,dtype=float)
        if span.shape!=(2,) or np.any(span<=0):raise ValueError('Positive image-plane spans required')
        center_projection=(low+high)/2;low=center_projection-span/2;high=center_projection+span/2
    height = round(pixels*(high[1]-low[1])/(high[0]-low[0]))
    u,v = np.meshgrid(np.linspace(low[0],high[0],pixels),np.linspace(low[1],high[1],height))
    origins = u[...,None]*right+v[...,None]*up
    # Slab intersections also handle exactly axial cameras, without dividing
    # parallel rays by zero or replacing a zero component by a fake tilt.
    entry=np.full(u.shape,-np.inf);end=np.full(u.shape,np.inf);valid=np.ones(u.shape,bool)
    for axis in range(3):
        if abs(direction[axis])<1e-15:
            valid &= (origins[...,axis]>=lower[axis])&(origins[...,axis]<=upper[axis])
        else:
            a=(lower[axis]-origins[...,axis])/direction[axis]
            b=(upper[axis]-origins[...,axis])/direction[axis]
            entry=np.maximum(entry,np.minimum(a,b));end=np.minimum(end,np.maximum(a,b))
    depth=np.where(valid,np.maximum(end-entry,0),0);entry=np.where(valid,entry,0)
    view = amr.volume.View((low[0],high[0],low[1],high[1]),outline,[],origins,direction,entry,depth)
    return view,(np.array([lower,upper])*run.mesh.radius).tolist()


def fast_sample(sampler,points):
    # Leaf index is an exact integer coordinate. Interpolation therefore cannot
    # blend different DG traces, including at coarse/fine interfaces.
    e = sampler.locate(points)
    local = np.clip((points-sampler.lower[e])/sampler.width[e,None],0,1)
    nodes = sampler.run.mesh.nodes
    low = np.clip(np.searchsorted(nodes,local,side='right')-1,0,len(nodes)-2)
    index = low+(local-nodes[low])/(nodes[low+1]-nodes[low])
    coordinates = np.vstack([e,index[:,2],index[:,1],index[:,0]])
    return {q:map_coordinates(values,coordinates,order=1,prefilter=False,mode='nearest')
            for q,values in sampler.fields.items()}


def check_sampling(sampler):
    rng = np.random.default_rng(20261209)
    chosen = rng.integers(0,len(sampler.lower),1200)
    points = sampler.lower[chosen]+sampler.width[chosen,None]*rng.random((len(chosen),3))
    selected = rng.integers(0,len(sampler.lower),24)
    faces = sampler.lower[selected,None,:]+sampler.width[selected,None,None]*np.array(amr.adaptive.cut.CORNERS)[None]
    points = np.vstack([points,faces.reshape(-1,3)])
    expected,_ = sampler.sample(points,list(sampler.fields));actual = fast_sample(sampler,points)
    errors = {q:float(np.max(abs(actual[q]-v))/max(float(abs(v).max()),1.)) for q,v in expected.items()}
    if max(errors.values()) > 2e-13:raise ValueError('Accelerated native-node interpolation disagrees with existing sampler')
    return dict(points=len(points),includes_leaf_faces=True,scaled_max_errors=errors)


def raycast(sampler,view,steps,reference):
    colour = np.zeros((*view.depth.shape,3),dtype=np.float32)
    transmittance = np.ones(view.depth.shape,dtype=np.float32)
    delta = view.depth/steps;valid = view.depth > 0
    for i in range(steps):
        active = valid & (transmittance > .003)
        if not active.any():break
        distance = view.entry[active]+(i+.5)*delta[active]
        points = (view.ray_origins[active]+distance[:,None]*view.direction)*sampler.run.mesh.radius
        values = fast_sample(sampler,points)
        blue = GAINS['helium_gradient']*np.clip((values['helium_gradient']-.04*reference)/(.32*reference),0,1)**1.6
        blue += GAINS['helium_density']*np.clip(values['helium_density']/.2,0,1)**1.2
        orange = GAINS['air_gradient']*np.clip((values['air_gradient']-.06*reference)/(.50*reference),0,1)**1.35
        extinction = blue+orange;opacity = -np.expm1(-delta[active]*extinction)
        weight = transmittance[active]*opacity/np.maximum(extinction,np.finfo(float).tiny)
        colour[active] += (weight*blue)[:,None]*BLUE+(weight*orange)[:,None]*ORANGE
        transmittance[active] *= 1-opacity
        if (i+1)%80==0 or i==steps-1:print(f'  Local ray samples: {i+1}/{steps}',flush=True)
    if not np.isfinite(colour).all() or not np.isfinite(transmittance).all():raise ValueError('Nonfinite rendered image')
    return colour,transmittance


def frame_image(rendering,view,sample,radius,*,title='SHOCK–BUBBLE · LOCAL 3D VIEW',colour_note=None,view_note=None,canvas_width_scale=1.):
    fig = plt.figure(figsize=(12.8*canvas_width_scale,7.2),dpi=150,facecolor='black')
    ax = fig.add_axes([.015,.095,.97,.82])
    amr.volume.draw(ax,(rendering[0]*DISPLAY_EXPOSURE,rendering[1]),view,np.zeros(3))
    x0,x1,y0,y1 = view.extent
    bx,by = x0+.055*(x1-x0),y0+.035*(y1-y0)
    ax.plot([bx,bx+1],[by,by],color='.8',lw=1.2)
    ax.text(bx+.5,by+.025*(y1-y0),f'{radius*1e3:g} mm',ha='center',color='.8',fontsize=9)
    fig.text(.028,.963,title,color='#e6edf7',fontsize=13,weight='semibold')
    fig.text(.972,.963,f't = {sample.time*1e6:.1f} μs   ·   τ = {sample.tau:g}',ha='right',color='#e6edf7',fontsize=12)
    if view_note is None:view_note='Bubble-following window · fixed magnification / orientation / transfer functions · shock travels toward +x'
    fig.text(.028,.929,view_note,
             color='#9cabbc',fontsize=9)
    if colour_note is None:colour_note='BLUE: He-weighted density gradient + faint helium-density context     |     ORANGE: air-weighted density gradient'
    fig.text(.50,.047,colour_note,
             ha='center',color='#aab9ca',fontsize=9)
    return animation.canvas_image(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--pixels',type=int,default=1280);parser.add_argument('--ray-steps',type=int,default=320)
    parser.add_argument('--taus',type=float,nargs='+',default=list(amr.old.FIGURE7_TAUS))
    args = parser.parse_args()
    if args.pixels < 300 or args.ray_steps < 80:parser.error('Use pixels>=300 and ray-steps>=80')
    amr.old.configure_plot_style();output = args.output_dir or args.run/'plots/volume_closeups'
    run = amr.load_run(args.run,output,150);args.cache_dir.mkdir(parents=True,exist_ok=True)
    original = json.loads((args.run/'plots/postprocess_summary.json').read_text())
    rows = [r for r in run.manifest.itertuples(index=False) if any(abs(r.tau-t)<1e-8 for t in args.taus)]
    if len(rows)!=len(args.taus) or np.any(np.diff([r.time for r in rows])<=0):raise ValueError('Requested times must be distinct actual saved states')
    reference = float(original['schlieren_gradient_reference'])
    source_args = SimpleNamespace(volume_pixels=original['volume']['pixels'],ray_steps=original['volume']['ray_steps'],skip_volume=False)
    frames=[];samples=[];reports=[]
    for row in rows:
        history = run.h.loc[abs(run.h.time-row.time)<1e-15].iloc[0]
        sample = amr.old.Snapshot(row.stem,row.time,row.tau)
        view,bounds = local_view(run,float(history.helium_center_x),args.pixels)
        key = dict(version=VERSION,source=amr.cache_identity(run,row,source_args),pixels=args.pixels,steps=args.ray_steps,
                   center_x=float(history.helium_center_x),bounds_Rb=BOUNDS_RB.tolist(),direction=DIRECTION.tolist(),
                   gains=GAINS,gradient_reference=reference,blue=BLUE.tolist(),orange=ORANGE.tolist())
        fingerprint = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
        cache_path = args.cache_dir/(row.stem+'.npz');cached=False
        if cache_path.exists():
            with np.load(cache_path,allow_pickle=False) as data:
                if str(data['fingerprint'])==fingerprint:
                    rendering=(data['colour'],data['transmittance']);report=json.loads(str(data['report']));cached=True
        if not cached:
            print('Reading actual native AMR fields:',sample.label,flush=True)
            sampler,report = amr.read_volume(run,row)
            previous = next(v for v in original['validation'] if v['stem']==row.stem)
            for q in ['mesh_revision','mpi_pieces','leaf_elements','global_field_extrema']:
                if report[q]!=previous[q]:raise ValueError('Source differs from previously validated batch: '+q)
            x = np.clip(sampler.fields['X_He'],0,1);g = sampler.fields['density_gradient_magnitude']
            fields = dict(helium_density=sampler.fields['rho_helium'],helium_gradient=x*x*g,air_gradient=(1-x)**2*g)
            light = amr.Sampler(run,sampler.owner,sampler.lower,sampler.width,fields,sampler.ids)
            del sampler,x,g
            report['fast_sampling_check']=check_sampling(light)
            print('Rendering bubble-following closeup:',sample.label,flush=True)
            rendering=raycast(light,view,args.ray_steps,reference);del light,fields
            np.savez_compressed(cache_path,fingerprint=fingerprint,report=json.dumps(report),colour=rendering[0],transmittance=rendering[1])
        else:print('Using source-verified local-render cache:',sample.label,flush=True)
        report.update(source_fingerprint=key['source'],local_render_fingerprint=fingerprint,window_bounds_m=bounds,
                      helium_center_x_m=float(history.helium_center_x),render_pixels=list(view.depth.shape[::-1]),
                      maximum_ray_step_mm=float(view.depth.max()*run.mesh.radius/args.ray_steps*1e3))
        frame=frame_image(rendering,view,sample,run.mesh.radius)
        frame.save(output/(row.stem+'_closeup.png'));frames.append(frame);samples.append(sample);reports.append(report)
    if len(frames)>1:
        times=np.array([s.time for s in samples])
        durations=(np.maximum(1,np.rint(np.diff(times)/(times[-1]-times[0])*600)).astype(int)*10).tolist()+[1400]
        gifs=[animation.encode_gif([f.resize((1440,810),Image.Resampling.LANCZOS) for f in frames],
                                  output/'planar_amr_volume_closeup.gif',durations)]
    else:gifs=[]
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str((args.run/'plots/volume_closeups').resolve()),
             '--cache-dir',str(args.cache_dir.resolve()),'--pixels',str(args.pixels),'--ray-steps',str(args.ray_steps),'--taus',*map(str,args.taus)]
    (output/'plot_command.txt').write_text(shlex.join(command)+'\n')
    summary=dict(source=str(args.run.resolve()),algorithm_version=VERSION,script_sha256=animation.sha256(Path(__file__)),
                 actual_times_us=[s.time*1e6 for s in samples],actual_taus=[s.tau for s in samples],
                 transfer_functions=dict(gains=GAINS,blue=BLUE.tolist(),orange=ORANGE.tolist(),gradient_reference=reference,display_exposure=DISPLAY_EXPOSURE,
                     gradient_mapping='Blue: clip((g-0.04Gref)/(0.32Gref),0,1)^1.6; orange: clip((g-0.06Gref)/(0.50Gref),0,1)^1.35',
                     blue_channel='XHe^2 |grad rho| plus faint rho_helium context',orange_channel='(1-XHe)^2 |grad rho|'),
                 window_bounds_Rb=BOUNDS_RB.tolist(),camera_direction=(DIRECTION/np.linalg.norm(DIRECTION)).tolist(),
                 fixed_physical_magnification=True,geometry_smoothing=False,temporal_interpolation=False,validation=reports,gifs=gifs,
                 sampling='Independent DG leaf traces; convex interpolation between adjacent native LGL nodes; no global field reconstruction',
                 solver_executed=False,original_data_modified=False)
    (output/'closeup_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (output/'README.md').write_text(f'''# AMR 激波–氦泡：局部三维放大 / {args.run.name}

黑底蓝橙双通道体绘制，包含 {len(frames)} 张 1920×1080 PNG{ ' 和一份六帧循环 GIF' if len(frames)==6 else '' }，只使用实际保存时刻。窗口随氦质心沿 x 平移，倍率、观察方向、物理范围和传递函数跨时刻固定。

相对氦质心的窗口为 x/Rb∈[-1.6,3.6]，y/Rb,z/Rb∈[-1.5,1.5]；标尺为 Rb={run.mesh.radius*1e3:g} mm。该框是显示裁剪范围，平面在边缘终止不代表物理波面在那里终止。后期气泡与入射波的真实距离保留。

蓝色主要显示 XHe²|∇ρ|，叠加很淡的氦偏密度以保留气泡整体轮廓；橙色显示 (1−XHe)²|∇ρ|。与原全域图中“蓝色仅为氦偏密度”的通道含义不同。梯度使用共享 Gref={reference:.6f} kg/m⁴ 的阈值和幂函数映射；弱于 0.04Gref（蓝）或 0.06Gref（橙）的梯度不发光，以突出强梯度结构。节点上构造通道，然后在原 AMR 叶内相邻 LGL 节点之间凸插值。降低橙色不透明度以便看清其后的氦区，合成亮度统一乘 {DISPLAY_EXPOSURE:g} 倍。颜色、亮度和透明度是显示映射，不能代替定量密度、组分或压力值，也不能据不可见的弱梯度判断波不存在。

直接从每帧全部 MPI 原生 VTU 重新读取和校验，没有放大旧 PNG，没有跨单元平均、几何平滑或添加细节。与已有采样器对随机点及单元面节点的插值结果逐一核对，快速插值的单元编号始终是精确整数，保持 DG 两侧迹独立。实际计算网格不因显示加密而提高分辨率。

放大后可见的规则横纵条纹也可能包含 DG 迹跳跃、AMR 层级与节点采样的影响，不能直接作为物理失稳或细小湍流结构的证据。请与已有密度切片、剖面和 AMR 网格图对照。

GIF 停留时间按相邻物理时刻间隔设置，末帧停留 1.4 s 后循环，没有时间插值。相机随氦质心平移，因此整体平移应结合此前实验室坐标图或 helium_center_x 历史判断。

本目录为新增输出，不替换此前全域图或动图。采样与体积分校验、窗口位置、逐帧步距、传递函数和 GIF 解码结果见 closeup_summary.json。复现命令见 plot_command.txt。仅进行后处理，没有运行 CFD 或改动原始数据。
''')
    hashes={str(p.relative_to(output)):animation.sha256(p) for p in sorted(output.rglob('*')) if p.is_file() and p.name!='output_sha256.json'}
    (output/'output_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print('Completed local volume views:',output,flush=True)


if __name__=='__main__':main()
