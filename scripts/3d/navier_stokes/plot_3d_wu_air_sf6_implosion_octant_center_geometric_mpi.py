#!/usr/bin/env python3
"""Postprocess saved Wu centre-assignment/geometric-buffer MPI output as PNG.

Reuses the Wu native-field reader and paper-style figures. No CFD is executed.
The centre is assigned fluid, not a solid wall; tracked events are proxies.
"""
from __future__ import annotations
import argparse
import json
import shlex
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm
import plot_3d_wu_air_sf6_implosion_octant_amr_mpi as w

CHANNELS=['mean','x','y','z','xy','xz','yz','xyz']
CONSERVED=['momentum_x','momentum_y','momentum_z','energy','mass_air','mass_SF6']


def read_diagnostics(run):
    folder=run['folder'];d={name:pd.read_csv(folder/(name+'.csv'),float_precision='round_trip') for name in
        ['wave_tracks','wave_candidates','wave_events','fixed_radius_pressure','center_assignment_audit','root_axis_coordinates']}
    d['summary']=pd.read_csv(folder.parent/'comparison_summary.csv',float_precision='round_trip').iloc[0]
    d['plan']=pd.read_csv(folder.parent/'comparison_plan.csv',float_precision='round_trip').iloc[0]
    h=run['h'];a=d['center_assignment_audit'];errors={}
    if np.any(np.diff(a.time)<0):raise ValueError('Centre audit is not time ordered')
    indices=np.searchsorted(a.time.to_numpy(),h.time.to_numpy()+1e-15,side='right')-1
    if np.any(indices<0):raise ValueError('Centre audit misses the initial projection')
    for q in CONSERVED:
        raw=h['change_'+q]+h['boundary_integral_'+q]-h['sponge_integral_'+q]
        corrected=raw-h['core_integral_'+q]-h['positivity_integral_'+q]
        scale=max(1.,abs(h['integral_'+q].iloc[0]))
        errors['raw_formula_'+q]=float(abs(raw-h['raw_balance_'+q]).max())
        errors['corrected_formula_'+q]=float(abs(corrected-h['balance_'+q]).max())
        if max(errors['raw_formula_'+q],errors['corrected_formula_'+q])/scale>1e-10:raise ValueError('Budget convention disagrees: '+q)
        for source,target in [('change_','core_integral_'),('absolute_change_','core_absolute_integral_'),
                              ('raw_absolute_change_','core_raw_absolute_integral_'),('positivity_change_','positivity_integral_')]:
            error=float(abs(a[source+q].cumsum().to_numpy()[indices]-h[target+q]).max());errors['audit_'+target+q]=error
            if error/scale>1e-10:raise ValueError('Centre audit accumulation differs: '+target+q)
    f=d['fixed_radius_pressure'];volume=np.pi*f.radius**3/6
    if not np.allclose(f.octant_volume,volume,rtol=1e-12,atol=0) or not np.allclose(f.quadrature_weight_sum,1.,rtol=1e-12,atol=0):raise ValueError('Fixed sphere quadrature weights/volumes disagree')
    if not np.allclose(f.pressure_integral,f.mean_pressure*f.octant_volume,rtol=1e-12,atol=1e-15):raise ValueError('Fixed sphere pressure integral disagrees')
    for radius,part in f.groupby('radius'):
        if np.any(np.diff(part.time)<=0) or not np.allclose(part.peak_mean_pressure,np.maximum.accumulate(part.mean_pressure),rtol=1e-12):raise ValueError('Fixed sphere pressure peak/clock inconsistent')
    tracks=d['wave_tracks']
    for channel,part in tracks.groupby('channel'):
        if channel not in CHANNELS or np.any(np.diff(part.time)<=0):raise ValueError('Invalid track channel/clock')
        for direction in ['inward','outward']:
            status=part[direction+'_status'];radius=part[direction+'_radius_proxy']
            if not status.isin([-1,0,1,2]).all() or radius[status!=1].notna().any() or (radius[status==1]<=0).any():raise ValueError('Track radius/status mismatch')
    if d['summary']['case']!=d['plan']['case'] or d['plan'].center_assignment!='nearest' or d['plan'].buffer_distribution!='geometric':raise ValueError('Unexpected comparison configuration')
    for q,target in [('energy','signed_energy'),('mass_SF6','signed_mass_SF6')]:
        if not np.isclose(h['core_integral_'+q].iloc[-1],d['summary'][target],rtol=1e-12,atol=1e-15):raise ValueError('Parent comparison summary disagrees')
    d['audit_errors']=errors
    return d


def decorate_time(axes,run):
    for ax in np.asarray(axes).flat:
        ax.set(xlabel='Absolute time [μs]',xlim=(0,run['h'].time.iloc[-1]*1e6));ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False)


def plot_waves(run,d):
    tracks=d['wave_tracks'];events=d['wave_events'];candidate=d['wave_candidates'];mean=tracks.loc[tracks.channel=='mean']
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
    for q,label in [('inward_radius_proxy','Inward candidate'),('outward_radius_proxy','Outward candidate'),('interface_radius_proxy','Outermost YSF6=.5')]:
        axes[0].plot(mean.time*1e6,mean[q].where(mean[q]>0)*1e3,label=label)
    axes[0].axhspan(0,5,color='.5',alpha=.15,label='Assigned fluid core');axes[0].axhline(7.5,color='.5',ls='--',lw=.7,label='Wave detection gate')
    axes[0].set_ylabel('Radius proxy [mm]')
    for q,label in [('inward_status','Inward status'),('outward_status','Outward status')]:axes[1].step(mean.time*1e6,mean[q],where='post',label=label)
    axes[1].set(ylabel='Status',yticks=[-1,0,1,2]);decorate_time(axes,run)
    fig.suptitle('Angular-mean wave/interface proxies · actual diagnostic times')
    w.save_figure(fig,run,'50_wave_tracks_mean','Status 1=selected, 0=missing, 2=ambiguous, −1=not enabled. Missing/ambiguous fronts remain gaps; no zero is interpreted as focus.')
    fig,axes=plt.subplots(2,4,figsize=(17,9))
    for ax,channel in zip(axes.flat,CHANNELS):
        part=tracks.loc[tracks.channel==channel]
        for q,label in [('inward_radius_proxy','inward'),('outward_radius_proxy','outward'),('interface_radius_proxy','interface')]:ax.plot(part.time*1e6,part[q].where(part[q]>0)*1e3,label=label,lw=1)
        ax.axhspan(0,5,color='.6',alpha=.2);ax.set(title=channel,ylabel='Radius [mm]',ylim=(0,157))
    decorate_time(axes,run);fig.suptitle('Directional wave/interface tracking · each channel has its own proxy event')
    w.save_figure(fig,run,'51_wave_tracks_directions','Perturbed interfaces have no single global impact/reshock time. The mean channel is angular-mean based; others are directional ray proxies.')
    fig,axes=plt.subplots(1,2,figsize=(13,6.8),sharey=True)
    for ax,key,title in zip(axes,['first_impact','reshock'],['First impact bracket','Reshock bracket']):
        for i,channel in enumerate(CHANNELS):
            row=events.loc[events.channel==channel].iloc[0];value=row[key+'_estimate'];lo=row[key+'_lower'];hi=row[key+'_upper']
            if np.isfinite([value,lo,hi]).all():ax.errorbar(value*1e6,i,xerr=np.array([[max(0,value-lo)],[max(0,hi-value)]])*1e6,fmt='o',capsize=4,color=f'C{i%10}')
        ax.set(xlabel='Absolute time [μs]',title=title,yticks=range(8),yticklabels=CHANNELS);ax.grid(alpha=.2)
    fig.suptitle('Event estimates and adjacent-sample brackets · eight independent channels')
    w.save_figure(fig,run,'52_wave_event_brackets','Brackets describe diagnostic sampling only, not total error. They do not establish simultaneous full-interface impact or reshock.')
    fig,axes=plt.subplots(2,1,figsize=(12,9),sharex=True)
    cm=candidate.loc[candidate.channel=='mean'];lo=max(float(cm.relative_pressure_jump.min()),1e-12);hi=float(cm.relative_pressure_jump.max())
    for ax,direction,title in zip(axes,[-1,1],['Inward pressure/compression candidates','Outward pressure/compression candidates']):
        part=cm.loc[cm.direction==direction]
        im=ax.scatter(part.time*1e6,part.radius*1e3,c=part.relative_pressure_jump,norm=LogNorm(lo,hi),cmap='viridis',s=5,alpha=.7,rasterized=True)
        q='inward_radius_proxy' if direction<0 else 'outward_radius_proxy';ax.plot(mean.time*1e6,mean[q]*1e3,color='red',lw=1,label='Selected proxy')
        ax.plot(mean.time*1e6,mean.interface_radius_proxy*1e3,color='black',ls='--',lw=.8,label='Interface proxy');ax.set(title=title,ylabel='Radius [mm]');fig.colorbar(im,ax=ax,label='Relative pressure jump')
    decorate_time(axes,run);fig.suptitle('Candidate audit · angular-mean channel')
    w.save_figure(fig,run,'53_wave_candidates_mean','All reported candidates are retained. A selected curve can switch branches; inspect exported pressure/velocity profiles to assess a candidate.')


def plot_fixed_pressure(run,d):
    f=d['fixed_radius_pressure'];fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True);peaks=[]
    for ax,(radius,part) in zip(axes,f.groupby('radius')):
        peak=part.loc[part.mean_pressure.idxmax()];ax.plot(part.time*1e6,part.mean_pressure*1e-5,label=f'R={radius*1e3:g} mm')
        ax.plot(peak.time*1e6,peak.mean_pressure*1e-5,'ro');ax.annotate(f'{peak.mean_pressure*1e-5:.3g} bar at {peak.time*1e6:g} μs',(peak.time*1e6,peak.mean_pressure*1e-5),xytext=(12,-24),textcoords='offset points',fontsize=9)
        ax.set_ylabel('Sphere mean pressure [bar]');peaks.append(dict(radius_mm=radius*1e3,time_us=peak.time*1e6,mean_pressure_Pa=peak.mean_pressure))
    decorate_time(axes,run);fig.suptitle('Fixed octant-ball volume-mean pressure · R=10,20,40 mm')
    w.save_figure(fig,run,'54_fixed_sphere_pressure','Source spherical quadrature, including r² weights; volumes=πR³/6 and weight sums checked. These are sampled mean peaks, not single-node pressure peaks.')
    d['pressure_peaks']=peaks


def plot_core_audit(run,d):
    h=run['h'];t=h.time*1e6;a=d['center_assignment_audit'];summary=d['summary'];mass=summary.main_baseline_mass;energy=summary.main_baseline_energy
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    axes[0,0].step(t,h.core_nodes,where='post',label='Target nodes');axes[0,0].step(t,h.core_elements,where='post',label='Target leaves');axes[0,0].set_ylabel('Target count')
    axes[0,1].plot(t,h.core_quadrature_volume,label='LGL target volume');axes[0,1].axhline(np.pi*.005**3/6,color='.5',ls='--',label='Geometric octant ball');axes[0,1].set_ylabel('Volume [m³]')
    axes[1,0].plot(t,h.core_donor_distance_max*1e3,label='Maximum donor distance');axes[1,0].axhline(5,color='.5',ls='--',label='Core radius');axes[1,0].set_ylabel('Distance [mm]')
    axes[1,1].plot(t,h.core_calls);axes[1,1].set_ylabel('Accepted projection hook calls')
    decorate_time(axes,run);fig.suptitle('Nearest-exterior-node assignment · actual target geometry and schedule')
    w.save_figure(fig,run,'55_center_assignment_geometry','Core r<5 mm remains fluid. Discrete target-node volume differs from exact ball volume; smooth plotted geometry does not increase core resolution.')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for q in ['mass_air','mass_SF6']:
        axes[0,0].plot(t,100*h['core_integral_'+q]/mass,label=q);axes[0,1].plot(t,100*h['core_absolute_integral_'+q]/mass,label=q)
    axes[0,0].set_ylabel('Signed assignment / initial MAIN mass [%]');axes[0,1].set_ylabel('Effective absolute / initial MAIN mass [%]')
    axes[1,0].plot(t,100*h.core_integral_energy/energy,label='Signed');axes[1,0].plot(t,100*h.core_absolute_integral_energy/energy,label='Effective absolute');axes[1,0].set_ylabel('Assignment / initial MAIN energy [%]')
    axes[1,1].plot(t,100*h.core_raw_absolute_integral_energy/energy,label='Raw operation absolute');axes[1,1].plot(t,100*h.core_absolute_integral_energy/energy,label='RK-effective absolute');axes[1,1].set_ylabel('Absolute / initial MAIN energy [%]')
    decorate_time(axes,run);fig.suptitle('Centre-assignment changes · main-box normalisation avoids buffer dilution')
    w.save_figure(fig,run,'56_center_assignment_contributions','Baseline MAIN mass/energy are from the parent summary before first centre assignment. Signed, RK-weighted absolute and raw operation-absolute sums have distinct meanings.')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,q,scale in [(axes[0,0],'mass_air',mass),(axes[0,1],'mass_SF6',mass),(axes[1,0],'energy',energy)]:
        for prefix,label,style in [('raw_balance_','Raw','--'),('core_integral_','Centre correction',':'),('positivity_integral_','Positivity','-.'),('balance_','Corrected','-')]:ax.plot(t,100*h[prefix+q]/scale,style,label=label)
        ax.set_ylabel(q+' / initial MAIN scale [%]')
    axes[1,1].plot(t,h.core_theta_change,label='Signed θ modification');axes[1,1].plot(t,h.core_theta_absolute_change,label='Effective absolute θ modification');axes[1,1].set_ylabel('Integrated θ modification [m³]')
    decorate_time(axes,run);fig.suptitle('Raw and corrected cumulative balances · centre and positivity separated')
    w.save_figure(fig,run,'57_raw_corrected_budgets_main_scale','Corrected=raw−centre−positivity. θ is not conserved. Near-zero corrected balance does not imply a negligible assignment model contribution.')
    fig,axes=plt.subplots(2,2,figsize=(13,8));ta=a.time*1e6
    axes[0,0].plot(ta,100*a.change_mass_SF6/mass,lw=.6);axes[0,0].set_ylabel('Signed SF6 event change / MAIN mass [%]')
    axes[0,1].plot(ta,100*a.change_energy/energy,lw=.6);axes[0,1].set_ylabel('Signed energy event change / MAIN E [%]')
    axes[1,0].plot(ta,100*a.absolute_change_mass_SF6/mass,lw=.6);axes[1,0].set_ylabel('Absolute SF6 event change / MAIN mass [%]')
    axes[1,1].plot(ta,100*a.absolute_change_energy/energy,lw=.6);axes[1,1].set_ylabel('Absolute energy event change / MAIN E [%]')
    decorate_time(axes,run);fig.suptitle('Accepted assignment audit · initial, step and mesh-change records')
    w.save_figure(fig,run,'58_center_assignment_event_increments','Each value is an accepted event increment, not a time derivative. Initial and same-time mesh events are retained; no smoothing or averaging is applied.')


def plot_buffer(run,d):
    table=d['root_axis_coordinates'];fig,axes=plt.subplots(2,2,figsize=(13,9))
    for axis,part in table.groupby('axis'):
        q=part.loc[part.edge>0];label='xyz'[int(axis)]
        axes[0,0].plot(part.edge,part.coordinate*1e3,'o-',label=label);axes[0,1].semilogy(q.edge,q.preceding_width*1e3,'o-',label=label)
        axes[1,0].plot(q.edge.iloc[1:],q.preceding_width.to_numpy()[1:]/q.preceding_width.to_numpy()[:-1],'o-',label=label)
    axes[0,0].set(xlabel='Root edge index',ylabel='Coordinate [mm]');axes[0,1].set(xlabel='Root interval index',ylabel='Root width [mm]');axes[1,0].set(xlabel='Root interval index',ylabel='Adjacent root-width ratio')
    axes[1,1].axis('off');axes[1,1].text(.05,.85,'Main cube: 157 mm per axis\n8 root intervals; finest h=2.453125 mm\n12 stretched buffer intervals per axis\nActual outer face: 1957 mm\nNo damping/sponge\n5 mm core: assigned fluid, not a solid',transform=axes[1,1].transAxes,va='top',fontsize=11,linespacing=1.7)
    for ax in axes.flat[:3]:ax.axvline(8,color='.5',ls='--',lw=.8);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Actual geometric root mesh · three axes · main/buffer seam at index 8')
    w.save_figure(fig,run,'59_geometric_root_mesh','Root widths are not all equal. Subdivision scales all three local root widths; native leaf geometry was verified against these actual coordinates.')
    h=run['h'];t=h.time*1e6;fig,axes=plt.subplots(2,2,figsize=(12,8))
    axes[0,0].plot(t,h.leaf_elements-h.buffer_leaf_elements,label='Main');axes[0,0].plot(t,h.buffer_leaf_elements,label='Buffer');axes[0,0].set_ylabel('Actual leaves')
    axes[0,1].plot(t,h.buffer_leaf_elements/h.leaf_elements);axes[0,1].set_ylabel('Buffer share of leaves')
    axes[1,0].plot(t,h.buffer_pressure_relative_max*100);axes[1,0].set_ylabel('Maximum buffer pressure deviation [%]')
    axes[1,1].semilogy(t,np.maximum(h.buffer_Y_SF6_max,1e-30));axes[1,1].set_ylabel('Maximum buffer YSF6')
    decorate_time(axes,run);fig.suptitle('Stretched-buffer response and AMR allocation')
    w.save_figure(fig,run,'60_buffer_response','Pressure deviation is relative to the static high-pressure driver. It is a buffer-response diagnostic, not an isolated reflected-wave measurement.')


def plot_probe_profiles(run,d):
    folder=run['output']/'probe_profiles';folder.mkdir(exist_ok=True);checks=[]
    variables=[('rho','ρ [kg/m³]',1),('radial_velocity','u_r [m/s]',1),('pressure','pθ [bar]',1e-5),('temperature','T [K]',1),('Y_SF6','YSF6',1)]
    for s in run['samples'].itertuples(index=False):
        table=pd.read_csv(run['folder']/(s.stem+'_probe_profiles.csv'),float_precision='round_trip')
        primitive=[q for q in table.columns if q not in ['channel','pressure_angular_rms']]
        if set(table.channel)!=set(CHANNELS) or not np.isfinite(table[primitive].to_numpy()).all() or not np.isfinite(table.loc[table.channel=='mean','pressure_angular_rms']).all():raise ValueError('Incomplete/nonfinite primitive or angular-mean RMS probe profile')
        fig,axes=plt.subplots(2,3,figsize=(14,9))
        for i,channel in enumerate(CHANNELS):
            part=table.loc[table.channel==channel]
            if len(part)!=257 or not np.allclose(part.radius,np.linspace(0,run['m']['rmax'],257),rtol=0,atol=1e-13):raise ValueError('Probe radius grid differs')
            for ax,(q,title,scale) in zip(axes.flat,variables):ax.plot(part.radius*1e3,part[q]*scale,label=channel,lw=1.8 if i==0 else .8,color='black' if i==0 else f'C{i-1}');ax.set(xlabel='r [mm]',ylabel=title,xlim=(0,157))
        mean=table.loc[table.channel=='mean'];axes[1,2].plot(mean.radius*1e3,mean.pressure_angular_rms/np.maximum(mean.pressure,1e-30));axes[1,2].set(xlabel='r [mm]',ylabel='Fixed-radius angular RMS(p) / mean(p)',xlim=(0,157))
        for ax in axes.flat:ax.axvspan(0,5,color='.5',alpha=.12);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8,ncol=3);fig.suptitle(f'Exported 257-radius probes · t={s.time*1e6:g} μs')
        fig.text(.5,.015,'Saved primitive-field convex sampling with positive-side face ownership. Black: angular mean; shading: assigned 5 mm fluid core. No cross-shock spline.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.06,1,.94),h_pad=2.8);fig.savefig(folder/(s.stem+'_probe_profiles.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)
        checks.append(dict(stem=s.stem,channels=8,radii_per_channel=257,directional_pressure_angular_rms='Not defined; source NaNs retained, only angular-mean RMS is plotted'))
    d['probe_checks']=checks


def plot_center_fields(run,snapshots):
    targets=[370e-6,run['h'].loc[run['h'].temperature_max.idxmax(),'time']];chosen=[min(snapshots,key=lambda s:abs(s['time']-t)) for t in targets]
    fig,axes=plt.subplots(2,3,figsize=(14,10));theta=np.linspace(0,np.pi/2,200)
    for row,s in enumerate(chosen):
        p=s['planes']['xz'];selected=(p['grid'].x<=15)&(p['grid'].y<=15)
        for ax,(q,title,scale,cmap) in zip(axes[row],[('temperature','T [K]',1,'inferno'),('center_donor_distance','Donor distance [mm]',1e3,'viridis'),('rho','ρ [kg/m³]',1,'magma')]):
            values=p['values'][q][selected]*scale;lo=float(values.min());hi=float(values.max());hi=max(hi,lo+1e-12)
            im=w.draw_plane(ax,run,p,q,Normalize(lo,hi),cmap,scale,limit=15);ax.plot(5*np.cos(theta),5*np.sin(theta),'w--',lw=.9);ax.set_title(f'{title} · {s["time"]*1e6:g} μs',fontsize=10);fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Central native traces · assigned-region edge and donor-distance field')
    w.save_figure(fig,run,'62_center_fields_zoom','Dashed radius 5 mm is the assignment boundary, not a wall. Actual saved frames nearest 370 μs and the recorded global temperature-peak time are shown.')


def write_report(run,snapshots,d,args):
    out=run['output'];times=np.array([s['time'] for s in snapshots]);targets=[]
    for figure,ratios in [('5',[.11,.35,.7,.92,1.35,1.52,1.7,1.92]),('6',[0,.7,1.7,8.1]),('10',[3.])]:
        for ratio in ratios:
            target=ratio*w.PAPER_TS;i=int(np.argmin(abs(times-target)))
            targets.append(dict(paper_figure=figure,paper_ratio=ratio,paper_time_us=target*1e6,nearest_saved_time_us=float(times[i]*1e6),
                                difference_us=float((times[i]-target)*1e6),exact_match=bool(abs(times[i]-target)<1e-12)))
    pd.DataFrame(targets).to_csv(out/'paper_time_availability.csv',index=False)
    pngs=sorted(str(p.relative_to(out)) for p in out.rglob('*.png'));h=run['h'];summary=d['summary']
    metrics={}
    for q in ['temperature_max','pressure_max','closure_linf','mixing_width']:
        i=h[q].idxmax();metrics[q]=dict(maximum=float(h[q].loc[i]),time_us=float(h.time.loc[i]*1e6))
    metrics['final_core_SF6_mass_change_over_initial_SF6']=float(h.core_integral_mass_SF6.iloc[-1]/h.integral_mass_SF6.iloc[0])
    metrics['final_core_energy_over_initial_MAIN_energy']=float(h.core_integral_energy.iloc[-1]/summary.main_baseline_energy)
    report=dict(source=str(run['folder'].resolve()),parameters=run['parameters'],paper_pdf=str(args.paper.resolve()) if args.paper else None,paper_ts_us=370.,
                actual_times_us=(times*1e6).tolist(),png_files=pngs,paper_time_availability=targets,validation=[s['report'] for s in snapshots],
                mesh=dict(main_length_m=run['m']['length'],outer_length_m=run['m']['domain_length'],main_finest_h_m=run['m']['h'],
                          roots_per_axis=list(run['m']['root_shape']),main_roots_per_axis=list(run['m']['main_roots']),main_finest_equivalent=run['m']['k'],mpi_ranks=run['m']['ranks']),
                centre=dict(mode='nearest exterior LGL node, whole seven-variable copy',radius_m=run['m']['center_radius'],not_a_solid_wall=True,
                            accepted_audit_rows=len(d['center_assignment_audit']),audit_vs_history_absolute_errors=d['audit_errors']),
                fixed_sphere_pressure_peaks=d['pressure_peaks'],wave_event_proxies=d['wave_events'].to_dict('records'),probe_profile_checks=d['probe_checks'],
                comparison_plan=d['plan'].to_dict(),comparison_summary=summary.to_dict(),key_metrics=metrics,
                budget_convention='raw=change+boundary-sponge; corrected=raw-core-positivity; cumulative quantities',
                closure_conventions=dict(exported='p_theta/p_EOS-1',spatial_signed='(p_EOS-p_theta)/p_theta'),
                original_data_modified=False,solver_executed=False,geometric_smoothing=False,
                limitations=['Only one fine-nearest-geometric Ma1.5 case; no controlled centre/buffer/refinement comparison.',
                             'Paper Fig6 late time 8.1ts and Fig10 multiple-Mach 3ts fields are unavailable.',
                             'Display fields are reconstructed only inside MAIN; full-domain integrals include the large buffer.',
                             'Wave events are directional or angular-mean proxies; no exact unique global impact/reshock is assigned.'])
    (out/'postprocess_summary.json').write_text(json.dumps(report,indent=2,default=lambda x:x.item())+'\n')
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str(args.run.resolve()/'plots'),
             '--cache-dir',str(args.cache_dir.resolve()),'--dpi',str(args.dpi),'--pixels',str(args.pixels),'--camera',*[str(x) for x in args.camera],'--roll',str(args.roll)]
    if args.paper:command+=['--paper',str(args.paper.resolve())]
    (out/'plot_command.txt').write_text(shlex.join(command)+'\n')
    (out/'README.md').write_text(f'''# Wu air–SF6 / centre assignment + geometric buffer / {args.run.name}

对既有数据生成 {len(pngs)} 张PNG，输出在本batch的plots内。入口脚本：{Path(__file__).resolve()}；复用同目录Wu共用作图和VTU读取/渲染代码。没有运行CFD、修改原始流场、安装依赖或生成矢量图。

## 本批配置

实际数据为fine-nearest-geometric这一组，Ma=1.5、N=3、512个MPI进程，8帧：0、81.4、200、259、370、529.1、629、710.4 μs。主体是[0,0.157]³ m，最细等效64³，h=2.453125 mm；外接每轴12个几何拉伸根区间，远端到1.957 m，海绵关闭。主体和外层接缝是轴对齐立方体边界，不能画成球壳阻尼层。

中心r<5 mm为最近球外LGL节点的七变量复制区，仍是流体；不是固体球或不可穿透壁。目标节点和供体距离直接读取VTK和审计CSV。不得把这批与旧0.2 m箱体、关闭中心复制/开启海绵的算例之差单独归因为某一种处理效果；本批没有匹配的none/linear/coarse组合数据。

## 论文对应主图

- [Figure 1式：初始完整球面](01_fig1_initial_saved_field_mirror.png)；[参数几何与保存场对照](01_fig1_prescribed_vs_saved.png)。完整球体是实际正八分体镜像，物理幅度乘1。
- [Figure 2式：主体初始密度布局](02_fig2_initial_density_setup.png)。标出5 mm赋值区，实际拉伸网格见59图。
- [Figure 5式：八个真实时刻密度](03_fig5_density_y0_actual_times_local.png)；[对数密度演化](30b_log_evolution_rho.png)，[对数压力演化](30b_log_evolution_pressure.png)。保留全值域线性色图，补充对数色标以查看中心和外围波系。
- [Figure 6式：可用对应时刻](04_fig6_available_matching_times.png)；[全部八帧界面](04b_interface_all_saved_times.png)。原始独立DG面与连续显示面逐帧对照在surface_comparisons中。
- [Figure 10式：最终三个正交组分切面](05_fig10_style_Yair_final_three_planes.png)。仅借用Yair的0–1色标和布局，本批没有原文多Mach在t/ts=3的比较数据。

论文ts=370 μs仅作原文时间归一化，不当作本批精确汇聚时刻。Figure 5并非所有原文时刻均有保存场；Figure 6的8.1ts也不在本批时间范围内。精确对应关系见paper_time_availability.csv。没有把最近帧重标为目标时刻，也没有制作时间插值流场。

## 新增诊断图

- [50：角向平均波/界面轨迹与状态](50_wave_tracks_mean.png)；[51：八通道轨迹](51_wave_tracks_directions.png)；[52：首次作用和再冲击括区间](52_wave_event_brackets.png)；[53：全部平均场波候选](53_wave_candidates_mean.png)。状态1有效；0缺失、2歧义、−1未启动均断线。5 mm为赋值区，7.5 mm为检测门槛。中心门控和首次见到出射候选都不是精确反射时间。
- [54：固定10/20/40 mm球内平均压力](54_fixed_sphere_pressure.png)。采用源程序球积分与r²权重，八分球体积πR³/6、权重和及压力积分均核对。它不同于64个有限壳的节点落点分箱，也不是单节点峰压。峰值仅指已采样平均压力的峰值。
- [55：中心节点/体积/供体距离](55_center_assignment_geometry.png)；[56：带符号、RK有效绝对和原始绝对赋值量](56_center_assignment_contributions.png)；[57：原始及修正收支](57_raw_corrected_budgets_main_scale.png)；[58：接受事件增量](58_center_assignment_event_increments.png)。逐事件累计已与history核对。
- [59：实际几何根网格](59_geometric_root_mesh.png)；[60：缓冲区响应与AMR分配](60_buffer_response.png)。缓冲压力相对变化包含实际波响应，不等同于被单独识别的反射波幅。
- [导出的257半径探针剖面](probe_profiles)，8帧各含角向平均和七方向；其压力角向RMS在同一半径比较。源程序使用原始量的凸三线性采样和正侧面归属，不能将它与独立DG左右迹的原生射线混为一谈。
- [62：中心温度、密度及供体距离放大](62_center_fields_zoom.png)。虚线标复制区边缘，没有新增壁面。所有显示帧均为真实保存时刻。

10–38图保留材料层半径、W及增长率、温度/压力极值、闭合差、收支、AMR、球壳剖面、HG、纹影和本地DG梯度等图。directional_profiles保留叶内独立DG射线端点；不删重复坐标、不跨激波作三次样条。

## 收支与归一化

raw_balance=ΔI+boundary_integral−sponge_integral；balance=raw_balance−core_integral−positivity_integral。均为累计量，不是瞬时变化率。初始基准在第一次中心复制前定义，Initial的改变量可非零。θ非守恒，仅报告复制改变量。修正残差很小不等于复制模型的贡献可忽略。

全域包含很大的高压静止空气缓冲体，初始质量{summary.baseline_mass:.6g} kg、能量{summary.baseline_energy:.6g} J；主体初始质量{summary.main_baseline_mass:.6g} kg、能量{summary.main_baseline_energy:.6g} J。因此56/57图优先按主体基准归一化，14图保留全域口径。最终中心累计SF6带符号改量/初始SF6质量={100*metrics['final_core_SF6_mass_change_over_initial_SF6']:.6g}%；中心累计能量/主体初始能量={100*metrics['final_core_energy_over_initial_MAIN_energy']:.6g}%。这些是模型操作改变量，不直接命名为守恒误差。

## 原始数据核对与显示重构

4096个VTU按实际20×20×20根拓扑解码，逐轴使用root_axis_coordinates中的根宽，再按Morton路径细分；用hx·hy·hz求积，不能把缓冲叶当成等边立方体。核对owned唯一覆盖、连通性、LGL坐标、22字段、全域和主体体积、状态恒等式、原始六变量积分、径向球壳与中心掩码/供体统计。JSON保留逐帧核对。

三维连续显示仅在主体[0,.157]³重构：粗叶偏密度凸三线性采到主体最细LGL显示格，再做共同节点求积加权平均。重采样可能改变原生DG积分，量差在36图和JSON明示；守恒、能量和壳诊断始终取原场。只平滑光照法向，不移动顶点、不放大扰动，也未重新启用已撤销的高阶等值面细化。原始未平均DG等值面同时保留。

本地DG涡量、密度梯度和baroclinic量未包含BR1和面跳跃贡献，作为约定明确的辅助诊断；纹影不是视线积分。有限壳RMS包含径向壳宽内变化，不能全解释为角向不对称。七方向差异也包含给定初始扰动。closure_relative原输出为pθ/pEOS−1；空间有符号图另算(pEOS−pθ)/pθ，两者不能仅变号互换。

全部图使用绝对时间μs、空间mm；不将八分域积分自动乘8。postprocess_summary.json、verification.json及plot_command.txt分别提供诊断摘要、独立核对和复现命令。
''')
    print('Completed:',out,'PNGs:',len(pngs),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path,default=Path(tempfile.gettempdir())/'wu_geometric_batch001_cache');parser.add_argument('--dpi',type=int,default=180)
    parser.add_argument('--pixels',type=int,default=900);parser.add_argument('--camera',nargs=3,type=float,default=[1.6,2.8,1.8]);parser.add_argument('--roll',type=float,default=-5)
    parser.add_argument('--paper',type=Path,help='Optional reference-paper PDF recorded in the postprocessing metadata')
    parser.add_argument('--skip-3d',action='store_true')
    parser.add_argument('--density-single-until',type=float,help='Export only individual density PNGs through this saved-time t/ts ratio')
    args=parser.parse_args()
    if args.density_single_until is not None and (not np.isfinite(args.density_single_until) or args.density_single_until<0):parser.error('--density-single-until must be finite and nonnegative')
    w.base.configure_plot_style()
    out=args.output_dir or args.run/'plots'/('density_single_frames' if args.density_single_until is not None else '')
    run=w.load_run(args.run,out,args.dpi)
    if not run['m']['stretched'] or run['m']['sponge_enabled'] or len(run['m']['fields'])!=22:raise ValueError('Expected stretched-buffer/centre-mask output with sponge disabled')
    if args.density_single_until is not None:
        rows=[row for row in run['samples'].itertuples(index=False) if row.vtk_written and row.time<=args.density_single_until*w.PAPER_TS+1e-14]
        snapshots=[w.read_density_plane_snapshot(run,row,args.cache_dir) for row in rows]
        w.plot_density_single_frames(run,snapshots)
        command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str(out.resolve()),'--cache-dir',str(args.cache_dir.resolve()),'--dpi',str(args.dpi),'--density-single-until',str(args.density_single_until)]
        (out/'plot_command.txt').write_text(shlex.join(command)+'\n')
        return
    d=read_diagnostics(run);w.plot_histories(run);w.plot_radial(run)
    snapshots=[w.read_snapshot(run,row,args.cache_dir) for row in run['samples'].itertuples(index=False) if row.vtk_written]
    w.plot_spatial(run,snapshots);w.plot_snapshot_diagnostics(run,snapshots);w.plot_rays(run,snapshots)
    plot_waves(run,d);plot_fixed_pressure(run,d);plot_core_audit(run,d);plot_buffer(run,d);plot_probe_profiles(run,d);plot_center_fields(run,snapshots)
    if not args.skip_3d:
        args.surface_radius_mm=run['m']['radius']*1.2e3
        w.plot_setup(run,snapshots[0],args);w.plot_surfaces(run,snapshots,args);w.plot_initial_spheres(run,snapshots[0],args)
    write_report(run,snapshots,d,args)


if __name__=='__main__':main()
