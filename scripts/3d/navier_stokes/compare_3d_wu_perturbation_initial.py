#!/usr/bin/env python3
"""Compare two saved Wu initial-only exports; never execute CFD.

Use the prescribed geometry exported by C++ and separately read the native
partial-density fields. The continuous display surface is explicitly labelled.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator,FixedFormatter,NullFormatter
import plot_3d_wu_air_sf6_implosion_octant_amr_mpi as wu


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('smooth',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path,required=True)
    parser.add_argument('--dpi',type=int,default=160)
    parser.add_argument('--pixels',type=int,default=700)
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    runs=[wu.load_run(path,out,args.dpi,allow_initial_only=True) for path in [args.original,args.smooth]]
    labels=['Original egg-carton','Smooth mirror-compatible']
    for run,form in zip(runs,['original','smooth-mirror']):
        if run['m']['perturbation_form']!=form:raise ValueError('Unexpected perturbation selection')
        if len(run['h'])!=1 or run['h'].iloc[0].time!=0 or run['h'].iloc[0].steps!=0:
            raise ValueError('This comparison accepts initial-only exports (zero steps)')
    for key in ['degree','k','length','radius','width','shock_radius','mach','center_mode','center_radius','buffer_enabled','sponge_enabled','ranks']:
        if runs[0]['m'][key]!=runs[1]['m'][key]:raise ValueError('Initial comparison changes '+key)
    snapshots=[wu.read_snapshot(run,next(run['samples'].itertuples(index=False)),args.cache_dir/form)
               for run,form in zip(runs,['original','smooth-mirror'])]
    audits=[pd.read_csv(run['folder']/'interface_perturbation_audit.csv').iloc[0] for run in runs]
    geometry=[pd.read_csv(run['folder']/'interface_perturbation_geometry.csv') for run in runs]
    compatibility=[pd.read_csv(run['folder']/'interface_mirror_compatibility.csv') for run in runs]

    fig,axes=plt.subplots(2,3,figsize=(14.5,9))
    rendering=SimpleNamespace(pixels=args.pixels,camera=[1.6,2.8,1.8],roll=-5,
                              surface_radius_mm=1.1*runs[0]['m']['radius']*1e3)
    for i,(run,snapshot,label) in enumerate(zip(runs,snapshots,labels)):
        vertices,normals=wu.prescribed_octant(run['m'])
        prescribed=dict(surface=vertices,surface_normals=normals)
        images=[wu.surface_image(prescribed,rendering),wu.surface_image(snapshot,rendering,native=True),wu.surface_image(snapshot,rendering)]
        for ax,image,title in zip(axes[i],images,['Prescribed geometry','Saved independent DG traces','Continuous display reconstruction']):
            ax.imshow(image);ax.axis('off');ax.set_title(label+'\n'+title,fontsize=10)
    fig.suptitle(f'Wu initial interface comparison: t=0, N={runs[0]["m"]["degree"]}, {runs[0]["m"]["k"]}^3 elements',fontsize=15)
    wu.save_figure(fig,runs[0],'00_initial_octant_comparison',
        'Same camera, physical scale and amplitude. Display reconstruction changes neither the prescribed geometry nor the saved DG states.')

    fig,axes=plt.subplots(2,2,figsize=(12,9))
    limit=max(float(abs(g.radius-r['m']['radius']).max()*1e3) for g,r in zip(geometry,runs))
    for ax,g,run,label in zip(axes[0],geometry,runs,labels):
        nt=int(g.theta_index.max())+1;np_=int(g.phi_index.max())+1
        values=(g.radius.to_numpy().reshape(nt,np_)-run['m']['radius'])*1e3
        artist=ax.imshow(values,origin='lower',extent=[0,90,0,90],aspect='equal',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(xlabel='Azimuth phi [degrees]',ylabel='Polar angle theta [degrees]',title=label)
    spectrum=pd.read_csv(runs[1]['folder']/'interface_perturbation_spectrum.csv')
    for field,label in [('reference_fraction_of_total',labels[0]),('selected_fraction_of_total',labels[1])]:
        positive=spectrum[field]>0
        axes[1,0].semilogy(spectrum.ell[positive],spectrum[field][positive],label=label,
            **(dict(marker='o',markersize=3,markerfacecolor='none',markevery=2) if field.startswith('reference') else {}))
    axes[1,0].set(xlabel='Spherical harmonic degree ell',ylabel='Fraction of full centered variance',title='Angular spectrum (reference tail above cutoff omitted)')
    axes[1,0].grid(alpha=.2);axes[1,0].legend(fontsize=8)
    a,b=audits
    lines=[f'Centered RMS: {a.selected_rms_m*1e3:.9f} / {b.selected_rms_m*1e3:.9f} mm',
           f'Sharp enclosed volume ratio: {b.selected_volume_m3/a.selected_volume_m3:.12f}',
           f'Retained reference variance: {100*b.retained_variance_fraction:.6f}%',
           f'Spectral peak: ell={int(b.reference_peak_ell)} / {int(b.selected_peak_ell)}',
           f'Bandlimit: {int(b.bandlimit)}; original k={int(b.wavenumber)}',
           'Analytic sphere averages; separate from the DG projection.',
           'The smooth maximum displacement can differ from A*R0.']
    axes[1,1].axis('off');axes[1,1].text(.02,.9,'\n\n'.join(lines),va='top',fontsize=10)
    fig.suptitle('Initial geometry and amplitude/scale matching',fontsize=15)
    # Shared colorbar needs a fixed layout rather than tight_layout.
    fig.subplots_adjust(left=.08,right=.88,top=.9,bottom=.08,hspace=.4,wspace=.4)
    cax=fig.add_axes([.92,.57,.014,.32]);fig.colorbar(artist,cax=cax,label='Radial displacement from R0 [mm]')
    fig.savefig(out/'01_matching_and_spectrum.png',dpi=args.dpi,facecolor='white');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for d,ax in enumerate(axes):
        for table,label in zip(compatibility,labels):
            t=table.loc[table.plane==d].sort_values('h')
            ax.loglog(t.h*1e3,np.maximum(abs(t.analytic_profile_lgl_dYdn),1e-13),'o-',label=label)
        ax.set(xlabel='Test element width [mm]',ylabel='Absolute one-sided derivative [1/m]',title='xyz'[d]+'=0')
        widths=sorted(compatibility[0].loc[compatibility[0].plane==d,'h'].to_numpy()*1e3)
        ax.xaxis.set_major_locator(FixedLocator(widths));ax.xaxis.set_major_formatter(FixedFormatter([f'{x:.3g}' for x in widths]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=.2,which='both');ax.legend(fontsize=8)
    fig.suptitle('Mirror compatibility: LGL differentiation of the analytic initial profile')
    wu.save_figure(fig,runs[0],'02_mirror_compatibility',
        'These derivatives sample the analytic initial profile; they are neither saved-state BR1 gradients nor time-evolution results.')

    fig,axes=plt.subplots(3,2,figsize=(10.5,13))
    for j,(run,snapshot,g,label) in enumerate(zip(runs,snapshots,geometry,labels)):
        for i,(name,normal,a,b,*_) in enumerate(wu.SLICES):
            ax=axes[i,j];plane=snapshot['planes'][name]
            artist=ax.tripcolor(plane['grid'],plane['values']['Y_SF6'],shading='gouraud',norm=Normalize(0,1),cmap='viridis',rasterized=True)
            ax.tricontour(plane['grid'],plane['values']['Y_SF6'],levels=[.5],colors='white',linewidths=.7)
            edge=g.loc[g.phi_index==g.phi_index.max()] if name=='yz' else g.loc[g.phi_index==0] if name=='xz' else g.loc[g.theta_index==g.theta_index.max()]
            ax.plot(edge['xyz'[a]]*1e3,edge['xyz'[b]]*1e3,color='orangered',ls='--',lw=.8,label='Prescribed interface')
            ax.set(xlim=(0,110),ylim=(0,110),xlabel='xyz'[a]+' [mm]',ylabel='xyz'[b]+' [mm]',aspect='equal',title=f'{label}: {name}, t=0')
            ax.legend(fontsize=7,loc='upper right')
    fig.suptitle('Saved initial SF6 mass fraction: white native DG contour, orange prescribed interface')
    fig.subplots_adjust(left=.08,right=.88,bottom=.05,top=.94,hspace=.28,wspace=.3)
    cax=fig.add_axes([.91,.3,.018,.4]);fig.colorbar(artist,cax=cax,label='SF6 mass fraction')
    fig.savefig(out/'03_saved_initial_sections.png',dpi=args.dpi,facecolor='white');plt.close(fig)
    mass=[float(run['h'].iloc[0].integral_mass_SF6) for run in runs]
    result=dict(time=0,steps=0,degree=runs[0]['m']['degree'],elements_per_axis=runs[0]['m']['k'],
                audits=[a.to_dict() for a in audits],SF6_initial_mass_kg=mass,
                SF6_initial_mass_relative_difference=mass[1]/mass[0]-1,
                validation=[snapshot['report'] for snapshot in snapshots],
                sources=[str(run['folder']) for run in runs])
    (out/'initial_comparison_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (out/'README.md').write_text(
        '# Wu 扰动初场对比\n\n仅 t=0 导出，两组均为零时间步；未运行完整演化。\n\n'
        '- 00：同视角的规定几何、原生 DG 等值面、连续显示重构。\n'
        '- 01：角向位移图、RMS/体积和球谐能谱。\n'
        '- 02：解析初场的单侧 LGL 导数；不是实际 BR1 梯度。\n'
        '- 03：三面对称切面的原生组分场与规定界面。\n\n'
        f'同网格离散 SF6 初始质量相对差：{mass[1]/mass[0]-1:.9e}。几何体积匹配不等于有限厚度界面和有限网格下质量严格相同。\n')
    print(json.dumps({k:result[k] for k in ['time','steps','degree','elements_per_axis','SF6_initial_mass_relative_difference']},indent=2))


if __name__=='__main__':main()
