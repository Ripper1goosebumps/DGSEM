#!/usr/bin/env python3
"""Plot saved Wu air/SF6 octant AMR or fixed-uniform output as PNG figures.

No CFD execution. Independent leaf quadrature and traces supply quantitative
diagnostics. A separate labelled, convex display prolongation supplies a C0
isosurface; its mass discrepancy is measured, not assumed to vanish.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
import tempfile
import xml.etree.ElementTree as ET

import plot_3d_pullin_air_helium_implosion_mpi as base
import plot_3d_pullin_air_helium_implosion_amr_mpi as amr
import render_3d_pullin_air_helium_continuous as continuous
import render_3d_pullin_air_helium_cutaway as render
import render_3d_pullin_initial_sphere as sphere
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, BoundaryNorm, LogNorm, SymLogNorm
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre

FIELDS = ['momentum_x','momentum_y','momentum_z','energy','rho_air','rho_SF6','theta','rho','pressure',
          'temperature','Y_air','Y_SF6','velocity_x','velocity_y','velocity_z','radial_velocity',
          'closure_relative','alpha','sponge_sigma']
PLANE_FIELDS = FIELDS+['pressure_eos','closure_signed','tangential_velocity','omega_normal','vorticity_magnitude',
                      'baroclinic_normal','density_gradient','level']
RAY_FIELDS = ['rho','pressure','temperature','Y_air','Y_SF6','theta','radial_velocity','closure_relative','alpha']
DIRECTIONS = [('+x',(1.,0.,0.)),('+y',(0.,1.,0.)),('+z',(0.,0.,1.)),
              ('xy',(1/np.sqrt(2),1/np.sqrt(2),0.)),('xz',(1/np.sqrt(2),0.,1/np.sqrt(2))),
              ('yz',(0.,1/np.sqrt(2),1/np.sqrt(2))),('xyz',(1/np.sqrt(3),)*3)]
SLICES = [('yz',0,1,2,'omega_x','baro_x',1),('xz',1,0,2,'omega_y','baro_y',-1),('xy',2,0,1,'omega_z','baro_z',1)]
RED = np.array([.93,.18,.12]); PAPER_TS = 370e-6


def load_run(root, output, dpi, *, allow_initial_only=False):
    files = list(root.rglob('wu_air_sf6_implosion_octant_amr_3d_mpi_history.csv'))
    if len(files) != 1: raise ValueError('Pass one batch containing exactly one Wu run')
    folder = files[0].parent; text = (folder/'parameters.txt').read_text()
    h = pd.read_csv(files[0],float_precision='round_trip'); samples = pd.read_csv(folder/'snapshot_manifest.csv',float_precision='round_trip')
    initial_only = len(h)==1 and h.iloc[0]['sample']=='Initial' and h.iloc[0].time==0 and h.iloc[0].steps==0
    if h.iloc[0]['sample'] != 'Initial' or (h.iloc[-1]['sample'] != 'Final' and not (initial_only and allow_initial_only)) or np.any(np.diff(h.time) <= 0): raise ValueError('Expected completed ordered history (or explicitly enabled initial-only export)')
    if np.any(np.diff(samples.time) <= 0) or samples['index'].duplicated().any(): raise ValueError('Invalid snapshot clock')
    def match(pattern):
        found = re.search(pattern,text)
        if found is None: raise ValueError('Missing parameter '+pattern)
        return found
    domain_length = float(match(r'Domain \[m\]\s*:\s*\[0,([\d.eE+-]+)\]')[1])
    stretched='Main box [m]' in text
    length=float(match(r'Main box \[m\]\s*:\s*\[0,([\d.eE+-]+)\]')[1]) if stretched else domain_length
    roots = tuple(map(int,match(r'(?:Root elements|Main roots)\s*:\s*(\d+),(\d+),(\d+)').groups()))
    if len(set(roots)) != 1: raise ValueError('Expected cubic octant roots')
    degree = int(match(r'DG/FV\s*:\s*N=(\d+)')[1]); level = int(match(r'Max level\s*:\s*(\d+)')[1])
    r0 = float(match(r'Interface\s*:\s*R0=([\d.eE+-]+)')[1]); width = float(match(r'Interface.*?width=([\d.eE+-]+)')[1])
    declared_amplitude = float(match(r'a0/R0=([\d.eE+-]+)')[1]); wave = int(match(r'a0/R0=.*?k=(\d+)')[1])
    flag = re.search(r'Interface[^\n]*?perturbation=(\d+)',text)
    perturbation_enabled = bool(int(flag[1])) if flag else True
    amplitude = declared_amplitude if perturbation_enabled else 0.
    form=re.search(r'Perturbation\s*:\s*form=([^,\s]+)',text)
    perturbation_form=form[1] if form else 'original'
    geometry_file=folder/'interface_perturbation_geometry.csv'
    if perturbation_enabled and perturbation_form!='original' and not geometry_file.exists():
        raise ValueError('Smooth prescribed geometry export is missing; cannot substitute the original formula')
    shock_ratio = float(match(r'R_s0/R0=([\d.eE+-]+)')[1]); mach = float(match(r'M_initial=([\d.eE+-]+)')[1])
    molar = tuple(map(float,match(r'Molar \[g/mol\]:\s*air=([\d.eE+-]+), SF6=([\d.eE+-]+)').groups()))
    poly = Legendre.basis(degree); nodes = np.r_[-1.,poly.deriv().roots(),1.]
    if 'subcells=0' not in text: raise ValueError('Native LGL snapshots required')
    m = dict(roots=roots[0],root_shape=roots,origin=np.zeros(3),root_width=length/roots[0],half=0.,
             max_level=level,k=roots[0]*2**level,h=length/(roots[0]*2**level),degree=degree,n=degree+1,nodes=nodes,
             weights=2/(degree*(degree+1)*poly(nodes)**2),length=length,radius=r0,width=width,amplitude=amplitude,wave=wave,
             declared_amplitude=declared_amplitude,perturbation_enabled=perturbation_enabled,
             perturbation_form=perturbation_form,prescribed_geometry_file=str(geometry_file) if geometry_file.exists() else None,
             shock_radius=r0*shock_ratio,mach=mach,gas=np.array([8314.46261815324/q for q in molar]),
             ranks=int(match(r'MPI ranks\s*:\s*(\d+)')[1]),rmax=float(match(r'\br_max=([\d.eE+-]+)')[1]),
             bins=int(match(r'bins=(\d+)')[1]),sponge_start=float(match(r'Sponge.*?start=([\d.eE+-]+)')[1]))
    # `stretched` selects the explicit-axis file format, which can also describe
    # an entirely uniform domain. Do not infer a buffer or a core from it.
    core = re.search(r'Center core\s*:\s*([^,;\n]+)',text)
    center_mode = core[1].strip() if core else 'none'
    core_radius = re.search(r'Center core[^\n]*?radius=([\d.eE+-]+)',text)
    nominal_core_radius = float(core_radius[1]) if core_radius else 0.
    m.update(stretched=stretched,domain_length=domain_length,buffer_enabled=domain_length>length+1e-13,
             center_mode=center_mode,center_enabled=center_mode.lower() not in ['none','off','disabled'],
             nominal_center_radius=nominal_core_radius,
             center_radius=nominal_core_radius if center_mode.lower() not in ['none','off','disabled'] else 0.,
             sponge_enabled=bool(int(match(r'Sponge\s*:\s*enabled=(\d+)')[1])))
    if stretched:
        axes=pd.read_csv(folder/'root_axis_coordinates.csv',float_precision='round_trip');edges=[]
        for axis in range(3):
            table=axes.loc[axes.axis==axis].sort_values('edge');value=table.coordinate.to_numpy()
            if not np.array_equal(table.edge,np.arange(len(table))) or np.any(np.diff(value)<=0) or abs(value[0])>1e-14 or abs(value[-1]-domain_length)>1e-12:raise ValueError('Invalid actual root-axis coordinates')
            if not np.allclose(np.diff(value),table.preceding_width.iloc[1:],rtol=1e-11,atol=1e-14):raise ValueError('Root width table mismatch')
            if abs(value[roots[axis]]-length)>1e-13 or not np.allclose(np.diff(value[:roots[axis]+1]),length/roots[axis],rtol=1e-12,atol=1e-14):raise ValueError('Main root grid mismatch')
            edges.append(value)
        m.update(root_axes=edges,root_shape=tuple(len(x)-1 for x in edges),main_roots=roots)
    m['all_k']=tuple(int(q)*2**level for q in m['root_shape'])
    declared=[x.get('Name') for x in ET.parse(folder/(samples.iloc[0].stem+'.pvtu')).getroot().findall('.//PPointData/PDataArray')]
    if any(q not in declared for q in FIELDS):raise ValueError('Missing required Wu primitive/conservative fields')
    extras=[q for q in ['center_assignment_mask','center_donor_distance','outer_buffer_mask'] if q in declared]
    m.update(fields=FIELDS+extras,plane_fields=PLANE_FIELDS+extras)
    m['mesh_path']=match(r'Mesh path\s*:\s*(\S+)')[1]
    if m['mesh_path'] not in ['dynamic','uniform']:raise ValueError('Unsupported Wu mesh path')
    m['uniform']=m['mesh_path']=='uniform'
    if m['uniform']:
        if not ((h.leaf_elements==m['k']**3).all() and h.revision.nunique()==1 and
                np.allclose(h.h_min,m['h'],rtol=1e-12,atol=0) and np.allclose(h.h_max,m['h'],rtol=1e-12,atol=0) and
                (h[f'leaves_level_{level}']==m['k']**3).all() and
                all((h[f'leaves_level_{i}']==0).all() for i in range(level))):
            raise ValueError('Fixed-uniform parameters disagree with recorded mesh history')
    datasets = ET.parse(folder/'wu_air_sf6_implosion_octant.pvd').getroot().findall('.//DataSet')
    expected = {s.stem+'.pvtu':s.time for s in samples.itertuples(index=False) if s.vtk_written}
    if len(datasets) != len(expected) or {d.get('file') for d in datasets} != set(expected): raise ValueError('PVD and manifest disagree')
    for d in datasets:
        if abs(float(d.get('timestep'))-expected[d.get('file')]) > 1e-15: raise ValueError('PVD time mismatch')
    for s in samples.itertuples(index=False):
        hist = h.loc[abs(h.time-s.time) < 1e-14]
        if len(hist) != 1 or int(hist.iloc[0].revision) != s.revision or int(hist.iloc[0].leaf_elements) != s.leaf_elements: raise ValueError('History/manifest topology mismatch')
    output.mkdir(parents=True,exist_ok=True)
    return dict(folder=folder,output=output,dpi=dpi,h=h,samples=samples,m=m,parameters=text)


def identity(run,row):
    folder = run['folder']; pvtu = folder/(row.stem+'.pvtu')
    digest = hashlib.sha256(pvtu.read_bytes()+(folder/'parameters.txt').read_bytes()+(folder/'wu_air_sf6_implosion_octant_amr_3d_mpi_history.csv').read_bytes())
    for piece in ET.parse(pvtu).getroot().findall('.//Piece'):
        p = folder/piece.get('Source'); stat = p.stat(); digest.update(f'{p.name}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    if run['m'].get('stretched'):
        digest.update((folder/'root_axis_coordinates.csv').read_bytes())
        return digest.hexdigest()+':wu-explicit-axes-v2'
    return digest.hexdigest()+':wu-display-v3'


def stretched_leaf_geometry(coords,ids,m):
    level=ids['level'];root=ids['root_id'];path=ids['morton_path'];shape=np.asarray(m['root_shape'])
    if np.any((level<0)|(level>m['max_level'])) or np.any((root<0)|(root>=np.prod(shape))) or np.any((path<0)|(path>=(1<<(3*level)))):raise ValueError('Invalid stretched octree identity')
    roots=np.column_stack([root%shape[0],root//shape[0]%shape[1],root//(shape[0]*shape[1])]);offset=np.zeros_like(roots)
    for bit in range(m['max_level']):
        for a in range(3):offset[:,a]+=((path>>(3*bit+a))&1)*(1<<bit)
    lower=np.zeros((len(coords),3));width=np.zeros_like(lower)
    for a in range(3):
        edge=m['root_axes'][a];root_width=np.diff(edge)[roots[:,a]];width[:,a]=root_width/2.**level
        lower[:,a]=edge[roots[:,a]]+offset[:,a]*width[:,a]
        expected=lower[:,a,None]+width[:,a,None]*(m['nodes']+1)/2;layout=[len(coords),1,1,1];layout[3-a]=m['n']
        if not np.allclose(coords[...,a],expected.reshape(layout),rtol=0,atol=5e-13):raise ValueError('Stretched root geometry disagrees with saved LGL coordinates')
    fine=roots*2**m['max_level']+offset*2**(m['max_level']-level[:,None])
    main=np.all(roots<np.asarray(m['main_roots']),axis=1)
    return lower,width,fine,main


class DisplayProjection:
    """Convex coarse-leaf sampling and quadrature-weighted common-node average.

    All virtual fine nodes are display samples. Coarse-to-fine interpolation
    changes quadrature; both resampling and averaging budgets are reported.
    """
    def __init__(self,m):
        self.m=m;self.g=m['k']*m['degree']+1
        self.weight=np.zeros((self.g,)*3);self.sums=[np.zeros_like(self.weight),np.zeros_like(self.weight)]
        self.mass=np.zeros(2);self.operators={}
        for level in range(m['max_level']+1):
            size=2**(m['max_level']-level);d=m['degree'];q=np.arange(size*d+1);cell=np.minimum(q//d,size-1);node=q-cell*d
            x=(cell+(m['nodes'][node]+1)/2)/size;basis=base.linear_basis(m['nodes'],2*x-1)
            w=np.zeros(len(x))
            for i in range(size):w[i*d+np.arange(m['n'])]+=m['weights']*m['h']/2
            quad=np.einsum('k,j,i->kji',w,w,w)
            self.operators[level]=(basis,quad,len(x))

    def add(self,fields,levels,fine_lower):
        d=self.m['degree'];g=self.g
        for level in np.unique(levels):
            chosen=np.flatnonzero(levels==level);basis,quad,n=self.operators[int(level)]
            chunk=max(1,300000//n**3)
            for begin in range(0,len(chosen),chunk):
                selected=chosen[begin:begin+chunk];start=fine_lower[selected]*d
                gx=start[:,0,None]+np.arange(n);gy=start[:,1,None]+np.arange(n);gz=start[:,2,None]+np.arange(n)
                ids=((gz[:,:,None,None]*g+gy[:,None,:,None])*g+gx[:,None,None,:]).ravel()
                np.add.at(self.weight.ravel(),ids,np.broadcast_to(quad,(len(selected),n,n,n)).ravel())
                for j,q in enumerate(['rho_air','rho_SF6']):
                    v=fields[q][selected]
                    if int(level)!=self.m['max_level']:v=np.einsum('ak,bj,ci,ekji->eabc',basis,basis,basis,v,optimize=True)
                    weighted=v*quad;self.mass[j]+=float(weighted.sum());np.add.at(self.sums[j].ravel(),ids,weighted.ravel())

    def finish(self,source_mass):
        if np.any(self.weight<=0):raise ValueError('Display lattice has uncovered nodes')
        for v in self.sums:v/=self.weight
        m=self.m;w=np.zeros(self.g)
        for e in range(m['k']):w[e*m['degree']+np.arange(m['n'])]+=m['weights']*m['h']/2
        final=np.array([np.einsum('kji,k,j,i->',v,w,w,w,optimize=True) for v in self.sums])
        if max(abs(final/self.mass-1))>1e-10:raise ValueError('Shared-node averaging changed resampled LGL masses')
        report=dict(original_species_mass_kg=np.asarray(source_mass).tolist(),display_resampled_species_mass_kg=self.mass.tolist(),
                    continuous_display_species_mass_kg=final.tolist(),resampling_relative_mass_change=(final/np.asarray(source_mass)-1).tolist(),
                    averaging_relative_mass_change=(final/self.mass-1).tolist(),shared_display_nodes=self.g**3,
                    method='Convex trilinear coarse-leaf prolongation to finest LGL lattice, then quadrature-weighted coincident-node averaging; not a new CFD grid')
        return self.sums,report


def local_derivatives(fields,width,m,coords):
    derivative=base.differentiation(m['nodes'])
    scales=[2/(width[:,a,None,None,None] if width.ndim==2 else width[:,None,None,None]) for a in range(3)]
    def grad(q):
        return [np.einsum('ij,eklj->ekli',derivative,q)*scales[0],
                np.einsum('ij,ekjl->ekil',derivative,q)*scales[1],
                np.einsum('ij,ejkl->eikl',derivative,q)*scales[2]]
    u,v,w=[fields['velocity_'+q] for q in 'xyz'];gu,gv,gw=grad(u),grad(v),grad(w)
    ox,oy,oz=gw[1]-gv[2],gu[2]-gw[0],gv[0]-gu[1]
    gr,gp=grad(fields['rho']),grad(fields['pressure']);rho2=fields['rho']**2
    bx,by,bz=(gr[1]*gp[2]-gr[2]*gp[1])/rho2,(gr[2]*gp[0]-gr[0]*gp[2])/rho2,(gr[0]*gp[1]-gr[1]*gp[0])/rho2
    tangent=np.sqrt(np.maximum(u*u+v*v+w*w-fields['radial_velocity']**2,0))
    return dict(omega_x=ox,omega_y=oy,omega_z=oz,baro_x=bx,baro_y=by,baro_z=bz,
                vorticity_magnitude=np.sqrt(ox*ox+oy*oy+oz*oz),density_gradient=np.sqrt(sum(q*q for q in gr)),tangential_velocity=tangent)


def collect_rays(fields,lower,width,m,rays):
    for index,(_,direction) in enumerate(DIRECTIONS):
        d=np.asarray(direction);lo=np.zeros(len(lower));hi=np.full(len(lower),m['rmax']);valid=np.ones(len(lower),bool)
        for axis in range(3):
            if d[axis]==0:valid&=(lower[:,axis]<=1e-13)&(lower[:,axis]+width>1e-13)
            else:lo=np.maximum(lo,lower[:,axis]/d[axis]);hi=np.minimum(hi,(lower[:,axis]+width)/d[axis])
        valid&=hi>lo+1e-12
        for e in np.flatnonzero(valid):
            r=list(np.linspace(lo[e],hi[e],9))
            for axis in range(3):
                if d[axis]>0:
                    nodes=(lower[e,axis]+width[e]*(m['nodes']+1)/2)/d[axis];r.extend(nodes[(nodes>lo[e]+1e-13)&(nodes<hi[e]-1e-13)])
            r=np.unique(r);xi=2*(r[:,None]*d-lower[e])/width[e]-1
            bx,by,bz=[base.linear_basis(m['nodes'],np.clip(xi[:,a],-1,1)) for a in range(3)]
            basis=np.einsum('ri,rj,rk->rkji',bx,by,bz)
            values={q:np.einsum('rkji,kji->r',basis,fields[q][e]) for q in RAY_FIELDS}
            # Radial direction is constant along a ray; project interpolated velocities.
            values['radial_velocity']=sum(d[a]*np.einsum('rkji,kji->r',basis,fields['velocity_'+q][e]) for a,q in enumerate('xyz'))
            rays[index].append((r,values))


def triangle_indices(n,count):
    local=[]
    for y in range(n-1):
        for x in range(n-1):
            i=y*n+x;local.extend([[i,i+1,i+n+1],[i,i+n+1,i+n]])
    return (np.asarray(local)[None]+np.arange(count)[:,None,None]*n*n).reshape(-1,3)


def make_plane(coords,values,width,levels,m,labels):
    xyz=coords.reshape(-1,2)*1e3;grid=mtri.Triangulation(xyz[:,0],xyz[:,1],triangles=triangle_indices(m['n'],len(coords)))
    edges=coords[:,[0,m['n']-1,m['n']**2-1,m['n']*(m['n']-1),0]]*1e3
    return dict(coords=coords,grid=grid,values=values,width=width,levels=levels,edges=edges,labels=labels)


def sample_display(values,points,m):
    axis=continuous.shared_axis(m)*1e3
    low=np.clip(np.searchsorted(axis,points,side='right')-1,0,len(axis)-2);f=np.clip((points-axis[low])/(axis[low+1]-axis[low]),0,1)
    result=np.zeros(len(points))
    for dx,dy,dz in render.CORNERS:
        bits=np.array([dx,dy,dz]);w=np.prod(np.where(bits,f,1-f),axis=1)
        result+=w*values[low[:,2]+dz,low[:,1]+dy,low[:,0]+dx]
    return result


def save_figure(fig,run,name,note=''):
    if note:fig.text(.5,.015,note,ha='center',fontsize=8,color='.3')
    fig.tight_layout(rect=(0,.055 if note else .01,1,.94),h_pad=2.8,w_pad=1.8)
    path=run['output']/(name+'.png');path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=run['dpi'],facecolor='white');plt.close(fig);print('Saved',name+'.png',flush=True)


def time_axes(axes,run):
    for ax in np.asarray(axes).flat:
        ax.set(xlabel='Absolute time [μs]',xlim=(0,run['h'].time.iloc[-1]*1e6));ax.axvline(PAPER_TS*1e6,color='.5',ls=':',lw=.8);ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False)


def draw_plane(ax,run,plane,field,norm,cmap='jet',scale=1.,contour=False,limit=None):
    artist=ax.tripcolor(plane['grid'],plane['values'][field]*scale,shading='gouraud',norm=norm,cmap=cmap,rasterized=True)
    if contour:
        phi=plane['values']['rho_SF6']-plane['values']['rho_air']
        if phi.min()<0<phi.max():ax.tricontour(plane['grid'],phi,levels=[0],colors='#f8f8f8',linewidths=.6)
    a,b=plane['labels'];limit=run['m']['rmax']*1e3 if limit is None else limit
    ax.set(aspect='equal',xlim=(0,limit),ylim=(0,limit),xlabel=a+' [mm]',ylabel=b+' [mm]');ax.grid(False)
    return artist


def title_time(s):return f"t={s['time']*1e6:g} μs  ·  t/$t_s$={s['time']/PAPER_TS:.3g}"


def plot_histories(run):
    h=run['h'];t=h.time*1e6;m=run['m'];r0=m['radius']
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for q,label in [('r_Yair_001','<Yair>=.01'),('r_Yair_050','<Yair>=.50'),('r_Yair_099','<Yair>=.99')]:
        axes[0].plot(t,h[q].where(h[q]>0)*1e3,label=label)
    axes[0].plot(t,h.equivalent_volume_radius*1e3,'k--',label='Mole-volume-equivalent radius');axes[0].set_ylabel('Interface proxies [mm]')
    axes[1].plot(t,h.pressure_gradient_radius_proxy.where(h.pressure_gradient_radius_proxy>0)*1e3,label='Maximum radial pressure-gradient proxy')
    axes[1].plot(t,h.r_Yair_050.where(h.r_Yair_050>0)*1e3,label='Shell-mean Yair=.5')
    axes[1].axhspan(0,m['h']*1e3,color='.7',alpha=.2,label='One finest leaf width');axes[1].set_ylabel('Radius [mm]')
    time_axes(axes,run);fig.suptitle('Interface motion and pressure-gradient candidate')
    save_figure(fig,run,'10_radius_wave_proxies','Paper reference ts=370 μs. Gradient maxima may switch wave branches; a near-centre bin is not an exact arrival time.')
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    w0=float(h.mixing_width.iloc[0]);axes[0].plot(t,h.mixing_width*1e3);axes[0].set_ylabel('Mixing width W [mm]')
    axes[1].plot(t,h.mixing_width/w0);axes[1].set_ylabel('W / this-run W(0)')
    axes[2].plot(t,np.gradient(h.mixing_width.to_numpy(),h.time.to_numpy()));axes[2].axhline(0,color='.5',lw=.6);axes[2].set_ylabel('Numerical dW/dt [m/s]')
    time_axes(axes,run);fig.suptitle(f'Mixing-layer integral width · initial W={w0*1e3:.4f} mm')
    save_figure(fig,run,'11_mixing_width_growth','W=∫<Yair>(1−<Yair>)dr from finite shells. Growth uses unsmoothed finite differences; paper W0=1.53 mm is not imposed.')
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True)
    for q,ax,scale,label in [('pressure',axes[0,0],1e-5,'Nodal pressure [bar]'),('temperature',axes[0,1],1,'Nodal temperature [K]'),('rho',axes[1,0],1,'Nodal density [kg/m³]'),('Y_SF6',axes[1,1],1,'SF6 mass fraction')]:
        for bound in ['min','max']:ax.plot(t,h[q+'_'+bound]*scale,label=bound)
        ax.set_ylabel(label)
    time_axes(axes,run);fig.suptitle('Nodal extrema and positivity monitoring')
    save_figure(fig,run,'12_state_extrema','History includes diagnostics between saved 3D fields. No missing peak-time volume is manufactured.')
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    axes[0].plot(t,h.closure_linf*100,label='L∞');axes[0].plot(t,h.closure_rms*100,label='Volume RMS');axes[0].set_ylabel('Pressure closure [%]')
    axes[1].plot(t,h.symmetry_normal_velocity_max);axes[1].set_ylabel('Maximum mirror-normal velocity [m/s]')
    time_axes(axes,run);fig.suptitle('Independent-theta closure and symmetry boundaries')
    save_figure(fig,run,'13_closure_symmetry_history','History uses |pθ/pEOS−1|. Spatial signed closure uses (pEOS−pθ)/pθ and is labelled separately.')
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True)
    for q in ['mass_air','mass_SF6']:
        initial=h['integral_'+q].iloc[0];axes[0,0].plot(t,h['change_'+q]/initial,label=q);axes[0,1].plot(t,h['balance_'+q]/initial,label=q)
        if 'raw_balance_'+q in h:axes[0,1].plot(t,h['raw_balance_'+q]/initial,'--',label=q+' raw')
    axes[0,0].set_ylabel('Raw mass change / initial mass');axes[0,1].set_ylabel('Cumulative mass balance / initial mass')
    energy0=h.integral_energy.iloc[0]
    axes[1,0].plot(t,h.change_energy/energy0,label='ΔE');axes[1,0].plot(t,h.boundary_integral_energy/energy0,label='∫ boundary outflux');axes[1,0].plot(t,-h.sponge_integral_energy/energy0,label='−∫ sponge source')
    if 'core_integral_energy' in h:
        axes[1,0].plot(t,-h.core_integral_energy/energy0,label='− centre correction');axes[1,0].plot(t,-h.positivity_integral_energy/energy0,label='− positivity correction')
    axes[1,0].set_ylabel('Energy budget terms / initial E');axes[1,1].plot(t,h.balance_energy/energy0);axes[1,1].set_ylabel('Cumulative energy balance / initial E')
    if 'raw_balance_energy' in h:axes[1,1].plot(t,h.raw_balance_energy/energy0,'--',label='Before core/positivity correction')
    time_axes(axes,run);fig.suptitle('Octant integrals, boundary fluxes and sponge sources')
    save_figure(fig,run,'14_mass_energy_budgets',
        'Corrected balance=ΔI+boundary−sponge−centre−positivity. All terms are cumulative; normalisation here uses the full octant initial integral.' if 'core_integral_energy' in h else
        'Balance=ΔI+accepted-stage boundary integral−sponge integral for this dataset. These are cumulative budgets, not instantaneous rates.')
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for q in 'xyz':
        axes[0].plot(t,h['integral_momentum_'+q],label=q);axes[1].plot(t,h['balance_momentum_'+q],label=q)
    axes[0].set_ylabel('Octant momentum [kg m/s]');axes[1].set_ylabel('Cumulative momentum balance [kg m/s]')
    time_axes(axes,run);fig.suptitle('Momentum and mirror-face pressure forces')
    save_figure(fig,run,'15_momentum_budgets','Pressure and normal stress on symmetry faces enter the octant momentum boundary budget.')
    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    for q in ['limited_elements','repaired_means','hllc_fallbacks']:axes[0].plot(t,h[q],label=q)
    axes[0].set(ylabel='Reported processing counts',yscale='symlog')
    axes[1].plot(t,h.redistributed_species_mass/h.integral_mass_SF6.iloc[0],label='Redistributed mass / initial SF6 mass');axes[1].set_ylabel('Relative redistributed mass')
    if not m.get('sponge_enabled',True):
        values=h.buffer_Y_SF6_max if 'buffer_Y_SF6_max' in h else h.sponge_Y_SF6_max
        axes[2].plot(t,values);axes[2].set_ylabel('Maximum YSF6 in stretched buffer')
        if (values>0).any():axes[2].set_yscale('log')
    else:axes[2].plot(t,h.sponge_Y_SF6_max.where(h.sponge_Y_SF6_max>0));axes[2].set(ylabel='Maximum YSF6 where σ>0',yscale='log')
    time_axes(axes,run);fig.suptitle('Numerical repairs and sponge-material monitoring')
    save_figure(fig,run,'16_repairs_sponge','Counts include repeated processing. Last panel monitors buffer material; sponge is disabled.' if not m.get('sponge_enabled',True) else 'Counts can include repeated processing. Sponge material is monitored separately from global conservation.')
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True)
    axes[0,0].plot(t,h.leaf_elements,label='Actual total leaves');axes[0,0].axhline(m['k']**3,color='.5',ls='--',label='Uniform main-box finest count' if m.get('stretched') else 'Uniform finest equivalent');axes[0,0].set_ylabel('Leaf elements')
    for level in range(m['max_level']+1):axes[0,1].step(t,h[f'leaves_level_{level}'],where='post',label=f'Level {level}')
    axes[0,1].set_ylabel('Leaves per level')
    for q in ['h_min','h_max']:axes[1,0].plot(t,h[q]*1e3,label=q)
    if m.get('stretched'):axes[1,0].set_yscale('log')
    axes[1,0].set_ylabel('Leaf width [mm]');axes[1,1].plot(t,h.local_leaves_max/np.maximum(h.local_leaves_min,1));axes[1,1].set_ylabel('Max/min owned leaves per rank')
    time_axes(axes,run);fig.suptitle(('Fixed uniform' if m['uniform'] else 'Actual AMR')+' mesh resolution and MPI load')
    save_figure(fig,run,'17_uniform_mesh_history' if m['uniform'] else '17_amr_mesh_history',
        'Solid curves include the stretched buffer. The dashed count is only the uniform finest MAIN cube, not the full-domain uniform equivalent.' if m.get('buffer_enabled') else f'The octant {m["k"]}³ mesh is distinct from a full mirrored {2*m["k"]}³ box. Curves show actual mesh records.')
    events=pd.read_csv(run['folder']/'amr_history.csv');te=events.time*1e6
    if m['uniform']:
        if len(events):raise ValueError('Fixed uniform data unexpectedly contain AMR events')
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        axes[0,0].step(t,h.revision,where='post');axes[0,0].set_ylabel('Mesh revision')
        axes[0,1].plot(t,h.dofs);axes[0,1].set_ylabel('Recorded total DOFs (seven variables)')
        for q in ['local_leaves_min','local_leaves_max']:axes[1,0].plot(t,h[q],label=q)
        axes[1,0].set_ylabel('Owned elements per rank')
        axes[1,1].axis('off');axes[1,1].text(.05,.75,f'Fixed octant: {m["k"]}³ elements\nN={m["degree"]}, h={m["h"]*1e3:g} mm\n{m["ranks"]} ranks; {len(events)} AMR events\nConstant topology checked against every snapshot',transform=axes[1,1].transAxes,fontsize=12,va='top',linespacing=1.8)
        time_axes(axes.flat[:3],run);fig.suptitle('Fixed uniform mesh and partition audit')
        save_figure(fig,run,'18_fixed_topology_audit','Uniform mesh uses the octree output format, but no refinement, coarsening or repartition events are present.')
    else:
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for q in ['refined','coarsened','balance_refined']:axes[0,0].plot(te,events[q],label=q)
        axes[0,0].set_ylabel('Parents per event');axes[0,1].plot(te,events.migrated);axes[0,1].set_ylabel('Migrated leaves per event')
        axes[1,0].plot(te,events.transfer_change_max);axes[1,0].set_ylabel('Maximum absolute transfer integral change')
        axes[1,1].plot(te,events.seconds);axes[1,1].set_ylabel('AMR wall time per event [s]')
        time_axes(axes,run);fig.suptitle('AMR changes and conservative transfer diagnostics')
        save_figure(fig,run,'18_amr_events','transfer_change_max combines dimensional quantities and serves as an implementation diagnostic.')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for q in ['dt_h','dt_v','dt_sponge','dt']:axes[0,0].plot(t,h[q]*1e9,label=q)
    axes[0,0].set(ylabel='Time step [ns]',yscale='log');axes[0,1].plot(t,h.rejected_attempts);axes[0,1].set_ylabel('Rejected attempts (cumulative)')
    for q in ['advance_wall_time','amr_wall_time','output_wall_time']:axes[1,0].plot(t,h[q],label=q)
    axes[1,0].set_ylabel('Reported wall time [s]')
    timing=pd.read_csv(run['folder']/'timing_summary.csv').iloc[0];names=[q for q in timing.index if q.endswith('_seconds')]
    axes[1,1].bar(range(len(names)),timing[names].to_numpy(float));axes[1,1].set_xticks(range(len(names)),[s.replace('_seconds','').replace('_','\n') for s in names],fontsize=7);axes[1,1].set_ylabel('Final timing [s]')
    time_axes(axes.flat[:3],run);fig.suptitle('Time-step restrictions and recorded cost')
    save_figure(fig,run,'19_timestep_cost','Rank-max timing columns need not add exactly. No performance comparison is inferred.')


def plot_radial(run):
    rows=list(run['samples'].itertuples(index=False));tables=[pd.read_csv(run['folder']/(s.stem+'_radial.csv')) for s in rows]
    variables=[('rho','Density [kg/m³]',1),('radial_velocity','Radial velocity [m/s]',1),('pressure','Pressure [bar]',1e-5),('temperature','Temperature [K]',1),('Y_air','Air mass fraction',1),('Y_SF6','SF6 mass fraction',1)]
    for group,label in [(list(range(4)),'early'),(list(range(4,len(rows))),'late')]:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for i in group:
            table=tables[i]
            for ax,(q,title,scale) in zip(axes.flat,variables):
                ax.plot(table.radius*1e3,table[q]*scale,label=f'{rows[i].time*1e6:g} μs');ax.set(xlabel='Radius [mm]',ylabel=title,xlim=(0,run['m']['rmax']*1e3));ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);fig.suptitle('Native LGL-volume-weighted finite-shell profiles · '+label)
        save_figure(fig,run,'20_radial_'+label,'Shell averaging contains radial and angular variation. Missing shells remain gaps; no spline is used.')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for i in [0,2,3,4,5,6,7]:
        table=tables[i];colour=plt.get_cmap('turbo')(i/7);x=table.radius/run['m']['radius']
        axes[0,0].plot(x,table.rho/1.3558,color=colour,label=f'{rows[i].time*1e6:g} μs');axes[0,1].plot(x,table.pressure/23000,color=colour)
        axes[1,0].plot(x,table.rho_angular_rms/np.maximum(table.rho,1e-30),color=colour);axes[1,1].plot(x,table.pressure_angular_rms/np.maximum(table.pressure,1e-30),color=colour)
    for ax,label in zip(axes.flat,['<ρ>/ρ0','<p>/p0','Shell std(ρ)/mean(ρ)','Shell std(p)/mean(p)']):ax.set(xlabel='r/R0',ylabel=label);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,ncol=2);fig.suptitle('Paper-style normalised radial states and finite-shell scatter')
    save_figure(fig,run,'21_radial_normalised_scatter','ρ0=1.3558 kg/m³; p0=23000 Pa. Finite-shell standard deviations are not pure fixed-radius angular errors.')
    core_bins=8;core_r=core_bins*run['m']['rmax']/run['m']['bins']
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True);t=np.array([s.time for s in rows])*1e6
    for q,ax,scale,title in [('pressure',axes[0],1e-5,'Core mean pressure [bar]'),('temperature',axes[1],1,'Core mean temperature [K]')]:
        values=[np.average(table[q].iloc[:core_bins],weights=table.quadrature_volume.iloc[:core_bins]) for table in tables]
        ax.plot(t,np.asarray(values)*scale,'o-');ax.set_ylabel(title)
    time_axes(axes,run);fig.suptitle(f'Fixed analysis core · r<{core_r*1e3:g} mm · saved snapshots only')
    save_figure(fig,run,'22_fixed_core_pressure_temperature','Volume-weighted union of the innermost eight diagnostic shells; this is an analysis region, not a central wall or assignment.')


def field_series(run,snapshots,field,title,cmap='viridis',scale=1.,signed=False,local=False,name=None):
    fig,axes=plt.subplots(2,4,figsize=(17,8.7))
    vals=[s['planes']['xz']['values'][field]*scale for s in snapshots];lo=min(float(v.min()) for v in vals);hi=max(float(v.max()) for v in vals)
    if signed:lo,hi=-max(abs(lo),abs(hi)),max(abs(lo),abs(hi))
    if hi<=lo:hi=lo+1e-12
    for ax,s,v in zip(axes.flat,snapshots,vals):
        low,high=(float(v.min()),float(v.max())) if local else (lo,hi)
        if high<=low:high=low+1e-12
        im=draw_plane(ax,run,s['planes']['xz'],field,Normalize(low,high),cmap,scale)
        ax.set_title(title_time(s),fontsize=9)
        if local:fig.colorbar(im,ax=ax,shrink=.75,pad=.02).ax.tick_params(labelsize=7)
    if not local:
        fig.colorbar(im,cax=fig.add_axes([.925,.20,.012,.60]),label=title)
    fig.suptitle(title+' · y=0 mirror-plane trace · '+('individual saved-frame colour scales' if local else 'shared saved-time colour scale'),fontsize=14)
    if local:save_figure(fig,run,name or 'field_'+field,'Titles are actual saved times; ts=370 μs is the paper reference. Local colours require each panel’s colour bar.')
    else:
        fig.subplots_adjust(left=.05,right=.875,top=.89,bottom=.10,wspace=.35,hspace=.38)
        path=run['output']/((name or 'field_'+field)+'.png');fig.savefig(path,dpi=run['dpi'],facecolor='white');plt.close(fig);print('Saved',path.name,flush=True)


def read_density_plane_snapshot(run,row,cache_dir):
    """Reuse only saved native rho/coordinates, independent of display versions."""
    path=cache_dir/(row.stem+'.npz');expected=identity(run,row)
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            stored=str(data['fingerprint']);digest,_,version=stored.partition(':')
            # These versions share the same native plane layout. A change in
            # C0 surface/display metadata does not alter independent DG traces.
            # Never reuse derived surfaces/gradients through this path.
            if digest==expected.partition(':')[0] and version in {'wu-display-v3','wu-stretched-v1','wu-explicit-axes-v2'}:
                report=json.loads(str(data['report']))
                if (report['stem']!=row.stem or abs(report['time_us']-row.time*1e6)>1e-8 or
                    report['revision']!=row.revision or report['leaf_elements']!=row.leaf_elements or not report['full_leaf_cover']):
                    raise ValueError('Native plane cache metadata mismatch')
                coords=data['xz_coords'];rho=data['xz_field_rho'];width=data['xz_width'];levels=data['xz_levels'];m=run['m']
                if (coords.shape!=(len(width),m['n']**2,2) or rho.shape!=(len(width)*m['n']**2,) or
                    levels.shape!=width.shape or not np.isfinite(coords).all() or not np.isfinite(rho).all() or
                    np.any(rho<=0) or np.any(width<=0) or np.any(coords < -1e-12) or np.any(coords>m['length']+1e-12)):
                    raise ValueError('Invalid native density plane cache')
                plane=make_plane(coords,{'rho':rho},width,levels,m,('x','z'))
                print('Using source-verified native density plane:',row.stem,flush=True)
                return dict(index=int(row.index),time=float(row.time),stem=row.stem,planes={'xz':plane},
                            density_source_check=dict(source_digest=digest,cache_layout=version,native_traces_only=True))
    return read_snapshot(run,row,cache_dir)


def plot_density_single_frames(run,snapshots):
    """Export each native y=0 density panel, with the original local jet scale."""
    records=[]
    for s in snapshots:
        plane=s['planes']['xz'];values=plane['values']['rho']
        low,high=float(values.min()),float(values.max())
        if high<=low:high=low+1e-12
        ratio=s['time']/PAPER_TS
        token=f'{s["time"]*1e6:g}'.replace('.','p')
        filename=f'density_{s["index"]:02d}_t{token}us.png'
        fig,ax=plt.subplots(figsize=(7.6,6.5))
        im=draw_plane(ax,run,plane,'rho',Normalize(low,high),'jet')
        ax.set_title(rf'$t/t_s={ratio:.3g}$'+f'  ·  t={s["time"]*1e6:g} μs',fontsize=14,pad=12)
        fig.suptitle('Air–SF₆ spherical implosion · density',fontsize=15,y=.975)
        colourbar=fig.colorbar(im,ax=ax,pad=.035,shrink=.92)
        colourbar.set_label('Density [kg/m³]')
        fig.text(.5,.018,'y=0 · native DG traces · individual colour scale · reference ts=370 μs',ha='center',fontsize=9,color='.3')
        fig.tight_layout(rect=(0,.045,1,.935))
        # Fixed canvas dimensions keep separate panels directly comparable;
        # tight bounding boxes otherwise change with each colour-bar label.
        with plt.rc_context({'savefig.bbox':None}):
            fig.savefig(run['output']/filename,dpi=run['dpi'],facecolor='white')
        plt.close(fig)
        records.append(dict(file=filename,stem=s['stem'],time_us=s['time']*1e6,time_over_ts=ratio,
                            density_min_kg_m3=low,density_max_kg_m3=high,colour_scale='jet / linear / local'))
        print('Saved single density frame:',filename,flush=True)
    pd.DataFrame(records).to_csv(run['output']/'density_single_frames.csv',index=False)
    (run['output']/'density_single_summary.json').write_text(json.dumps(dict(source=str(run['folder'].resolve()),
        reference_ts_us=PAPER_TS*1e6,frames=records,source_checks=[s.get('density_source_check') for s in snapshots],temporal_interpolation=False,geometric_smoothing=False,
        native_independent_traces_retained=True,original_data_modified=False),indent=2)+'\n')


def plot_signed_gradient_states(run,snapshots):
    for field,title in [('omega_normal','Local-DG signed normal vorticity [s⁻¹]'),('baroclinic_normal','Local-DG baroclinic normal source [s⁻²]')]:
        maximum=max(float(abs(s['planes']['xz']['values'][field]).max()) for s in snapshots)
        if maximum<=0:continue
        threshold=maximum/1e4;norm=SymLogNorm(threshold,linscale=1,vmin=-maximum,vmax=maximum,base=10)
        fig,axes=plt.subplots(2,4,figsize=(17,8.7))
        for ax,s in zip(axes.flat,snapshots):
            im=draw_plane(ax,run,s['planes']['xz'],field,norm,'RdBu_r',contour=True);ax.set_title(title_time(s),fontsize=9)
        fig.subplots_adjust(left=.05,right=.87,top=.87,bottom=.11,wspace=.35,hspace=.45)
        fig.colorbar(im,cax=fig.add_axes([.91,.20,.012,.60]),label=title)
        fig.suptitle(title+' · shared symmetric-log colours',fontsize=15)
        fig.text(.5,.025,f'Linear core |value|<{threshold:.4g}; logarithmic outside; no value clipping. White: native YSF6=.5. Leaf-local derivatives omit face jumps/BR1.',ha='center',fontsize=9)
        fig.savefig(run['output']/('30c_symlog_'+field+'.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)


def plot_log_states(run,snapshots):
    for field,title,scale,cmap in [('rho','Density [kg/m³]',1,'viridis'),('pressure','Pressure pθ [bar]',1e-5,'magma')]:
        all_values=[s['planes']['xz']['values'][field]*scale for s in snapshots]
        low=min(float(v.min()) for v in all_values);high=max(float(v.max()) for v in all_values)
        if low<=0:raise ValueError('Cannot use a log colour scale with nonpositive '+field)
        fig,axes=plt.subplots(2,4,figsize=(17,8.7))
        for ax,s in zip(axes.flat,snapshots):
            im=draw_plane(ax,run,s['planes']['xz'],field,LogNorm(low,high),cmap,scale,True)
            ax.set_title(title_time(s),fontsize=9)
        fig.subplots_adjust(left=.05,right=.875,top=.87,bottom=.11,wspace=.35,hspace=.45)
        fig.colorbar(im,cax=fig.add_axes([.925,.20,.012,.60]),label=title+' · logarithmic colours')
        fig.suptitle(title+' · shared logarithmic scale · no clipping of the central peak',fontsize=15)
        fig.text(.5,.025,'Supplement to the linear maps: white is YSF6=.5; native DG traces and all actual extrema are retained.',ha='center',fontsize=9)
        fig.savefig(run['output']/('30b_log_evolution_'+field+'.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)
    hottest=min(snapshots,key=lambda s:abs(s['time']-run['h'].loc[run['h'].temperature_max.idxmax(),'time']))
    p=hottest['planes']['xz'];limit=40.
    fig,axes=plt.subplots(2,3,figsize=(14,10))
    for ax,(q,title,cmap,scale) in zip(axes.flat,[('rho','ρ [kg/m³]','viridis',1),('temperature','T [K]','inferno',1),('pressure','pθ [bar]','magma',1e-5),
            ('radial_velocity','u_r [m/s]','RdBu_r',1),('Y_air','Yair','jet',1),('closure_signed','100(pEOS−pθ)/pθ [%]','RdBu_r',100)]):
        values=p['values'][q]*scale;selected=(p['grid'].x<=limit)&(p['grid'].y<=limit);lo=float(values[selected].min());hi=float(values[selected].max())
        if q in ['closure_signed','radial_velocity']:lo,hi=-max(abs(lo),abs(hi)),max(abs(lo),abs(hi))
        if hi<=lo:hi=lo+1e-12
        im=draw_plane(ax,run,p,q,Normalize(lo,hi),cmap,scale,True,limit);ax.set_title(title,fontsize=11);fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Central-region zoom · '+title_time(hottest))
    save_figure(fig,run,'32b_central_compression_zoom','Native y=0 trace, r coordinate planes shown to 40 mm. Colour limits cover the displayed nodes; this is the saved frame nearest the recorded temperature peak.')


def plot_spatial(run,snapshots):
    field_series(run,snapshots,'rho','Density [kg/m³]','jet',local=True,name='03_fig5_density_y0_actual_times_local')
    for q,title,cmap,scale,signed in [('rho','Density [kg/m³]','viridis',1,False),('pressure','Pressure pθ [bar]','magma',1e-5,False),
        ('temperature','Temperature [K]','inferno',1,False),('Y_air','Air mass fraction','jet',1,False),('closure_signed','Signed closure 100(pEOS−pθ)/pθ [%]','RdBu_r',100,True),
        ('alpha','HG blending α','cividis',1,False),('omega_normal','Local-DG signed normal vorticity [s⁻¹]','RdBu_r',1,True),
        ('baroclinic_normal','Local-DG baroclinic normal source [s⁻²]','RdBu_r',1,True)]:
        field_series(run,snapshots,q,title,cmap,scale,signed,name='30_evolution_'+q)
    gradients=np.concatenate([s['planes']['xz']['values']['density_gradient'] for s in snapshots]);ref=max(float(np.quantile(gradients,.995)),1e-12)
    for s in snapshots:s['planes']['xz']['values']['mock_schlieren']=np.exp(-8*s['planes']['xz']['values']['density_gradient']/ref)
    field_series(run,snapshots,'mock_schlieren','Numerical schlieren S=exp(−8 |∇ρ|/G99.5)','gray',name='31_mock_schlieren')
    last=snapshots[-1];fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,name in zip(axes,['xz','xy','yz']):
        im=draw_plane(ax,run,last['planes'][name],'Y_air',Normalize(0,1),'jet');ax.set_title(name+' · '+title_time(last),fontsize=10);fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Figure 10-style air mass-fraction contours · available Ma=1.5 case')
    save_figure(fig,run,'05_fig10_style_Yair_final_three_planes','Final t/ts=1.92; the paper compares three Mach numbers at t/ts=3. Those cases/times are unavailable here.')
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,s in zip(axes,snapshots[-3:]):
        im=draw_plane(ax,run,s['planes']['xz'],'Y_air',Normalize(0,1),'jet');ax.set_title(title_time(s),fontsize=10);fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Air mass-fraction evolution · same Ma=1.5 · y=0')
    save_figure(fig,run,'05b_Yair_last_three_saved_times','Shared composition scale; actual saved times, not a multi-Mach comparison.')
    hottest=min(snapshots,key=lambda s:abs(s['time']-run['h'].loc[run['h'].temperature_max.idxmax(),'time']))
    for s,label in [(hottest,'near_recorded_T_peak'),(last,'final')]:
        fig,axes=plt.subplots(2,3,figsize=(14,9))
        for ax,(q,title,cmap,scale) in zip(axes.flat,[('rho','ρ [kg/m³]','viridis',1),('temperature','T [K]','inferno',1),('pressure','pθ [bar]','magma',1e-5),
                ('closure_signed','100(pEOS−pθ)/pθ [%]','RdBu_r',100),('alpha','HG α','cividis',1),('tangential_velocity','Tangential speed [m/s]','magma',1)]):
            values=s['planes']['xz']['values'][q]*scale;lo=float(values.min());hi=float(values.max())
            if q=='closure_signed':lo,hi=-max(abs(lo),abs(hi)),max(abs(lo),abs(hi))
            if hi<=lo:hi=lo+1e-12
            im=draw_plane(ax,run,s['planes']['xz'],q,Normalize(lo,hi),cmap,scale,True);ax.set_title(title);fig.colorbar(im,ax=ax,shrink=.75)
        fig.suptitle('Interface/thermal diagnostics · '+title_time(s))
        save_figure(fig,run,'32_diagnostics_'+label,'White: native leaf-local YSF6=.5 contour. The nearest saved field need not coincide with the history peak time.')
    for q,title,cmap in [('rho','Density [kg/m³]','viridis'),('pressure','Pressure [Pa]','magma'),('temperature','Temperature [K]','inferno')]:
        fig,axes=plt.subplots(1,3,figsize=(14,5));lo=min(p['values'][q].min() for p in last['planes'].values());hi=max(p['values'][q].max() for p in last['planes'].values())
        for ax,name in zip(axes,['xz','xy','yz']):
            im=draw_plane(ax,run,last['planes'][name],q,Normalize(lo,hi),cmap,contour=True);ax.set_title(name);fig.colorbar(im,ax=ax,shrink=.75)
        fig.suptitle(title+' · final orthogonal mirror planes · same scale')
        save_figure(fig,run,'33_final_three_planes_'+q,'Plane values retain independent DG traces. '+('The imposed perturbation is not rotationally invariant.' if run['m']['perturbation_enabled'] else 'No initial interface perturbation; directional differences diagnose symmetry/resolution.'))
    plot_log_states(run,snapshots)
    plot_signed_gradient_states(run,snapshots)


def surface_image(snapshot,args,native=False):
    vertices=snapshot['native_surface'] if native else snapshot['surface']
    frame=dict(vertices=vertices,pressure=np.zeros((len(vertices),3)),plane_count=0,surface_count=len(vertices),
               surface_colours=np.tile(RED,(len(vertices),1)),octant_signs=[1,1,1])
    if not native:frame['surface_normals']=snapshot['surface_normals']
    buffers=render.rasterize(frame,args.surface_radius_mm,args.pixels,args.camera,args.roll)
    return render.colour_image(buffers,[0.,1.])


def mirror_mesh(vertices,normals):
    vv=[];nn=[]
    for x in [-1.,1.]:
        for y in [-1.,1.]:
            for z in [-1.,1.]:
                sign=np.array([x,y,z]);v=vertices*sign;n=normals*sign
                if x*y*z<0:v=v[:,[0,2,1]];n=n[:,[0,2,1]]
                vv.append(v);nn.append(n)
    return np.concatenate(vv),np.concatenate(nn)


def prescribed_octant(m):
    if m.get('prescribed_geometry_file'):
        table=pd.read_csv(m['prescribed_geometry_file'],float_precision='round_trip')
        nt=int(table.theta_index.max())+1;np_=int(table.phi_index.max())+1
        if len(table)!=nt*np_ or not np.array_equal(table.theta_index,np.repeat(np.arange(nt),np_)) or not np.array_equal(table.phi_index,np.tile(np.arange(np_),nt)):
            raise ValueError('Invalid prescribed perturbation geometry grid')
        xyz=table[['x','y','z']].to_numpy().reshape(nt,np_,3)*1e3
        if not np.isfinite(xyz).all():raise ValueError('Nonfinite prescribed geometry')
    else:
        theta,phi=np.meshgrid(np.linspace(0,np.pi/2,129),np.linspace(0,np.pi/2,129),indexing='ij')
        radius=m['radius']*(1+m['amplitude']*np.cos(m['wave']*theta)*np.cos(m['wave']*np.sin(theta)*phi))
        xyz=np.stack([radius*np.sin(theta)*np.cos(phi),radius*np.sin(theta)*np.sin(phi),radius*np.cos(theta)],axis=-1)*1e3
    a,b,c,d=xyz[:-1,:-1],xyz[:-1,1:],xyz[1:,1:],xyz[1:,:-1]
    vertices=np.concatenate([np.stack([a,b,c],axis=-2).reshape(-1,3,3),np.stack([a,c,d],axis=-2).reshape(-1,3,3)])
    normal=np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0]);good=np.linalg.norm(normal,axis=1)>1e-12
    vertices=vertices[good];normal=normal[good]
    reverse=np.einsum('ij,ij->i',normal,vertices.mean(axis=1))<0;vertices[reverse]=vertices[reverse][:,[0,2,1]]
    _,normals=continuous.topology_and_normals(vertices)
    return vertices,normals


def plot_initial_spheres(run,first,args):
    meshes=[prescribed_octant(run['m']),(first['surface'],first['surface_normals'])]
    images=[]
    for (vertices,light_normals),tag in zip(meshes,['prescribed','saved_field_mirror']):
        full,normal=mirror_mesh(vertices,light_normals)
        print('Rendering complete mirrored initial sphere:',tag,len(full),'triangles',flush=True)
        image=sphere.rasterize(full,normal,args.pixels,1,args.camera,args.roll,run['m']['radius']*1.10e3,material_colour=RED)
        images.append(image)
        sphere.save_clean(image,run['output']/f'01_fig1_initial_{tag}.png',
            f'Positive-octant scalar geometry mirrored to a full sphere; {tag}; red Yair=YSF6=.5; geometry amplitude x1; no geometric smoothing',run['dpi'])
        del full,normal
    fig,axes=plt.subplots(1,2,figsize=(13,7.1))
    fig.subplots_adjust(left=.015,right=.985,top=.83,bottom=.13,wspace=.025)
    geometry=('Prescribed smooth mirror-compatible geometry' if run['m'].get('perturbation_form')=='smooth-mirror' else 'Prescribed egg-carton geometry') if run['m']['perturbation_enabled'] else 'Prescribed unperturbed sphere'
    for ax,image,title in zip(axes,images,[geometry+'\npositive octant, then mirrored','Saved initial field\ncontinuous display reconstruction, then mirrored']):
        ax.imshow(image);ax.axis('off');ax.set_title(title,fontsize=11)
    m=run['m']
    if m['perturbation_enabled']:
        amplitude_label = 'reference' if m['perturbation_form'] == 'smooth-mirror' else 'effective'
        geometry_label = f'{amplitude_label} a0/R0={m["amplitude"]:g}, k={m["wave"]}'
    else:
        geometry_label = 'perturbation disabled'
    fig.suptitle(f'Figure 1-style initial geometry · R0={m["radius"]*1e3:g} mm · {geometry_label}',fontsize=14,y=.97)
    fig.text(.5,.89,'Same camera, lighting, physical scale and amplitude · red: equal species mass fractions',ha='center',fontsize=10)
    fig.text(.5,.055,'The right surface comes from saved partial densities. Continuous reconstruction is a display operator; native DG contours are retained separately.',ha='center',fontsize=9)
    path=run['output']/'01_fig1_prescribed_vs_saved.png';fig.savefig(path,dpi=run['dpi'],facecolor='white');plt.close(fig)


def plot_initial_perturbation(run):
    """Plot the selected geometry and its exported analytic diagnostics."""
    m = run['m']
    if not m['perturbation_enabled'] or m['perturbation_form'] != 'smooth-mirror':
        return
    folder = run['folder']
    names = ['interface_perturbation_audit', 'interface_perturbation_geometry',
             'interface_perturbation_spectrum', 'interface_mirror_compatibility']
    if not all((folder/(name+'.csv')).is_file() for name in names):
        return
    audit_table, geometry, spectrum, compatibility = [
        pd.read_csv(folder/(name+'.csv'), float_precision='round_trip') for name in names]
    audit = audit_table.iloc[0]
    if audit.form != m['perturbation_form'] or audit.enabled != 1 or audit.wavenumber != m['wave']:
        raise ValueError('Initial perturbation audit disagrees with run parameters')
    radii = geometry.pivot(index='theta', columns='phi', values='radius')
    displacement = (radii.to_numpy()-m['radius'])*1e3
    if not np.isfinite(displacement).all():
        raise ValueError('Incomplete initial perturbation geometry')
    limit = max(float(np.abs(displacement).max()), 1e-12)
    fig, axes = plt.subplots(2,2,figsize=(12,9))
    image = axes[0,0].pcolormesh(np.rad2deg(radii.columns),np.rad2deg(radii.index),displacement,
                                shading='nearest',cmap='RdBu_r',norm=Normalize(-limit,limit))
    axes[0,0].set(xlabel='Azimuth [°]', ylabel='Polar angle [°]', title='Prescribed radial displacement',
                  xlim=(0,90), ylim=(0,90), aspect='equal')
    fig.colorbar(image, ax=axes[0,0], label='R − R₀ [mm]')
    for field,label,style in [('selected_fraction_of_total','Smooth mirror prescription',dict(lw=1.5)),
                              ('reference_fraction_of_total','Original prescription',
                               dict(linestyle='none',marker='o',markerfacecolor='none',markersize=4))]:
        present = spectrum[field]>0
        axes[0,1].semilogy(spectrum.ell[present],spectrum[field][present],label=label,**style)
    axes[0,1].set(xlabel='Spherical harmonic degree ℓ', ylabel='Fraction of total variance',
                  title='Exported angular spectrum')
    for plane, rows in compatibility.groupby('plane'):
        rows = rows.sort_values('h')
        error = abs(rows.analytic_profile_lgl_dYdn-rows.analytic_dYdn)
        positive = error>0
        axes[1,0].loglog(rows.h[positive]*1e3, error[positive], 'o-', label='xyz'[int(plane)]+'=0')
    axes[1,0].set(xlabel='Test element width [mm]', ylabel='Absolute derivative error [1/m]',
                  title='Analytic profile sampled with one-sided LGL nodes')
    for ax in (axes[0,1], axes[1,0]):
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    volume_ratio = float(audit.selected_volume_m3/audit.reference_volume_m3)
    axes[1,1].axis('off')
    axes[1,1].text(.02,.91,
        f'Centered RMS displacement   {audit.selected_rms_m*1e3:.6f} mm\n'
        f'Selected / original enclosed volume   {volume_ratio:.9f}\n'
        f'Selected spectral peak   ℓ={int(audit.selected_peak_ell)}\n'
        f'Bandlimit   ℓ={int(audit.bandlimit)}\n'
        f'Retained original variance   {100*audit.retained_variance_fraction:.4f}%',
        transform=axes[1,1].transAxes, fontsize=11, va='top', linespacing=1.8)
    fig.suptitle('Smooth mirror initial interface · geometry, spectrum and compatibility')
    save_figure(fig,run,'06_initial_perturbation_diagnostics',
                'Prescribed geometry and analytic-profile sampling at t=0. Test widths are not separate CFD runs.')
    run['initial_perturbation_audit'] = dict(
        form=str(audit.form), centered_rms_mm=float(audit.selected_rms_m*1e3),
        selected_to_reference_volume_ratio=volume_ratio, spectral_peak_ell=int(audit.selected_peak_ell),
        bandlimit=int(audit.bandlimit), retained_variance_fraction=float(audit.retained_variance_fraction))


def density_setup_image(run,first,args):
    vertices=[];values=[]
    for name,a,b in [('xz',0,2),('xy',0,1)]:
        p=first['planes'][name];coords=np.zeros((*p['coords'].shape[:2],3));coords[...,a]=p['coords'][...,0];coords[...,b]=p['coords'][...,1]
        tri=triangle_indices(run['m']['n'],len(coords));vertices.append(coords.reshape(-1,3)[tri]*1e3);values.append(p['values']['rho'][tri])
    plane_count=sum(map(len,vertices));surface=first['surface']
    low=first['report']['global_extrema']['rho'][0];high=first['report']['global_extrema']['rho'][1]
    colour=plt.get_cmap('jet')(Normalize(low,high)(first['surface_density']))[:,:3]
    frame=dict(vertices=np.concatenate([*vertices,surface]),pressure=np.concatenate([*values,np.zeros((len(surface),3))]),
               plane_count=plane_count,surface_count=len(surface),surface_normals=first['surface_normals'],surface_colours=colour,
               view_bounds=[[0,0,0],[run['m']['length']*1e3]*3],octant_signs=[1,1,1])
    buffers=render.rasterize(frame,run['m']['length']*1e3,args.pixels,args.camera,args.roll)
    return render.colour_image(buffers,[low,high]),Normalize(low,high)


def plot_setup(run,first,args):
    image,norm=density_setup_image(run,first,args)
    fig,axes=plt.subplots(1,2,figsize=(13,6.8))
    axes[0].imshow(image);axes[0].axis('off');axes[0].set_title('(a) Native density sections + composition surface',fontsize=11)
    im=draw_plane(axes[1],run,first['planes']['xz'],'rho',norm,'jet',limit=run['m']['length']*1e3)
    axes[1].set_title('(b) y=0 density and initial setup',fontsize=11)
    angle=np.linspace(0,np.pi/2,400)
    for radius,label,style in [(run['m']['radius'],'Nominal R0',':'),(run['m']['shock_radius'],'Initial driver transition Rs','--')]:
        axes[1].plot(radius*np.cos(angle)*1e3,radius*np.sin(angle)*1e3,color='white',ls=style,lw=.8,label=label)
    start=run['m']['sponge_start']*1e3;length=run['m']['length']*1e3
    if run['m'].get('sponge_enabled',True):
        axes[1].axvspan(start,length,color='.6',alpha=.2,hatch='//',lw=0);axes[1].axhspan(start,length,color='.6',alpha=.2,hatch='//',lw=0)
    if run['m'].get('center_enabled'):
        axes[1].plot(run['m']['center_radius']*np.cos(angle)*1e3,run['m']['center_radius']*np.sin(angle)*1e3,'w--',lw=.9)
        axes[1].text(4,12,f'r={run["m"]["center_radius"]*1e3:g} mm assignment\nfluid core',color='white',fontsize=7)
    axes[1].text(18,20,'SF6',color='white',fontsize=11);axes[1].text(95,72,'ambient air',color='white',fontsize=9)
    axes[1].text(length-5 if run['m'].get('stretched') else 140,130,'static high-p\nair driver',color='white',fontsize=9,ha='right' if run['m'].get('stretched') else 'left')
    axes[1].legend(loc='upper right',fontsize=7,facecolor='.2',labelcolor='white',framealpha=.65)
    fig.colorbar(im,ax=axes[1],shrink=.75,label='Density [kg/m³]')
    fig.suptitle(f'Figure 2-style initial density · {"MAIN" if run["m"].get("stretched") else "computational"} octant [0,{length:g} mm]³',fontsize=15)
    save_figure(fig,run,'02_fig2_initial_density_setup',
        f'Native main-box sections; reconstructed YSF6=.5 surface. Outer geometric buffer extends to {run["m"]["domain_length"]*1e3:g} mm; core is fluid.' if run['m'].get('buffer_enabled') else
        'Surface: reconstructed YSF6=.5, density-coloured with lighting. Sections retain native DG traces. Origin is fluid; hatching marks sponge strips.')


def plot_surfaces(run,snapshots,args):
    folder=run['output']/'surface_comparisons';folder.mkdir(exist_ok=True)
    images=[]
    for s in snapshots:
        print('Rendering actual interface at',s['time']*1e6,'μs',flush=True)
        image=surface_image(s,args);raw=surface_image(s,args,True);images.append(image)
        fig,axes=plt.subplots(1,2,figsize=(12,6.4))
        for ax,pic,title in zip(axes,[raw,image],['Native independent DG traces','Continuous display · smooth lighting normals']):
            ax.imshow(pic);ax.axis('off');ax.set_title(title,fontsize=11)
        fig.suptitle('YSF6=.5 interface · '+title_time(s),fontsize=15)
        fig.text(.5,.045,'Same camera, physical scale and amplitude. Display prolongation/averaging is separate from geometric smoothing; native data remain unchanged.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.08,1,.92));fig.savefig(folder/(s['stem']+'_native_vs_display.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)
    chosen=[]
    for time in [0.,.7*PAPER_TS,1.7*PAPER_TS]:
        valid=[i for i,s in enumerate(snapshots) if abs(s['time']-time)<1e-12]
        if valid:chosen.append(valid[0])
    fig,axes=plt.subplots(1,len(chosen),figsize=(4.6*len(chosen),5.9),squeeze=False)
    for ax,i in zip(axes.flat,chosen):ax.imshow(images[i]);ax.axis('off');ax.set_title(title_time(snapshots[i]),fontsize=11)
    fig.suptitle('Figure 6-style interface evolution · matching available paper times',fontsize=15)
    save_figure(fig,run,'04_fig6_available_matching_times','Continuous display, fixed camera/scale; vertices are not geometrically smoothed. Paper late time t/ts=8.1 lies beyond this run.')
    fig,axes=plt.subplots(2,4,figsize=(16,8.4))
    for ax,image,s in zip(axes.flat,images,snapshots):ax.imshow(image);ax.axis('off');ax.set_title(title_time(s),fontsize=10)
    fig.suptitle('Saved interface evolution · positive computational octant · YSF6=.5',fontsize=16)
    save_figure(fig,run,'04b_interface_all_saved_times','Fixed camera, geometry scale and amplitude. Continuous reconstruction is labelled; unaveraged counterparts are in surface_comparisons.')
    return images


def plot_snapshot_diagnostics(run,snapshots):
    t=np.array([s['time']*1e6 for s in snapshots]);reports=[s['report'] for s in snapshots]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    axes[0,0].plot(run['h'].time*1e6,run['h'].temperature_max,label='All history records')
    axes[0,0].plot(t,[s['peaks']['temperature']['value'] for s in reports],'o',label='Saved 3D nodes');axes[0,0].set_ylabel('Maximum temperature [K]')
    for key,label in [('temperature','Hottest node'),('closure','Maximum closure node')]:
        axes[0,1].plot(t,[s['peaks'][key]['radius_m']*1e3 for s in reports],'o-',label=label)
    axes[0,1].fill_between(run['h'].time*1e6,run['h'].r_Yair_001*1e3,run['h'].r_Yair_099*1e3,alpha=.15,label='Shell-mean interface band');axes[0,1].set_ylabel('Peak radius [mm]')
    axes[1,0].plot(t,[s['peaks']['temperature']['Y_air'] for s in reports],'o-',label='Yair at hottest node');axes[1,0].plot(t,[s['peaks']['temperature']['alpha'] for s in reports],'o-',label='α at hottest node');axes[1,0].set_ylabel('Fraction / HG blending')
    axes[1,1].plot(t,[s['alpha_volume_mean'] for s in reports],'o-',label='Volume mean α');axes[1,1].plot(t,[s['active_leaf_fraction'] for s in reports],'o-',label='Fraction of leaves with α>0');axes[1,1].set_ylabel('HG activation')
    time_axes(axes,run);fig.suptitle('Temperature/closure locations and shock-capture activation')
    save_figure(fig,run,'34_peak_location_hg','Actual saved-node locations, including the driver; between-frame history peaks have no saved location. HG means/fractions use the MAIN cube.' if run['m'].get('stretched') else 'Locations are actual saved nodes, including the driver region; between-snapshot history peaks have no corresponding saved location.')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    prefix='main' if run['m'].get('stretched') else 'octant'
    axes[0,0].plot(t,[s[prefix+'_kinetic_energy_J'] for s in reports],'o-');axes[0,0].set_ylabel(prefix.title()+' kinetic energy [J]')
    axes[0,1].plot(t,[s[prefix+'_internal_energy_J'] for s in reports],'o-');axes[0,1].set_ylabel(prefix.title()+' internal energy [J]')
    axes[1,0].plot(t,[s[prefix+'_local_DG_enstrophy_m3_s2'] for s in reports],'o-');axes[1,0].set_ylabel('∫½|ωlocal-DG|² dV [m³/s²]')
    overlap='buffer' if run['m'].get('buffer_enabled') else 'sponge'
    axes[1,1].semilogy(t,np.maximum([s['SF6_mass_fraction_at_'+overlap+'_nodes'] for s in reports],1e-30),'o-');axes[1,1].set_ylabel('SF6 mass fraction in '+overlap)
    time_axes(axes,run);fig.suptitle('Energy partition, local velocity-gradient diagnostic and '+overlap+' overlap')
    save_figure(fig,run,'35_energy_enstrophy_sponge',f'Local DG differentiation omits BR1 and interleaf jump terms. {overlap.title()} overlap is weighted nodal quadrature, not an exact geometric subvolume.')
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for i,label in enumerate(['air','SF6']):axes[0].plot(t,[100*s['display_projection']['resampling_relative_mass_change'][i] for s in reports],'o-',label=label)
    axes[0].set_ylabel('Display resampling mass change [%]')
    axes[1].plot(t,[s['native_surface']['internal_open_edges'] for s in reports],'o-',label='Native DG contour');axes[1].plot(t,[s['continuous_surface']['internal_open_edges'] for s in reports],'o-',label='Continuous display contour');axes[1].set_ylabel('Internal open mesh edges')
    time_axes(axes,run);fig.suptitle('Display reconstruction audit · distinct from solver conservation')
    save_figure(fig,run,'36_display_reconstruction_audit',
        'Uniform mesh: no coarse-leaf prolongation. Coincident-node averaging preserves native LGL quadrature; measured differences are reported.' if run['m']['uniform'] else
        'Coincident-node averaging conserves resampled quadrature. Coarse-leaf display prolongation may change original DG integrals; no correction is hidden.')
    fig,axes=plt.subplots(2,3,figsize=(14,9))
    cmap=plt.get_cmap('viridis',run['m']['max_level']+1);norm=BoundaryNorm(np.arange(-.5,run['m']['max_level']+1.5),cmap.N)
    selected=[snapshots[i] for i in [0,2,3,4,6,7]]
    for ax,s in zip(axes.flat,selected):
        p=s['planes']['xz'];im=draw_plane(ax,run,p,'level',norm,cmap,contour=True,limit=run['m']['length']*1e3)
        ax.add_collection(LineCollection(p['edges'],colors='.15',linewidths=.2,alpha=.65));ax.set_title(title_time(s),fontsize=9)
        if run['m'].get('sponge_enabled',True):ax.axvline(run['m']['sponge_start']*1e3,color='red',ls='--',lw=.65);ax.axhline(run['m']['sponge_start']*1e3,color='red',ls='--',lw=.65)
    fig.suptitle('Actual y=0 '+('fixed uniform mesh' if run['m']['uniform'] else 'AMR main leaves' if run['m'].get('stretched') else 'AMR leaves')+' · white interface')
    fig.subplots_adjust(left=.06,right=.88,bottom=.08,top=.90,wspace=.35,hspace=.35)
    fig.colorbar(im,cax=fig.add_axes([.92,.2,.015,.6]),label='Octree level',ticks=range(run['m']['max_level']+1))
    fig.savefig(run['output']/('37_uniform_mesh_snapshots.png' if run['m']['uniform'] else '37_amr_mesh_snapshots.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)


def plot_rays(run,snapshots):
    variables=[('rho','ρ [kg/m³]',1),('radial_velocity','u_r [m/s]',1),('pressure','pθ [bar]',1e-5),('temperature','T [K]',1),('Y_air','Yair',1),('theta','Independent θ',1)]
    folder=run['output']/'directional_profiles';folder.mkdir(exist_ok=True)
    roots=[]
    for s in snapshots:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for j,(label,_) in enumerate(DIRECTIONS):
            crossings=[]
            for k,(radius,values) in enumerate(s['rays'][j]):
                for ax,(q,title,scale) in zip(axes.flat,variables):
                    ax.plot(radius*1e3,values[q]*scale,color=f'C{j}',lw=1,label=label if k==0 else None)
                    ax.set(xlabel='r [mm]',ylabel=title,xlim=(0,run['m']['rmax']*1e3));ax.grid(alpha=.2)
                f=values['Y_air']-.5
                for i in np.flatnonzero(f[:-1]*f[1:]<0):crossings.append(radius[i]-f[i]*(radius[i+1]-radius[i])/(f[i+1]-f[i]))
            roots.append(dict(time_us=s['time']*1e6,direction=label,outermost_convex_trace_root_mm=max(crossings)*1e3 if crossings else np.nan,crossing_count=len(crossings)))
        axes[0,0].legend(fontsize=8,ncol=2);fig.suptitle('Independent-leaf directional traces · '+title_time(s))
        fig.text(.5,.015,'Convex interpolation of saved primitive nodes inside each leaf; separate DG endpoint traces; no cross-leaf spline or join.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.06,1,.94));fig.savefig(folder/(s['stem']+'_rays.png'),dpi=run['dpi'],facecolor='white');plt.close(fig)
    table=pd.DataFrame(roots);table.to_csv(run['output']/'directional_interface_roots.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,6))
    for label,_ in DIRECTIONS:
        d=table[table.direction==label];ax.plot(d.time_us,d.outermost_convex_trace_root_mm,'o-',label=label)
    ax.set_ylabel('Outermost within-leaf Yair=.5 crossing [mm]');time_axes([ax],run);fig.suptitle('Seven representative directional interface crossings')
    save_figure(fig,run,'38_directional_interface_crossings','A DG face jump need not yield a within-leaf root. '+('Direction differences include the imposed perturbation and sampling; they are not pure numerical error.' if run['m']['perturbation_enabled'] else 'No initial perturbation. Axis/diagonal differences include spatial and trace sampling errors.'))


def compare_runs(run,other):
    """Compare saved diagnostics only; do not assume either run is a reference."""
    for q in ['degree','k','h','length','radius','width','amplitude','wave','shock_radius','mach','bins','rmax']:
        if not np.allclose(run['m'][q],other['m'][q],rtol=1e-12,atol=0):raise ValueError('Incompatible comparison parameter: '+q)
    for name in ['Model','Transport','Gas gamma','Molar [g/mol]','LJ [K,A], Pr','Boundary','Initial fit','Shock','Unshocked','Driver','Integrator','DG/FV']:
        def line(r):
            found=[x.split(':',1)[1].strip() for x in r['parameters'].splitlines() if x.split(':',1)[0].strip()==name]
            if len(found)!=1:raise ValueError('Missing comparison metadata: '+name)
            return found[0]
        if line(run)!=line(other):raise ValueError('Comparison model differs: '+name)
    labels=[('Uniform fixed' if r['m']['uniform'] else 'AMR')+f' · {r["m"]["ranks"]} ranks' for r in [run,other]]
    fig,axes=plt.subplots(3,2,figsize=(13,11))
    variables=[('mixing_width','Mixing width W [mm]',1e3),('r_Yair_050','Shell-mean Yair=.5 radius [mm]',1e3),
               ('temperature_max','Nodal maximum T [K]',1),('closure_linf','Exported closure L∞ [%]',100),
               ('pressure_max','Nodal maximum pθ [bar]',1e-5),('leaf_elements','Owned octant elements',1)]
    for r,label,style in zip([run,other],labels,['-','--']):
        for ax,(q,title,scale) in zip(axes.flat,variables):
            values=r['h'][q].where(r['h'][q]>0) if q=='r_Yair_050' else r['h'][q]
            ax.plot(r['h'].time*1e6,values*scale,style,label=label);ax.set_ylabel(title)
    time_axes(axes,run);fig.suptitle('Fixed uniform / AMR · identical physical clocks and finest element width')
    save_figure(fig,run,'40_uniform_AMR_history','Each history uses its own actual accepted times; no field is time-interpolated. MPI counts differ; this is a flow/mesh comparison.')
    paired=[]
    for s in run['samples'].itertuples(index=False):
        matches=other['samples'].loc[abs(other['samples'].time-s.time)<1e-14]
        if len(matches)!=1:continue
        t=matches.iloc[0];a=pd.read_csv(run['folder']/(s.stem+'_radial.csv'));b=pd.read_csv(other['folder']/(t.stem+'_radial.csv'))
        if not np.allclose(a.radius,b.radius,rtol=0,atol=1e-13):raise ValueError('Comparison shell radii differ')
        paired.append((s,a,b))
    core_bins=8;rc=core_bins*run['m']['rmax']/run['m']['bins'];times=np.array([s.time*1e6 for s,_,_ in paired])
    fig,axes=plt.subplots(2,2,figsize=(12,9));core={}
    for q,ax,err,title,scale in [('pressure',axes[0,0],axes[1,0],'Core mean pressure [bar]',1e-5),('temperature',axes[0,1],axes[1,1],'Core mean T [K]',1)]:
        values=[np.array([np.average(pair[i][q].iloc[:core_bins],weights=pair[i].quadrature_volume.iloc[:core_bins]) for pair in paired]) for i in [1,2]]
        for value,label,style in zip(values,labels,['o-','s--']):ax.plot(times,value*scale,style,label=label)
        ax.set_ylabel(title);diff=100*(values[0]-values[1])/values[1];err.plot(times,diff,'o-');err.set_ylabel('(Uniform−AMR)/AMR [%]');core[q]=diff.tolist()
    time_axes(axes,run);fig.suptitle(f'Fixed analysis core r<{rc*1e3:g} mm · exact saved-time pairs')
    save_figure(fig,run,'41_uniform_AMR_core','Each core mean uses the original LGL shell volumes of its run. The denominator is the AMR value, not an exact solution.')
    variables=[('rho','ρ [kg/m³]',1),('radial_velocity','u_r [m/s]',1),('pressure','pθ [bar]',1e-5),('temperature','T [K]',1),('Y_air','Yair',1),('Y_SF6','YSF6',1)]
    for s,a,b in paired:
        if int(s.index) not in [2,3,4,7]:continue
        fig,axes=plt.subplots(2,3,figsize=(14,9))
        for table,label,style in zip([a,b],labels,['-','--']):
            for ax,(q,title,scale) in zip(axes.flat,variables):
                ax.plot(table.radius*1e3,table[q]*scale,style,label=label);ax.set(xlabel='r [mm]',ylabel=title,xlim=(0,run['m']['rmax']*1e3));ax.grid(alpha=.2)
                if q in ['rho','pressure']:ax.set_yscale('log')
        axes[0,0].legend(fontsize=8);fig.suptitle(f'Original finite-shell profiles · t={s.time*1e6:g} μs · uniform / AMR')
        save_figure(fig,run,'42_uniform_AMR_radial_'+s.stem,'Exact saved-time pair; density and pressure use log axes to retain the full centre/outer dynamic range. Shell scatter is not pure angular error.')
    run['comparison']=dict(source=str(other['folder'].resolve()),paired_times_us=times.tolist(),core_radius_m=rc,
                           core_uniform_minus_AMR_percent=core,labels=labels,reference_is_exact=False,performance_comparison=False)


def plot_source_audit(run):
    """Validate cumulative recorded corrections, without executing a solver hook."""
    path=run['folder']/'center_assignment_audit.csv';h=run['h']
    if not path.exists() or 'core_integral_energy' not in h:return
    a=pd.read_csv(path,float_precision='round_trip')
    if np.any(np.diff(a.time)<0):raise ValueError('Unordered assignment audit')
    indices=np.searchsorted(a.time.to_numpy(),h.time.to_numpy()+1e-15,side='right')-1
    if np.any(indices<0):raise ValueError('Audit misses initial state')
    errors={}
    for q in ['momentum_x','momentum_y','momentum_z','energy','mass_air','mass_SF6']:
        scale=max(abs(float(h['integral_'+q].iloc[0])),1.)
        raw=h['change_'+q]+h['boundary_integral_'+q]-h['sponge_integral_'+q]
        for label,computed,recorded in [('raw',raw,h['raw_balance_'+q]),
                ('corrected',raw-h['core_integral_'+q]-h['positivity_integral_'+q],h['balance_'+q])]:
            error=float(abs(computed-recorded).max());errors[label+'_'+q]=error
            if error>1e-10*scale:raise ValueError('Budget formula mismatch: '+q)
        for source,target in [('change_','core_integral_'),('absolute_change_','core_absolute_integral_'),
                              ('raw_absolute_change_','core_raw_absolute_integral_'),('positivity_change_','positivity_integral_')]:
            error=float(abs(a[source+q].cumsum().to_numpy()[indices]-h[target+q]).max());errors[target+q]=error
            if error>1e-10*scale:raise ValueError('Audit accumulation mismatch: '+target+q)
    if not run['m']['center_enabled']:
        columns=[q for q in h if q.startswith(('core_integral_','core_absolute_integral_','core_raw_absolute_integral_'))]+['core_nodes','core_elements','core_quadrature_volume','core_donor_distance_max']
        if np.any(h[columns].to_numpy()!=0) or np.any(a[['target_nodes','target_elements','quadrature_volume','radius']].to_numpy()!=0):
            raise ValueError('Disabled centre mode has nonzero target/correction')
    run['source_audit']=dict(rows=len(a),maximum_absolute_errors=errors,center_mode=run['m']['center_mode'],
                             final_hook_calls=int(h.core_calls.iloc[-1]),hook_calls_are_corrections=False)
    t=h.time*1e6;fig,axes=plt.subplots(2,2,figsize=(13,8.5))
    for q in ['core_nodes','core_elements']:axes[0,0].step(t,h[q],where='post',label=q)
    axes[0,0].set_ylabel('Assignment targets');axes[0,1].plot(t,h.core_calls,label='Recorded hook calls');axes[0,1].set_ylabel('Cumulative calls')
    for ax,variables in [(axes[1,0],['mass_air','mass_SF6']),(axes[1,1],['energy'])]:
        for q in variables:
            scale=abs(float(h['integral_'+q].iloc[0]))
            for prefix,style in [('core_integral_','--'),('positivity_integral_','-')]:ax.plot(t,h[prefix+q]/scale,style,label=prefix.replace('_integral_','')+' '+q)
        ax.set_ylabel('Signed cumulative change / initial integral')
    time_axes(axes,run);fig.suptitle('Recorded assignment and positivity audit · centre mode: '+run['m']['center_mode'])
    save_figure(fig,run,'45_assignment_positivity_audit','Hook calls do not imply a state correction. Accepted-step audit sums and both cumulative budget formulae are checked.')
    (run['output']/'source_audit_validation.json').write_text(json.dumps(run['source_audit'],indent=2)+'\n')


def plot_permutation_symmetry(run,snapshots):
    """Compare matched independent face traces on three coordinate planes."""
    if not run['m']['uniform']:return
    n=run['m']['n'];rows=[];paired=[]
    fields=['rho','pressure','temperature','Y_air'];weight=np.outer(run['m']['weights'],run['m']['weights']).ravel()/4
    for s in snapshots:
        planes={}
        for name,p in s['planes'].items():
            cell=np.rint(p['coords'].min(axis=1)/run['m']['h']).astype(int)
            if len(np.unique(cell,axis=0))!=len(cell):raise ValueError('Duplicate plane cell')
            order=np.lexsort((cell[:,0],cell[:,1]));planes[name]=(p,order)
        reference,order0=planes['xy'];values={q:reference['values'][q].reshape(-1,n*n)[order0] for q in fields}
        diffs={}
        for name in ['xz','yz']:
            p,order=planes[name]
            if not np.allclose(p['coords'][order],reference['coords'][order0],rtol=0,atol=1e-12):raise ValueError('Unpaired native plane coordinates')
            area=p['width'][order]**2;w=area[:,None]*weight[None]
            for q in fields:
                v=p['values'][q].reshape(-1,n*n)[order];delta=v-values[q]
                scale=max(float(abs(values[q]).max()),float(abs(v).max()),1e-30)
                rows.append(dict(time_us=s['time']*1e6,comparison=name+'-xy',field=q,normalisation='paired-plane maximum absolute value',
                                 linf_relative=float(abs(delta).max()/scale),rms_relative=float(np.sqrt(np.sum(w*delta**2)/np.sum(w))/scale)))
                diffs[name,q]=(delta,order)
        paired.append(diffs)
    table=pd.DataFrame(rows);table.to_csv(run['output']/'coordinate_permutation_symmetry.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,8.5),sharex=True)
    for ax,q in zip(axes.flat,fields):
        for name in ['xz-xy','yz-xy']:
            part=table[(table.field==q)&(table.comparison==name)]
            for metric,style in [('linf_relative','-'),('rms_relative','--')]:ax.plot(part.time_us,part[metric],style,marker='o',label=name+' '+metric.replace('_relative',''))
        ax.set_ylabel(q+' normalised discrepancy');ax.set_yscale('symlog',linthresh=1e-14)
    time_axes(axes,run);fig.suptitle('Coordinate-permutation differences · matched native LGL traces')
    note = ('Includes differences in the prescribed initial perturbation across planes.' if run['m']['perturbation_enabled']
            else 'Coordinate permutation is weaker than full spherical symmetry.')
    save_figure(fig,run,'46_coordinate_permutation_symmetry','Area-LGL-weighted RMS; separate traces retained. '+note)
    s=snapshots[-1];fig,axes=plt.subplots(2,4,figsize=(17,8.5))
    for i,name in enumerate(['xz','yz']):
        p=s['planes'][name]
        for ax,q in zip(axes[i],fields):
            delta,order=paired[-1][name,q];native=np.empty_like(delta);native[order]=delta
            limit=max(float(abs(delta).max()),1e-14);comparison=dict(p,values=dict(p['values'],difference=native.ravel()))
            im=draw_plane(ax,run,comparison,'difference',Normalize(-limit,limit),'RdBu_r',contour=False)
            ax.set_title(name+'−xy · '+q);fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('Final paired-plane scalar differences · '+title_time(s))
    save_figure(fig,run,'47_final_plane_symmetry_differences','Native units for each field; symmetric colour ranges. '+note)
    run['permutation_symmetry']=dict(source='Matched native leaf and local-node coordinates; no face merging',
        includes_prescribed_perturbation=run['m']['perturbation_enabled'],
        maximum_relative_linf=float(table.linf_relative.max()),fields=fields)


def plot_mirror_face_traces(run,snapshots):
    h=run['h'];column='symmetry_normal_velocity_max'
    if column not in h:return
    peak_time=float(h.loc[h[column].idxmax(),'time'])
    nearest=min(snapshots,key=lambda s:abs(s['time']-peak_time))
    selected=[nearest,snapshots[-1]];spec=[('yz','velocity_x'),('xz','velocity_y'),('xy','velocity_z')]
    fig,axes=plt.subplots(2,3,figsize=(14,9))
    for i,s in enumerate(selected):
        limit=max(float(abs(s['planes'][name]['values'][q]).max()) for name,q in spec);limit=max(limit,1e-12)
        for ax,(name,q) in zip(axes[i],spec):
            im=draw_plane(ax,run,s['planes'][name],q,Normalize(-limit,limit),'RdBu_r',contour=True)
            ax.set_title(name+' · '+q+'\n'+title_time(s),fontsize=10);fig.colorbar(im,ax=ax,shrink=.7,label='m/s')
    fig.suptitle('Native coordinate-face normal velocity traces · nearest saved peak and final')
    save_figure(fig,run,'48_mirror_face_normal_velocity',f'Nearest saved frame to history maximum at {peak_time*1e6:g} μs. Nonzero DG traces alone do not determine the boundary numerical mass flux.')
    rows=[]
    for s in snapshots:
        for name,q in spec:rows.append(dict(time_us=s['time']*1e6,plane=name,maximum_absolute_normal_velocity_m_s=float(abs(s['planes'][name]['values'][q]).max())))
    table=pd.DataFrame(rows);table.to_csv(run['output']/'mirror_face_trace_extrema.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,6))
    ax.plot(h.time*1e6,h[column],color='black',label='Recorded all-face history maximum')
    for name,_ in spec:
        part=table[table.plane==name];ax.plot(part.time_us,part.maximum_absolute_normal_velocity_m_s,'o--',label=name+' saved-node maximum')
    ax.set_ylabel('Maximum |normal trace velocity| [m/s]');time_axes([ax],run)
    fig.suptitle('Mirror-face trace extrema · history and actual saved nodes')
    save_figure(fig,run,'49_mirror_face_trace_history','Each DG face-side trace is retained; sparse saved frames need not capture the history maximum. This is not a boundary flux audit.')
    run['mirror_face_trace_diagnostic']=dict(history_peak_time_us=peak_time*1e6,history_peak_m_s=float(h[column].max()),nearest_saved_time_us=nearest['time']*1e6)


def write_report(run,snapshots,args):
    out=run['output'];times=np.array([s['time'] for s in snapshots])
    targets=[]
    for figure,ratios in [('5',[.11,.35,.70,.92,1.35,1.52,1.70,1.92]),('6',[0,.7,1.7,8.1]),('10',[3.])]:
        for ratio in ratios:
            target=ratio*PAPER_TS;i=int(np.argmin(abs(times-target)))
            targets.append(dict(paper_figure=figure,paper_ratio=ratio,paper_time_us=target*1e6,nearest_available_time_us=times[i]*1e6,
                                difference_us=float((times[i]-target)*1e6),exact_saved_match=bool(abs(times[i]-target)<1e-12),
                                note='Figure 10 also requires other Mach-number runs' if figure=='10' else 'No synthetic or relabelled snapshot'))
    pd.DataFrame(targets).to_csv(out/'paper_time_availability.csv',index=False)
    pngs=sorted(str(p.relative_to(out)) for p in out.rglob('*.png'))
    h=run['h'];key_history={}
    for q,mode in [('mixing_width','min'),('mixing_width','max'),('temperature_max','max'),('pressure_max','max'),('closure_linf','max')]:
        i=getattr(h[q],'idx'+mode)();key_history[q+'_'+mode]=dict(time_us=float(h.time.loc[i]*1e6),value=float(h[q].loc[i]))
    key_history['final_normalised_cumulative_balances']={q:float(h['balance_'+q].iloc[-1]/h['integral_'+q].iloc[0]) for q in ['energy','mass_air','mass_SF6']}
    mesh_label='fixed uniform' if run['m']['uniform'] else 'AMR'
    mesh_image='37_uniform_mesh_snapshots.png' if run['m']['uniform'] else '37_amr_mesh_snapshots.png'
    entry=run.get('entry_script',str(Path(__file__).resolve()))
    display_note=('所有叶单元均位于同一最细层，不进行粗叶插值；仅将相同坐标的偏密度用求积权重平均。该操作保持原生LGL组分积分，浮点差异在JSON中逐帧报告。' if run['m']['uniform'] else
                  '粗叶的两种偏密度先凸三线性采到名义最细LGL显示格，再对共同节点用物理求积权重平均。平均保持已重采样求积，但粗叶显示插值与原始DG求积不同；逐帧质量差单独报告在JSON和36_display_reconstruction_audit中。')
    mesh_note=(f'本批是固定均匀八分域{run["m"]["k"]}³，h={run["m"]["h"]*1e3:g} mm、N={run["m"]["degree"]}、{run["m"]["ranks"]}个MPI进程。所有快照层级和叶数相同，AMR事件表只有表头，拓扑版本始终不变。' if run['m']['uniform'] else
               '实际叶数随AMR变化。网格减少不等于已测得加速。')
    comparison_note=('额外对照上一批AMR（数据源：'+run['comparison']['source']+'）。40图比较实际历史，41图比较相同时刻固定中心分析球，42图比较200、259、370、710.4 μs原始球壳剖面。两批最细单元宽度和模型参数一致，MPI进程数不同；AMR不作为精确解，也不据此比较性能。' if 'comparison' in run else '')
    initial_note=(f'已启用初始扰动，form={run["m"].get("perturbation_form","original")}，参考a0/R0={run["m"]["amplitude"]:g}、k={run["m"]["wave"]}。' if run['m']['perturbation_enabled'] else
                  f'本批perturbation=0，初始界面未启用扰动。参数中声明的a0/R0={run["m"]["declared_amplitude"]:g}和k={run["m"]["wave"]}未作用于初始几何，有效幅度为0。不能将本批当作论文含扰动RMI工况。')
    source_note=(f'中心赋值模式为{run["m"]["center_mode"]}，有效半径{run["m"]["center_radius"]*1e3:g} mm；历史包含core和positivity修正积分。预算按ΔI+boundary−sponge−core−positivity评价，原始余额同时保留。逐步审计累计与历史核对见source_audit_validation.json；hook调用数不等同于实际修正。' if 'core_integral_energy' in run['h'] else
                 '历史没有core/positivity积分审计列；预算按本批实际提供的ΔI+boundary−sponge和balance评价，不凭空扣除未记录的源。')
    direction_note=('七条射线和坐标置换配对切面的差别均包含规定初始扰动。镜面对称约束作用于各坐标的正负反射。' if run['m']['perturbation_enabled'] else
                    '初始无扰动；七条射线的轴线/对角线差别反映方向离散及采样影响。坐标置换配对图保留独立叶迹，其对称性弱于完整球对称性。')
    report=dict(source=str(run['folder'].resolve()),parameters=run['parameters'],paper_pdf=str(args.paper.resolve()) if args.paper else None,paper_ts_us=370.,key_history=key_history,
                configuration=dict(perturbation_form=run['m'].get('perturbation_form','original'),perturbation_enabled=run['m']['perturbation_enabled'],declared_amplitude=run['m']['declared_amplitude'],effective_amplitude=run['m']['amplitude'],center_mode=run['m']['center_mode'],effective_center_radius_m=run['m']['center_radius'],buffer_enabled=run['m']['buffer_enabled']),
                source_audit=run.get('source_audit'),permutation_symmetry=run.get('permutation_symmetry'),mirror_face_traces=run.get('mirror_face_trace_diagnostic'),
                initial_perturbation_audit=run.get('initial_perturbation_audit'),
                mesh=dict(path=run['m']['mesh_path'],octant_finest_equivalent=run['m']['k'],mpi_ranks=run['m']['ranks']),comparison=run.get('comparison'),
                actual_times_us=(times*1e6).tolist(),paper_time_availability=targets,validation=[s['report'] for s in snapshots],png_files=pngs,
                original_data_modified=False,solver_executed=False,geometric_smoothing=False,
                unavailable='Ma=1.2/1.8, t/ts=3 for Fig10, and t/ts=8.1 for Fig6; run ends at 1.92 using paper ts',
                quantitative_source='Original DG LGL quadrature, saved history/radial CSV and explicitly labelled independent-leaf convex traces',
                closure_conventions=dict(exported='p_theta/p_EOS - 1',history='Linf and volume RMS of exported closure',spatial_signed='(p_EOS-p_theta)/p_theta'))
    (out/'postprocess_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    command=[sys.executable,entry,str(args.run.resolve()),'--output-dir',str(out.resolve()),'--cache-dir',str(args.cache_dir.resolve()),'--dpi',str(args.dpi),'--pixels',str(args.pixels)]
    if args.paper:command+=['--paper',str(args.paper.resolve())]
    if getattr(args,'compare_run',None):command+=['--compare-run',str(args.compare_run.resolve())]
    (out/'plot_command.txt').write_text(shlex.join(command)+'\n')
    (out/'README.md').write_text(f'''# Wu air–SF6 octant {mesh_label} MPI / {args.run.name}

只对已有流场作后处理，生成{len(pngs)}张PNG。没有执行CFD、改动原始数据、生成缺失时刻、安装依赖或输出矢量图。脚本：{entry}。

{initial_note}

## 主要图入口

- [Figure 1式：初始完整球面及参数几何对照](01_fig1_prescribed_vs_saved.png)
- [Figure 2式：初始密度与计算域](02_fig2_initial_density_setup.png)
- [Figure 5式：八个真实时刻的密度切片](03_fig5_density_y0_actual_times_local.png)
- [Figure 6式：可用对应时刻的等值面](04_fig6_available_matching_times.png)；[全部八帧界面](04b_interface_all_saved_times.png)
- [Figure 10式：当前工况最终三个切面](05_fig10_style_Yair_final_three_planes.png)
- [混合宽度及增长率](11_mixing_width_growth.png)；[闭合与对称边界](13_closure_symmetry_history.png)；[质量和能量收支](14_mass_energy_budgets.png)
- [密度对数色标演化](30b_log_evolution_rho.png)；[中心压缩放大](32b_central_compression_zoom.png)；[温度峰值位置](34_peak_location_hg.png)
- [实际网格切片]({mesh_image})；[七方向界面位置](38_directional_interface_crossings.png)；[原生方向剖面](directional_profiles)；[DG面与显示面对照](surface_comparisons)
- [坐标置换对称性](46_coordinate_permutation_symmetry.png)；[最终三切面配对差](47_final_plane_symmetry_differences.png)；[中心与正性积分审计](45_assignment_positivity_audit.png)（以实际可用列为准）
- [对称面法向速度原生迹](48_mirror_face_normal_velocity.png)；[保存节点与历史极值](49_mirror_face_trace_history.png)。法向迹非零不能单独证明边界数值质量通量非零。
{('- [初始扰动位移、球谐能谱与镜面兼容性](06_initial_perturbation_diagnostics.png)' if 'initial_perturbation_audit' in run else '')}

{comparison_note}

## 与附件论文的对应

- Figure 1：初始完整红色球面，分别显示参数公式的正八分体镜像和保存偏密度场的连续显示镜像，并作同尺度对照。{initial_note}镜像延拓保留本算例的对称面约束。几何幅度乘1。
- Figure 2：初始三维密度切面及Yair=.5曲面、y=0原生密度布局。本批真实域[0,.2]³与论文图示不同；标出R0、静止驱动过渡Rs和坐标方向海绵条带。原点是流体，未画出不存在的中央固壁。
- Figure 5：密度图采用本批实际保存的0、81.4、200、259、370、529.1、629、710.4 μs。每幅均标绝对时间和t/370 μs。提供逐帧色标和统一色标，未将最近帧重标为原论文时刻。精确时刻覆盖见paper_time_availability.csv。
- Figure 6：可直接对应的t/ts=0/.7/1.7绘制为主图，另给全部保存时刻的曲面演化；原文8.1时刻未运行到。连续显示与原始DG面逐帧对照保存在surface_comparisons。
- Figure 10：本批只有Ma={run['m']['mach']:g}且最晚t/ts=1.92；没有原文多Mach、t/ts=3的数据。仅参考其Yair的0–1彩虹色标和并列布局，画最终三个正交切面及最后三个真实时刻，不冒充多Mach比较。

论文ts=370 μs仅作原文时间归一化，不当作本批已测得的精确汇聚时刻。压力梯度半径是最大梯度代理，可能在入射、透射及反射波之间换支；近中心有限壳值不表示精确达到球心。

## 原始诊断与显示重构

原始owned VTU按root_id/morton_path/level解码实际叶尺寸，核对MPI清单、连通性、唯一覆盖、LGL坐标、状态恒等式、六变量积分和径向球壳。剖面保留独立叶迹，切片不跨DG面平均。几何面提取使用相邻LGL小六面体的线性四面体；本图未采用跨激波样条，也未重新启用已撤销的高阶显示细化。

连续显示：{display_note}显示重构不产生新的CFD解。曲面只平滑光照法向，不移动顶点、不放大扰动，原始未平均面同时保留。

混合宽度、守恒预算、能量和壳平均来自原始状态/CSV。W0使用本批实际初值{run['h'].mixing_width.iloc[0]*1e3:.6g} mm，没有强行使用论文1.53 mm。W包含物理输运、数值耗散、初始化与有限壳平均的共同影响；dW/dt为不规则历史点的未平滑数值微分。

速度涡量、密度梯度和baroclinic量由原生叶内DG多项式导数计算，缺少BR1/面跳跃贡献；作为同一后处理约定下的诊断，不冒称求解器导出的梯度。有限壳RMS含壳厚方向变化；{direction_note}光学纹影未沿视线积分。

本批导出的closure_relative为pθ/pEOS−1，历史L∞和RMS沿用该口径；空间带符号图另外计算(pEOS−pθ)/pθ，两个定义不可仅变号当成完全相同。峰值节点定位沿用导出场的绝对值。中心压缩使密度和压力跨度较大，因此保留全值域线性色图，并补充统一对数色标和中心40 mm局部放大，不通过削掉峰值来提升对比度。

## 本批模型边界及收支

{source_note}VTU实际读取{len(run['m']['fields'])}个字段。动量包括对称面压力/黏性作用；原始质量/能量变化不能直接标成累计守恒误差。海绵中的SF6独立监测。

八分域量未自动乘8；只有明确标注的初始球面作几何镜像。整个镜像等效{2*run['m']['k']}³与八分域最细等效{run['m']['k']}³不同。{mesh_note}未作物理正确性或收敛性验收。

postprocess_summary.json保存各帧核对及显示重构量；plot_command.txt为复现命令。所有图使用真实物理时间，空间为mm，径向归一化图另有r/R0标识。
''')
    print('Completed:',out,'PNGs:',len(pngs),flush=True)


def main(expected_mesh=None,script_path=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cache-dir',type=Path);parser.add_argument('--dpi',type=int,default=180)
    parser.add_argument('--pixels',type=int,default=900);parser.add_argument('--camera',nargs=3,type=float,default=[1.6,2.8,1.8]);parser.add_argument('--roll',type=float,default=-5)
    parser.add_argument('--paper',type=Path,help='Optional reference-paper PDF recorded in the postprocessing metadata')
    parser.add_argument('--skip-3d',action='store_true');parser.add_argument('--skip-history',action='store_true')
    parser.add_argument('--density-single-until',type=float,help='Export only individual density PNGs through this saved-time t/ts ratio')
    parser.add_argument('--compare-run',type=Path,help='Optional compatible Wu run for original history/shell comparisons')
    args=parser.parse_args()
    if args.density_single_until is not None and (not np.isfinite(args.density_single_until) or args.density_single_until<0):parser.error('--density-single-until must be finite and nonnegative')
    base.configure_plot_style();out=args.output_dir or args.run/'plots'/('density_single_frames' if args.density_single_until is not None else '')
    run=load_run(args.run,out,args.dpi)
    if run['m'].get('buffer_enabled') or run['m'].get('center_enabled'):raise ValueError('Use plot_3d_wu_air_sf6_implosion_octant_center_geometric_mpi.py for stretched-buffer centre-assignment data and its extended budgets')
    if expected_mesh is not None and run['m']['mesh_path']!=expected_mesh:raise ValueError('This entry point expects mesh path '+expected_mesh)
    run['entry_script']=str(Path(script_path or __file__).resolve())
    if args.cache_dir is None:args.cache_dir=Path(tempfile.gettempdir())/(run['folder'].parent.parent.name+'_'+run['folder'].parent.name+'_plot_cache')
    if args.density_single_until is not None:
        rows=[row for row in run['samples'].itertuples(index=False) if row.vtk_written and row.time<=args.density_single_until*PAPER_TS+1e-14]
        snapshots=[read_density_plane_snapshot(run,row,args.cache_dir) for row in rows]
        plot_density_single_frames(run,snapshots)
        command=[sys.executable,run['entry_script'],str(args.run.resolve()),'--output-dir',str(out.resolve()),'--cache-dir',str(args.cache_dir.resolve()),'--dpi',str(args.dpi),'--density-single-until',str(args.density_single_until)]
        (out/'plot_command.txt').write_text(shlex.join(command)+'\n')
        return
    args.surface_radius_mm=run['m']['radius']*1.2e3
    if not args.skip_history:plot_histories(run);plot_radial(run);plot_source_audit(run)
    plot_initial_perturbation(run)
    snapshots=[read_snapshot(run,row,args.cache_dir) for row in run['samples'].itertuples(index=False) if row.vtk_written]
    plot_spatial(run,snapshots);plot_snapshot_diagnostics(run,snapshots);plot_rays(run,snapshots);plot_permutation_symmetry(run,snapshots);plot_mirror_face_traces(run,snapshots)
    if not args.skip_3d:
        plot_setup(run,snapshots[0],args);plot_surfaces(run,snapshots,args);plot_initial_spheres(run,snapshots[0],args)
    if args.compare_run:compare_runs(run,load_run(args.compare_run,out,args.dpi))
    write_report(run,snapshots,args)


def save_cache(path,snapshot,fingerprint):
    payload=dict(fingerprint=fingerprint,report=json.dumps(snapshot['report']),native_surface=snapshot['native_surface'],surface=snapshot['surface'],
                 surface_normals=snapshot['surface_normals'],surface_density=snapshot['surface_density'])
    for name,plane in snapshot['planes'].items():
        payload[name+'_coords']=plane['coords'];payload[name+'_width']=plane['width'];payload[name+'_levels']=plane['levels']
        for q,v in plane['values'].items():payload[name+'_field_'+q]=v
    for i,curves in enumerate(snapshot['rays']):
        payload[f'ray{i}_breaks']=np.r_[0,np.cumsum([len(r) for r,_ in curves])]
        payload[f'ray{i}_radius']=np.concatenate([r for r,_ in curves])
        for q in RAY_FIELDS:payload[f'ray{i}_{q}']=np.concatenate([v[q] for _,v in curves])
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**payload)


def load_cache(path,fingerprint,row,m):
    if not path.exists():return None
    with np.load(path,allow_pickle=False) as data:
        if str(data['fingerprint'])!=fingerprint:return None
        result=dict(index=int(row.index),time=float(row.time),stem=row.stem,report=json.loads(str(data['report'])),planes={},rays=[])
        for q in ['native_surface','surface','surface_normals','surface_density']:result[q]=data[q]
        for name,_,a,b,*_ in SLICES:
            values={q:data[name+'_field_'+q] for q in m.get('plane_fields',PLANE_FIELDS)}
            result['planes'][name]=make_plane(data[name+'_coords'],values,data[name+'_width'],data[name+'_levels'],m,('xyz'[a],'xyz'[b]))
        for i in range(len(DIRECTIONS)):
            cuts=data[f'ray{i}_breaks'];r=data[f'ray{i}_radius'];v={q:data[f'ray{i}_{q}'] for q in RAY_FIELDS}
            result['rays'].append([(r[a:b],{q:w[a:b] for q,w in v.items()}) for a,b in zip(cuts[:-1],cuts[1:])])
    print('Using source-verified cache:',row.stem,flush=True);return result


def read_snapshot(run,row,cache_dir):
    m=run['m'];fingerprint=identity(run,row);path=cache_dir/(row.stem+'.npz')
    cached=load_cache(path,fingerprint,row,m)
    if cached is not None:return cached
    print('Reading',row.stem,'actual leaves',row.leaf_elements,flush=True)
    n=m['n'];occupied=np.zeros(m.get('all_k',(m['k'],)*3)[::-1],dtype=np.uint8);seen=set();counts=np.zeros(m['max_level']+1,dtype=int)
    fields=m.get('fields',FIELDS);plane_fields=m.get('plane_fields',PLANE_FIELDS)
    integral=np.zeros(6);main_integral=np.zeros(6);extrema={q:[np.inf,-np.inf] for q in fields};shell={q:np.zeros(m['bins']) for q in ['volume','rho','pressure','temperature','Y_air','Y_SF6','radial_velocity']}
    buffers={name:dict(coords=[],width=[],levels=[],values={q:[] for q in plane_fields}) for name,*_ in SLICES}
    projection=DisplayProjection(m);native=[];rays=[[] for _ in DIRECTIONS];enstrophy=0.;kinetic=0.;internal=0.;consistency=0.;piece_count=0
    peaks={q:dict(value=-np.inf) for q in ['temperature','closure','rho']};alpha_integral=0.;active_leaves=0;sponge_mass=0.
    main_count=0;main_kinetic=0.;main_internal=0.;main_enstrophy=0.;main_volume=0.;full_volume=0.;buffer_mass=0.;core_nodes=0;core_elements=0;core_volume=0.;donor_max=0.
    quad0=np.einsum('k,j,i->kji',m['weights'],m['weights'],m['weights'])/8
    pieces=ET.parse(run['folder']/(row.stem+'.pvtu')).getroot().findall('.//Piece')
    if len(pieces)!=m['ranks'] or len({p.get('Source') for p in pieces})!=m['ranks']:raise ValueError('Invalid MPI inventory')
    for entry in pieces:
        c,f,ids,t,revision=amr.read_shard(run['folder']/entry.get('Source'),m,fields)
        if abs(t-row.time)>1e-15 or revision!=row.revision:raise ValueError('Snapshot time/revision mismatch')
        if m.get('stretched'):lower,width,fine,main=stretched_leaf_geometry(c,ids,m)
        else:
            lower,width,fine=amr.leaf_geometry(c,ids,m);main=np.ones(len(c),bool)
        counts+=np.bincount(ids['level'],minlength=len(counts));piece_count+=1;main_count+=int(main.sum())
        for e in range(len(c)):
            key=tuple(int(ids[q][e]) for q in ['root_id','morton_path','level'])
            if key in seen:raise ValueError('Duplicate stable owned leaf')
            seen.add(key);x,y,z=fine[e];size=2**(m['max_level']-int(ids['level'][e]));block=occupied[z:z+size,y:y+size,x:x+size]
            if block.size!=size**3 or np.any(block):raise ValueError('Overlapping/outside octree leaves')
            block[...]=1
        for q in fields:
            if not np.isfinite(f[q]).all():raise ValueError('Nonfinite '+q)
            if len(c):extrema[q][0]=min(extrema[q][0],float(f[q].min()));extrema[q][1]=max(extrema[q][1],float(f[q].max()))
        if not len(c):continue
        if any(f[q].min()<=0 for q in ['rho','pressure','temperature','theta']):raise ValueError('Nonpositive primitive state')
        cell_volume=np.prod(width,axis=1) if width.ndim==2 else width**3
        quad=quad0[None]*cell_volume[:,None,None,None];full_volume+=float(cell_volume.sum());main_volume+=float(cell_volume[main].sum())
        conserved=[f['momentum_'+q] for q in 'xyz']+[f['energy'],f['rho_air'],f['rho_SF6']]
        integral+=[float(np.sum(q*quad)) for q in conserved]
        main_integral+=[float(np.sum((q*quad)[main])) for q in conserved]
        rho=f['rho'];eos=f['temperature']*(m['gas'][0]*f['rho_air']+m['gas'][1]*f['rho_SF6'])
        ke=.5*sum(f['momentum_'+q]**2 for q in 'xyz')/rho
        internal+=float(np.sum((f['energy']-ke)*quad));kinetic+=float(np.sum(ke*quad))
        main_internal+=float(np.sum(((f['energy']-ke)*quad)[main]));main_kinetic+=float(np.sum((ke*quad)[main]))
        errors=[abs((f['rho_air']+f['rho_SF6'])/rho-1),abs(f['Y_air']-f['rho_air']/rho),
                abs((f['energy']-ke)/f['theta']/f['pressure']-1),abs(f['pressure']/eos-1-f['closure_relative'])]
        for q in 'xyz':errors.append(abs(f['momentum_'+q]/rho-f['velocity_'+q])/np.maximum(abs(f['velocity_'+q]),1))
        consistency=max(consistency,max(float(q.max()) for q in errors))
        derived=local_derivatives(f,width,m,c);enstrophy+=float(np.sum(.5*derived['vorticity_magnitude']**2*quad))
        main_enstrophy+=float(np.sum((.5*derived['vorticity_magnitude']**2*quad)[main]))
        alpha_integral+=float(np.sum((quad*f['alpha'])[main]));active_leaves+=int(np.count_nonzero(f['alpha'][main].max(axis=(1,2,3))>0))
        sponge_mass+=float(np.sum(quad*f['rho_SF6']*(f['sponge_sigma']>0)))
        if 'center_assignment_mask' in f:
            mask=f['center_assignment_mask']>0.5;core_nodes+=int(mask.sum());core_elements+=int(mask.any(axis=(1,2,3)).sum())
            core_volume+=float(np.sum(quad*mask));donor_max=max(donor_max,float(f['center_donor_distance'].max()))
            if not np.array_equal(mask,np.linalg.norm(c,axis=-1)<m['center_radius']):raise ValueError('Saved centre mask disagrees with geometric target')
            buffer_mass+=float(np.sum(quad*f['rho_SF6']*(f['outer_buffer_mask']>.5)))
        for key,q in [('temperature','temperature'),('closure','closure_relative'),('rho','rho')]:
            value=abs(f[q]) if key=='closure' else f[q];index=np.unravel_index(np.argmax(value),value.shape)
            if value[index]>peaks[key]['value']:
                peaks[key]=dict(value=float(value[index]),signed_value=float(f[q][index]),position_m=c[index].tolist(),
                                radius_m=float(np.linalg.norm(c[index])),Y_air=float(f['Y_air'][index]),alpha=float(f['alpha'][index]),
                                sponge_sigma=float(f['sponge_sigma'][index]))
        radius=np.linalg.norm(c,axis=-1);bin_index=np.floor(radius/m['rmax']*m['bins']).astype(int);valid=bin_index<m['bins']
        shell['volume']+=np.bincount(bin_index[valid],weights=np.broadcast_to(quad,radius.shape)[valid],minlength=m['bins'])
        for q in shell:
            if q!='volume':shell[q]+=np.bincount(bin_index[valid],weights=(quad*f[q])[valid],minlength=m['bins'])
        all_fields=dict(f,**derived);all_fields['pressure_eos']=eos;all_fields['closure_signed']=eos/f['pressure']-1
        for name,normal,a,b,omega,baro,sign in SLICES:
            buf=buffers[name];mask=(abs(lower[:,normal])<1e-12)&main
            selection=[mask,slice(None),slice(None),slice(None)];selection[3-normal]=0;selection=tuple(selection)
            buf['coords'].append(c[selection][...,[a,b]].reshape(-1,n*n,2).copy());buf['width'].append(width[mask,0] if width.ndim==2 else width[mask]);buf['levels'].append(ids['level'][mask])
            for q in plane_fields:
                if q=='level':value=np.repeat(ids['level'][mask],n*n)
                elif q=='omega_normal':value=(sign*derived[omega][selection]).ravel()
                elif q=='baroclinic_normal':value=(sign*derived[baro][selection]).ravel()
                else:value=all_fields[q][selection].ravel()
                buf['values'][q].append(value.copy())
        phi=f['rho_SF6']-f['rho_air']
        if np.any(phi[~main]>=0):raise ValueError('Material isosurface outside the displayed main box')
        native.append(amr.extract_surface(c,phi,main))
        main_fields={q:v[main] for q,v in f.items()}
        projection.add(main_fields,ids['level'][main],fine[main]);collect_rays(main_fields,lower[main],width[main,0] if width.ndim==2 else width[main],m,rays)
        if piece_count%64==0:print(f'  {row.stem}: {piece_count}/{m["ranks"]} MPI pieces checked',flush=True)
    if len(seen)!=row.leaf_elements or not np.all(occupied==1):raise ValueError('Incomplete owned leaf coverage')
    hist=run['h'].loc[abs(run['h'].time-row.time)<1e-14].iloc[0]
    if not np.isclose(full_volume,m.get('domain_length',m['length'])**3,rtol=1e-11) or not np.isclose(main_volume,m['length']**3,rtol=1e-11):raise ValueError('Physical main/full domain volume mismatch')
    if 'core_nodes' in hist.index:
        if int(hist.core_nodes)!=core_nodes or int(hist.core_elements)!=core_elements or not np.isclose(core_volume,hist.core_quadrature_volume,rtol=1e-10,atol=1e-18) or not np.isclose(donor_max,hist.core_donor_distance_max,rtol=1e-10,atol=1e-13):raise ValueError('Centre-mask audit disagrees with history')
        if len(seen)-main_count!=int(hist.buffer_leaf_elements):raise ValueError('Buffer leaf count differs from history')
    if not np.array_equal(counts,[hist[f'leaves_level_{l}'] for l in range(len(counts))]):raise ValueError('Layer counts differ')
    keys=['momentum_'+q for q in 'xyz']+['energy','mass_air','mass_SF6'];reference=hist[['integral_'+q for q in keys]].to_numpy(float)
    relative=integral[3:]/reference[3:]-1
    if max(abs(relative))>1e-9 or max(abs(integral[:3]-reference[:3]))>1e-10 or consistency>1e-8:
        raise ValueError(f'Native integral/EOS identity mismatch: E/air/SF6={relative.tolist()}, momentum={(integral[:3]-reference[:3]).tolist()}, identity={consistency}')
    radial=pd.read_csv(run['folder']/(row.stem+'_radial.csv'),float_precision='round_trip');valid=shell['volume']>0
    if not np.allclose(shell['volume'],radial.quadrature_volume,rtol=1e-10,atol=1e-18):
        reference_volume=radial.quadrature_volume.to_numpy();worst=np.argsort(abs(shell['volume']-reference_volume))[-5:]
        raise ValueError(f"Saved shell volumes differ: rmax={m['rmax']}, bins={m['bins']}, sums={shell['volume'].sum()}/{reference_volume.sum()}, bins {[(int(i),float(shell['volume'][i]),float(reference_volume[i])) for i in worst]}")
    shell_errors={}
    for q in shell:
        if q=='volume':continue
        value=np.divide(shell[q],shell['volume'],out=np.full(m['bins'],np.nan),where=valid)
        error=float(np.nanmax(abs(value-radial[q])));shell_errors[q]=error
        if error>1e-8*max(float(abs(radial[q]).max()),1):raise ValueError('Saved shell average differs: '+q)
    shared,display_report=projection.finish(main_integral[-2:]);del projection
    phi=shared[1]-shared[0];low,high=continuous.continuous_element_bounds(phi,m)
    surface=continuous.extract_continuous_surface(phi,low,high,m,octant=False)
    topology,light_normals=continuous.topology_and_normals(surface)
    if topology['internal_open_edges'] or topology['nonmanifold_edges']:raise ValueError('Continuous display surface has internal cracks')
    density=sample_display(shared[0]+shared[1],surface.mean(axis=1),m)
    del shared,phi,low,high
    native=np.concatenate(native);native_topology,_=continuous.topology_and_normals(native)
    planes={}
    for name,_,a,b,*_ in SLICES:
        buf=buffers[name];planes[name]=make_plane(np.concatenate(buf['coords']),{q:np.concatenate(v) for q,v in buf['values'].items()},np.concatenate(buf['width']),np.concatenate(buf['levels']),m,('xyz'[a],'xyz'[b]))
    for curves in rays:
        curves.sort(key=lambda pair:pair[0][0])
        if not curves or abs(curves[0][0][0])>1e-12 or abs(curves[-1][0][-1]-m['rmax'])>1e-12:raise ValueError('Native ray cover missing')
        if max((abs(a[0][-1]-b[0][0]) for a,b in zip(curves,curves[1:])),default=0)>1e-12:raise ValueError('Native ray gap')
    report=dict(stem=row.stem,time_us=float(row.time*1e6),revision=int(row.revision),mpi_pieces=len(pieces),leaf_elements=len(seen),
                leaves_per_level=counts.tolist(),full_leaf_cover=True,stable_ids_unique=True,connectivity_valid=True,
                energy_air_SF6_relative_disagreements=relative.tolist(),momentum_absolute_disagreements=(integral[:3]-reference[:3]).tolist(),
                maximum_state_identity_error=consistency,shell_average_absolute_errors=shell_errors,global_extrema=extrema,
                display_projection=display_report,continuous_surface=topology,native_surface=native_topology,
                octant_kinetic_energy_J=kinetic,octant_internal_energy_J=internal,octant_local_DG_enstrophy_m3_s2=enstrophy,
                derivative_method='Element-local DG polynomial differentiation; no BR1/interleaf jump contribution')
    report.update(peaks=peaks,alpha_volume_mean=alpha_integral/m['length']**3,active_leaf_fraction=active_leaves/main_count,
                  SF6_mass_fraction_at_sponge_nodes=sponge_mass/integral[-1],main_leaf_elements=main_count,
                  main_integrals=main_integral.tolist(),main_volume_m3=main_volume,full_volume_m3=full_volume,
                  main_kinetic_energy_J=main_kinetic,main_internal_energy_J=main_internal,main_local_DG_enstrophy_m3_s2=main_enstrophy,
                  SF6_mass_fraction_at_buffer_nodes=buffer_mass/integral[-1],core_nodes=core_nodes,core_elements=core_elements,
                  core_volume_m3=core_volume,core_max_donor_distance_m=donor_max)
    result=dict(index=int(row.index),time=float(row.time),stem=row.stem,planes=planes,rays=rays,report=report,
                native_surface=native,surface=surface,surface_normals=light_normals,surface_density=density)
    save_cache(path,result,fingerprint)
    print(f'Validated {row.stem}: integral Δ={max(abs(relative)):.3g}; display mass Δ={max(abs(x) for x in display_report["resampling_relative_mass_change"]):.3g}',flush=True)
    return result


if __name__=='__main__':main()
