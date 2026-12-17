#!/usr/bin/env python3
"""PNG postprocessing of saved planar shock/bubble octree MPI results.

Reuse established shock/bubble plotting and AMR VTU decoding. Sample actual
leaf-local piecewise trilinear nodal fields for 30-degree cuts and volume
rays; do not replace the adaptive mesh with a fictitious uniform solution.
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
import xml.etree.ElementTree as ET

import plot_3d_planar_shock_bubble_mpi as old
import plot_3d_planar_shock_bubble_density as density
import render_3d_planar_shock_bubble_mpi as volume
import plot_3d_pullin_air_helium_implosion_amr_mpi as adaptive
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, Normalize
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre

PHYSICS = ['density','velocity_x','velocity_y','velocity_z','pressure_theta','temperature','Y_He','X_He',
           'theta','rho_air','rho_helium','pressure_eos','closure_relative','alpha','vorticity_x','vorticity_y',
           'vorticity_z','vorticity_magnitude','density_gradient_magnitude','mu','kappa','D_He']
FIELDS = PHYSICS+adaptive.ETA
PLANE_FIELDS = list(dict.fromkeys([*old.PLANE_FIELDS,'temperature','Y_He','theta','pressure_eos',*adaptive.ETA]))
IDENTITY = ['root_id','morton_path','level','owner_rank']


def load_run(root, output, dpi):
    histories = list(root.rglob('planar_shock_bubble_amr_3d_mpi_history.csv'))
    if len(histories) != 1: raise ValueError('Pass a batch containing exactly one AMR planar shock/bubble run')
    folder = histories[0].parent; text = (folder/'run_parameters.txt').read_text()
    h = pd.read_csv(histories[0],float_precision='round_trip'); manifest = pd.read_csv(folder/old.MANIFEST,float_precision='round_trip')
    if h.iloc[0]['sample'] != 'Initial' or h.iloc[-1]['sample'] != 'Final' or np.any(np.diff(h.time) <= 0):
        raise ValueError('Expected completed, time-ordered history')
    if manifest['index'].duplicated().any() or np.any(np.diff(manifest.time) <= 0): raise ValueError('Invalid manifest ordering')
    def match(pattern): return re.search(pattern,text)
    domain = match(r'Domain\s*:\s*\(([^)]+)\)\s*to\s*\(([^)]+)\)')
    lower,upper = [np.fromstring(domain[i],sep=' ') for i in (1,2)]
    bubble = match(r'Bubble center:\s*\(([^)]+)\), radius\s*=\s*([\d.eE+-]+)')
    center = np.fromstring(bubble[1],sep=' '); radius = float(bubble[2])
    roots = np.array(list(map(int,match(r'Base elements:\s*(\d+)x(\d+)x(\d+)').groups())))
    degree = int(match(r'Degree\s*:\s*(\d+)')[1]); level = int(match(r'Extra levels\s*:\s*(\d+)')[1])
    poly = Legendre.basis(degree); nodes = np.r_[-1.,poly.deriv().roots(),1.]
    weights = 2/(degree*(degree+1)*poly(nodes)**2)
    if not np.allclose((upper-lower)/roots,(upper-lower)[0]/roots[0],atol=1e-14,rtol=0): raise ValueError('Expected cubic octree leaves')
    if not re.search(r'subcells\s*=\s*0',text): raise ValueError('Native LGL VTU required')
    shock = match(r'Shock\s*:\s*x\s*=\s*([\d.eE+-]+), Mach\s*=\s*([\d.eE+-]+)')
    shock_x,mach = float(shock[1]),float(shock[2])
    ambient = tuple(map(float,match(r'Ambient\s*:\s*p\s*=\s*([\d.eE+-]+), T\s*=\s*([\d.eE+-]+)').groups()))
    gamma = tuple(map(float,match(r'Gas gamma\s*:\s*([\d.eE+-]+),\s*([\d.eE+-]+)').groups()))
    molar = tuple(map(float,match(r'Molar masses\s*:\s*([\d.eE+-]+),\s*([\d.eE+-]+)').groups()))
    gas = np.array([8.31446261815324/(q*1e-3) for q in molar]); speed = mach*np.sqrt(gamma[0]*gas[0]*ambient[1])
    p2 = ambient[0]*(1+2*gamma[0]/(gamma[0]+1)*(mach**2-1))
    impact = (center[0]-radius-shock_x)/speed
    if not np.allclose(manifest.tau,(manifest.time-impact)/(radius/1344),atol=1e-5,rtol=0): raise ValueError('Physical and normalized clocks disagree')
    vtk = {row.stem+'.pvtu':row.time for row in manifest.itertuples(index=False) if row.vtk_written}
    datasets = ET.parse(folder/'shock_bubble.pvd').getroot().findall('.//DataSet')
    if len(datasets) != len(vtk) or {d.get('file') for d in datasets} != set(vtk): raise ValueError('PVD inventory mismatch')
    for d in datasets:
        if abs(float(d.get('timestep'))-vtk[d.get('file')]) > 1e-15: raise ValueError('PVD time mismatch')
    h['closure_relative_linf'] = np.maximum(abs(h.closure_relative_min),abs(h.closure_relative_max))
    h['alpha_mean'] = h.alpha_volume_mean
    h['snapshot_index'] = -1
    for row in manifest.itertuples(index=False):
        indices = np.flatnonzero(abs(h.time-row.time) < 1e-15)
        if len(indices) != 1: raise ValueError('Snapshot missing/duplicated in history')
        i = indices[0]; h.loc[i,'snapshot_index'] = row.index
        if h.loc[i,'leaf_elements'] != row.leaf_elements or h.loc[i,'mesh_revision'] != row.mesh_revision: raise ValueError('History topology mismatch')
    # Rate-normalized diagnostics use an explicit positive initial reference rate.
    for q in ['momentum_x','momentum_y','momentum_z','energy','mass_air','mass_helium']:
        scale = (h.integral_mass_air.iloc[0]+h.integral_mass_helium.iloc[0])*speed if q.startswith('momentum') else abs(h['integral_'+q].iloc[0])
        denominator = abs(h['rate_'+q])+abs(h['net_outward_flux_'+q])+scale/h.time.iloc[-1]
        h['relative_rate_balance_'+q] = h['rate_balance_'+q]/denominator
    mesh = old.Mesh(lower,upper,center,radius,shock_x,roots*2**level,(nodes+1)/2,weights/2)
    m = dict(root_shape=roots,roots=int(roots[0]),origin=lower,root_width=float((upper-lower)[0]/roots[0]),
             max_level=level,h=float(mesh.width[0]),degree=degree,n=degree+1,nodes=nodes,weights=weights)
    output.mkdir(parents=True,exist_ok=True)
    return SimpleNamespace(folder=folder,output=output,dpi=dpi,h=h,manifest=manifest,mesh=mesh,m=m,
                           gas=gas,speed=speed,impact=impact,p0=ambient[0],p2=p2,parameters=text)


class Sampler:
    """Positive half-open leaf lookup and convex interpolation of native nodes."""
    def __init__(self,run,owner,lower,width,fields,ids):
        self.run,self.owner,self.lower,self.width,self.fields,self.ids = run,owner,lower,width,fields,ids
        self.identity_lookup = None

    def locate(self,points):
        mesh = self.run.mesh
        if np.any(points < mesh.lower-1e-12) or np.any(points > mesh.upper+1e-12): raise ValueError('Query outside domain')
        logical = (points-mesh.lower)/mesh.width
        logical = np.where(abs(logical-np.rint(logical)) < 2e-12,np.rint(logical),logical)
        cells = np.clip(np.floor(logical).astype(int),0,mesh.counts-1)
        return self.owner[cells[:,2],cells[:,1],cells[:,0]]

    def recorded_elements(self,points,frame):
        """Retain the CSV's explicitly recorded DG trace at roundoff-level faces."""
        e = self.locate(points); different = np.zeros(len(points),bool)
        for q in IDENTITY: different |= frame[q].to_numpy() != self.ids[q][e]
        if different.any():
            if self.identity_lookup is None:
                self.identity_lookup = {tuple(v):i for i,v in enumerate(zip(*(self.ids[q] for q in IDENTITY[:3])))}
            for i in np.flatnonzero(different):
                key = tuple(int(frame[q].iloc[i]) for q in IDENTITY[:3])
                if key not in self.identity_lookup: raise ValueError('CSV refers to an absent leaf')
                e[i] = self.identity_lookup[key]
            delta = points[different]-self.lower[e[different]]; width = self.width[e[different],None]
            if np.any(delta < -2e-13) or np.any(delta > width+2e-13): raise ValueError('CSV owner does not contain its sample')
            distance = np.minimum(abs(delta),abs(delta-width)).min(axis=1)
            if np.any(distance > 2e-13): raise ValueError('CSV ownership differs away from a leaf face')
        for q in IDENTITY:
            if not np.array_equal(frame[q].to_numpy(),self.ids[q][e]): raise ValueError('CSV recorded owner mismatch: '+q)
        return e,int(different.sum())

    def sample(self,points,names,overrides=None,elements=None):
        e = self.locate(points) if elements is None else elements
        local = np.clip((points-self.lower[e])/self.width[e,None],0,1)
        nodes = self.run.mesh.nodes; low = np.clip(np.searchsorted(nodes,local,side='right')-1,0,len(nodes)-2)
        fraction = (local-nodes[low])/(nodes[low+1]-nodes[low])
        answer = {q:np.zeros(len(points)) for q in names}
        data = self.fields if overrides is None else overrides
        for dx,dy,dz in adaptive.cut.CORNERS:
            bits = np.array([dx,dy,dz]); w = np.prod(np.where(bits,fraction,1-fraction),axis=1)
            for q in names: answer[q] += w*data[q][e,low[:,2]+dz,low[:,1]+dy,low[:,0]+dx]
        return answer,e


def read_volume(run,row):
    m = run.m; n = m['n']; count = int(row.leaf_elements)
    fields = {q:np.empty((count,n,n,n)) for q in FIELDS}
    lower = np.empty((count,3)); width = np.empty(count); ids = {q:np.empty(count,dtype=np.int64) for q in IDENTITY}
    owner = np.full(tuple(run.mesh.counts[::-1]),-1,dtype=np.int32); seen = set(); begin = 0
    extrema = {q:[np.inf,-np.inf] for q in PHYSICS}; integral = np.zeros(6); centroid = np.zeros(3); mole = 0.; eos_error = 0.
    pieces = ET.parse(run.folder/(row.stem+'.pvtu')).getroot().findall('.//Piece')
    ranks = int(run.h.mpi_ranks.iloc[0])
    if len(pieces) != ranks or len({p.get('Source') for p in pieces}) != ranks: raise ValueError('PVTU piece inventory mismatch')
    quad0 = np.einsum('i,j,k->kji',m['weights'],m['weights'],m['weights'])/8
    for piece_index,entry in enumerate(pieces,1):
        path = run.folder/entry.get('Source'); c,f,identity,time,revision = adaptive.read_shard(path,m,FIELDS)
        if abs(time-row.time) > 1e-15 or revision != row.mesh_revision: raise ValueError('VTU clock/revision mismatch')
        lo,ww,fine = adaptive.leaf_geometry(c,identity,m); end = begin+len(c)
        if end > count: raise ValueError('Too many leaves')
        lower[begin:end],width[begin:end] = lo,ww
        for q in IDENTITY: ids[q][begin:end] = identity[q]
        for e in range(len(c)):
            key = tuple(int(identity[q][e]) for q in ['root_id','morton_path','level'])
            if key in seen: raise ValueError('Duplicate stable leaf ID')
            seen.add(key); x,y,z = fine[e]; size = 2**(m['max_level']-int(identity['level'][e]))
            block = owner[z:z+size,y:y+size,x:x+size]
            if block.size != size**3 or np.any(block != -1): raise ValueError('Overlapping/outside leaves')
            block[...] = begin+e
        for q in FIELDS:
            if not np.isfinite(f[q]).all(): raise ValueError('Nonfinite field '+q)
            fields[q][begin:end] = f[q]
            if q in extrema and len(c):
                extrema[q][0] = min(extrema[q][0],float(f[q].min())); extrema[q][1] = max(extrema[q][1],float(f[q].max()))
        if len(c):
            if any(f[q].min() <= 0 for q in ['density','pressure_theta','temperature','theta']): raise ValueError('Nonpositive nodal state')
            rho = f['rho_air']+f['rho_helium']
            if np.max(abs(rho/f['density']-1)) > 1e-10 or np.max(abs(f['Y_He']-f['rho_helium']/rho)) > 1e-10: raise ValueError('Composition identity failed')
            eos = f['temperature']*(run.gas[0]*f['rho_air']+run.gas[1]*f['rho_helium'])
            eos_error = max(eos_error,float(np.max(abs(eos/f['pressure_eos']-1))),float(np.max(abs(eos/f['pressure_theta']-1-f['closure_relative']))))
            quad = quad0[None]*ww[:,None,None,None]**3
            energy = f['pressure_theta']*f['theta']+.5*rho*sum(f['velocity_'+q]**2 for q in 'xyz')
            conserved = [rho*f['velocity_'+q] for q in 'xyz']+[energy,f['rho_air'],f['rho_helium']]
            integral += [float(np.sum(q*quad)) for q in conserved]
            centroid += np.sum((quad*f['rho_helium'])[...,None]*c,axis=(0,1,2,3)); mole += float(np.sum(quad*f['X_He']))
        begin = end
        if piece_index%128==0:print(f'  {row.stem}: {piece_index}/{ranks} owned MPI pieces checked',flush=True)
    if begin != count or len(seen) != count or np.any(owner < 0): raise ValueError('Incomplete leaf cover')
    hist = run.h.loc[abs(run.h.time-row.time) < 1e-15].iloc[0]
    counts = np.bincount(ids['level'],minlength=m['max_level']+1)
    if not np.array_equal(counts,[hist[f'leaves_level_{l}'] for l in range(len(counts))]): raise ValueError('Level counts disagree')
    names = ['momentum_'+q for q in 'xyz']+['energy','mass_air','mass_helium']
    reference = hist[['integral_'+q for q in names]].to_numpy(dtype=float); relative = integral[3:]/reference[3:]-1
    if max(abs(relative)) > 1e-9 or max(abs(integral[:3]-reference[:3])) > 1e-11 or eos_error > 1e-9: raise ValueError('Saved quadrature/closure disagrees with history')
    if max(abs(centroid/integral[-1]-hist[['helium_center_'+q for q in 'xyz']].to_numpy(float))) > 1e-10: raise ValueError('Helium centroid mismatch')
    if abs(mole/hist.weighted_species_volume-1) > 1e-9: raise ValueError('Mole-volume quadrature mismatch')
    for q in PHYSICS:
        if not np.allclose(extrema[q],[hist[q+'_min'],hist[q+'_max']],rtol=1e-8,atol=1e-9): raise ValueError('Nodal bound mismatch: '+q)
    report = dict(stem=row.stem,time_us=float(row.time*1e6),tau=float(row.tau),mesh_revision=int(row.mesh_revision),
                  mpi_pieces=ranks,leaf_elements=count,leaves_per_level=counts.tolist(),stable_ids_unique=True,full_octree_cover=True,
                  connectivity_and_lgl_valid=True,energy_air_helium_relative_disagreements=relative.tolist(),
                  momentum_absolute_disagreements=(integral[:3]-reference[:3]).tolist(),EOS_closure_consistency_max=eos_error,global_field_extrema=extrema)
    print(f'Validated {row.stem}: {count} leaves, integral relative error {max(abs(relative)):.3g}',flush=True)
    return Sampler(run,owner,lower,width,fields,ids),report


def native_axis(sampler):
    run = sampler.run; lo,ww = sampler.lower,sampler.width
    selected = np.ones(len(lo),bool)
    for axis in [1,2]: selected &= (lo[:,axis] <= run.mesh.center[axis]+1e-13)&(lo[:,axis]+ww > run.mesh.center[axis]+1e-13)
    records = []
    for e in np.flatnonzero(selected):
        local = 2*(run.mesh.center-lo[e])/ww[e]-1
        wy = adaptive.base.linear_basis(run.m['nodes'],np.array([local[1]]))[0]
        wz = adaptive.base.linear_basis(run.m['nodes'],np.array([local[2]]))[0]
        values = {q:np.einsum('j,k,kji->i',wy,wz,sampler.fields[q][e]) for q in old.AXIS_FIELDS}
        values.update(x=lo[e,0]+ww[e]*run.mesh.nodes,trace_segment=np.full(run.m['n'],e))
        for q in IDENTITY: values[q] = np.full(run.m['n'],sampler.ids[q][e])
        records.append(pd.DataFrame(values))
    records.sort(key=lambda d:d.x.iloc[0]); frame = pd.concat(records,ignore_index=True)
    boundaries = [(d.x.iloc[0],d.x.iloc[-1]) for d in records]
    if abs(boundaries[0][0]-run.mesh.lower[0]) > 1e-12 or abs(boundaries[-1][1]-run.mesh.upper[0]) > 1e-12 or any(abs(a[1]-b[0]) > 1e-12 for a,b in zip(boundaries,boundaries[1:])):
        raise ValueError('Native axis cover is incomplete')
    return frame


def csv_plane(sampler,row,angle):
    run = sampler.run; path = run.folder/f'{row.stem}_slice_{angle}.csv'
    wanted = list(dict.fromkeys(['i','j','x','y','z','r',*IDENTITY,'mesh_revision','time','tau',*PLANE_FIELDS]))
    d = pd.read_csv(path,usecols=wanted,float_precision='round_trip')
    nx,nr = int(d.i.max()+1),int(d.j.max()+1)
    if len(d) != nx*nr or not np.array_equal(d.i,np.tile(np.arange(nx),nr)) or not np.array_equal(d.j,np.repeat(np.arange(nr),nx)):
        raise ValueError('Invalid slice ordering')
    if not np.allclose(d.time,row.time,atol=1e-15,rtol=0) or not np.allclose(d.tau,row.tau,atol=1e-5,rtol=0) or not np.all(d.mesh_revision == row.mesh_revision): raise ValueError('CSV clock/revision mismatch')
    points = d[['x','y','z']].to_numpy(); fields = [q for q in PLANE_FIELDS if q != 'vorticity_normal']
    fields += ['vorticity_y','vorticity_z']
    elements,face_choices = sampler.recorded_elements(points,d)
    actual,e = sampler.sample(points,fields,elements=elements)
    a = np.deg2rad(angle); actual['vorticity_normal'] = -np.sin(a)*actual['vorticity_y']+np.cos(a)*actual['vorticity_z']
    errors = {}
    for q in PLANE_FIELDS:
        error = float(np.max(abs(actual[q]-d[q].to_numpy()))); scale = max(float(abs(d[q]).max()),1.)
        if error > 2e-9*scale: raise ValueError(f'Sampled VTU/CSV mismatch {q}: {error}')
        errors[q] = error
    x,r = d.x.to_numpy().reshape(nr,nx)[0],d.r.to_numpy().reshape(nr,nx)[:,0]
    values = {q:d[q].to_numpy().reshape(nr,nx) for q in PLANE_FIELDS}
    values['level'] = d.level.to_numpy().reshape(nr,nx)
    return old.Plane(x,r,values),dict(angle_degrees=angle,points=len(d),ownership_matches=True,
                                    ownership='Explicit recorded leaf IDs; face-roundoff choices retained',
                                    roundoff_face_choices=face_choices,field_absolute_errors=errors)


def rotated_plane(sampler,reference):
    x,r = np.meshgrid(reference.x,reference.r); angle = np.deg2rad(30.)
    points = np.column_stack([x.ravel(),r.ravel()*np.cos(angle),r.ravel()*np.sin(angle)])
    names = [q for q in PLANE_FIELDS if q != 'vorticity_normal']+['vorticity_y','vorticity_z']
    values,e = sampler.sample(points,names)
    values['vorticity_normal'] = -np.sin(angle)*values['vorticity_y']+np.cos(angle)*values['vorticity_z']
    values = {q:v.reshape(x.shape) for q,v in values.items()}; values['level'] = sampler.ids['level'][e].reshape(x.shape)
    return old.Plane(reference.x.copy(),reference.r.copy(),values)


def verify_axis_csv(sampler,row):
    d = pd.read_csv(sampler.run.folder/(row.stem+'_axis.csv'),float_precision='round_trip')
    points=d[['x','y','z']].to_numpy();elements,face_choices=sampler.recorded_elements(points,d)
    v,e = sampler.sample(points,old.AXIS_FIELDS,elements=elements)
    for q in old.AXIS_FIELDS:
        if np.max(abs(v[q]-d[q])) > 2e-9*max(float(abs(d[q]).max()),1.): raise ValueError('Axis CSV field mismatch: '+q)
    return dict(points=len(d),owner_and_fields_match=True,roundoff_face_choices=face_choices)


def raycast(sampler,view,steps):
    # Same transfer functions as the established renderer, sampled directly
    # inside actual adaptive leaves. No common-grid resampling or face average.
    wave = (1-np.clip(sampler.fields['X_He'],0,1))**2*sampler.fields['density_gradient_magnitude']
    channels = dict(helium=sampler.fields['rho_helium'],wave=wave)
    colour = np.zeros((*view.depth.shape,3),dtype=np.float32); transmittance = np.ones(view.depth.shape,dtype=np.float32)
    valid = view.depth > 0; delta = view.depth/steps
    for i in range(steps):
        active = valid & (transmittance > .006)
        if not active.any(): break
        distance = view.entry[active]+(i+.5)*delta[active]
        points = (view.ray_origins[active]+distance[:,None]*view.direction)*sampler.run.mesh.radius
        v,_ = sampler.sample(points,['helium','wave'],channels)
        blue = 1.15*np.clip(v['helium']/.20,0,1)**1.20
        orange = 4.4*np.clip((v['wave']-48)/172,0,1)**1.50
        extinction = blue+orange; opacity = -np.expm1(-delta[active]*extinction)
        weight = transmittance[active]*opacity/np.maximum(extinction,np.finfo(float).tiny)
        colour[active] += (weight*blue)[:,None]*volume.BLUE+(weight*orange)[:,None]*volume.ORANGE
        transmittance[active] *= 1-opacity
    return colour,transmittance


def save_volume_frame(rendered,view,sample,output,dpi):
    fig,ax = plt.subplots(figsize=(10.8,6.8),facecolor=volume.DARK)
    fig.subplots_adjust(left=.03,right=.97,bottom=.15,top=.83)
    volume.draw(ax,rendered,view,np.array([5,7,11])/255,frame=True)
    fig.text(.05,.945,'PLANAR SHOCK / HELIUM BUBBLE · AMR',fontsize=17,color=volume.LIGHT,weight='semibold')
    fig.text(.05,.885,sample.label+' · Direct sampling in actual AMR leaves',fontsize=11,color=volume.MUTED)
    volume.legend(fig,dark=True,anchor=(.5,.042))
    fig.savefig(output/(sample.stem+'_volume.png'),dpi=dpi,facecolor=volume.DARK); plt.close(fig)


def save_volume_sequence(renderings,view,samples,output,dpi):
    fig,axes = plt.subplots(2,3,figsize=(15,9),facecolor=volume.DARK)
    fig.subplots_adjust(left=.025,right=.975,top=.80,bottom=.13,wspace=.04,hspace=.18)
    for ax,rendered,sample in zip(axes.flat,renderings,samples):
        volume.draw(ax,rendered,view,np.array([5,7,11])/255)
        ax.set_title(sample.label,color=volume.LIGHT,fontsize=10)
    fig.text(.045,.95,'SHOCK–BUBBLE INTERACTION · AMR',color=volume.LIGHT,fontsize=20,weight='semibold')
    fig.text(.045,.89,'Actual saved 3D fields · fixed camera and transfer functions · shock propagates toward +x',color=volume.MUTED,fontsize=11)
    volume.legend(fig,dark=True,anchor=(.5,.035))
    fig.savefig(output/'planar_amr_3d_evolution.png',dpi=dpi,facecolor=volume.DARK); plt.close(fig)


def plot_amr(run,mesh_edges,samples):
    h=run.h; t=h.time*1e6; out=run.output; dpi=run.dpi
    def save(fig,name,note):
        fig.text(.5,.014,note,ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.06,1,.94)); old.save_figure(fig,out/(name+'.png'),dpi)
    def times(axes):
        for ax in np.asarray(axes).flat: ax.set(xlabel='Absolute time [μs]',xlim=(t.iloc[0],t.iloc[-1])); ax.axvline(run.impact*1e6,ls=':',color='.5',lw=.8);ax.grid(alpha=.2)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    axes[0,0].plot(t,h.leaf_elements,label='Actual leaves');axes[0,0].axhline(np.prod(run.mesh.counts),ls='--',color='.5',label='Uniform finest equivalent');axes[0,0].set_ylabel('Leaf elements');axes[0,0].legend(fontsize=8)
    for l in range(run.m['max_level']+1):axes[0,1].step(t,h[f'leaves_level_{l}'],where='post',label=f'Level {l}')
    axes[0,1].set_ylabel('Leaves per level');axes[0,1].legend(fontsize=8)
    for q in ['h_min','h_max']:axes[1,0].plot(t,h[q]*1e3,label=q)
    axes[1,0].set_ylabel('Leaf width [mm]');axes[1,0].legend(fontsize=8);axes[1,1].plot(t,h.dofs);axes[1,1].set_ylabel('7 (N+1)³ × leaves')
    times(axes);fig.suptitle('Actual AMR mesh size and resolution');save(fig,'30_amr_mesh_history','Finest-equivalent cell count is a size reference, not a measured speedup.')
    events=pd.read_csv(run.folder/'amr_history.csv');te=events.time*1e6
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for q in ['refined_parents','coarsened_parents','balance_refined_parents']:axes[0,0].plot(te,events[q],label=q)
    axes[0,0].set_ylabel('Parents per event');axes[0,0].legend(fontsize=7)
    axes[0,1].plot(te,events.migrated_cells);axes[0,1].set_ylabel('Migrated leaves per event')
    axes[1,0].plot(te,events.minimum_scaling);axes[1,0].set_ylabel('Minimum transfer scaling')
    axes[1,1].plot(te,events.eta_max,label='eta max');axes[1,1].plot(te,events.characteristic_travel,label='Travel budget');axes[1,1].legend(fontsize=8);axes[1,1].set_ylabel('Adaptation diagnostics')
    times(axes);fig.suptitle('Accepted-step AMR events');save(fig,'31_amr_events','Events include checks without topology changes. eta differs from HG alpha.')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for q,j in [('energy',3),('mass_air',4),('mass_helium',5)]:
        initial=h['integral_'+q].iloc[0];axes[0,0].plot(t,h['cumulative_budget_error_'+q]/initial,label=q)
        axes[0,1].plot(te,events[f'transfer_change_q{j}']/initial,label=q)
    axes[0,0].set_ylabel('Relative cumulative flux budget');axes[0,1].set_ylabel('Transfer change / initial integral')
    for q in ['mass_air','mass_helium']:axes[1,0].plot(t,h['rate_balance_'+q],label=q)
    axes[1,0].set_ylabel('Instantaneous species balance [kg/s]');axes[1,1].plot(t,h.rate_balance_energy);axes[1,1].set_ylabel('Instantaneous energy balance [W]')
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
    times(axes);fig.suptitle('Accepted-stage flux budgets and conservative transfer');save(fig,'32_amr_conservation','Instantaneous rates, cumulative accepted-flux budgets, and individual transfer changes have distinct meanings.')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for q in ['dt_hyperbolic','dt_accepted']:axes[0,0].plot(t,h[q]*1e9,label=q)
    if h.dt_parabolic.notna().any():axes[0,0].plot(t,h.dt_parabolic*1e9,label='dt_parabolic')
    axes[0,0].set(ylabel='Time step [ns]',yscale='log');axes[0,0].legend(fontsize=8)
    for q in ['positivity_failed','species_mean_repaired','rejected_attempts']:axes[0,1].plot(t,h[q],label=q)
    axes[0,1].set(ylabel='Cumulative processing counts',yscale='symlog');axes[0,1].legend(fontsize=8)
    for q in ['advance_wall_time','amr_wall_time','output_wall_time']:axes[1,0].plot(t,h[q],label=q)
    axes[1,0].set_ylabel('Reported wall time [s]');axes[1,0].legend(fontsize=8)
    timing=pd.read_csv(run.folder/'timing_summary.csv').iloc[0];names=['initialization_seconds','advance_seconds','amr_seconds','output_seconds']
    axes[1,1].bar(range(4),[timing[q] for q in names]);axes[1,1].set_xticks(range(4),['Init','Advance','AMR','Output']);axes[1,1].set_ylabel('Final rank-max timing [s]')
    times(axes.flat[:3]);fig.suptitle('Time-step restrictions, retries and recorded cost');save(fig,'33_amr_cost_repair','Inviscid dt_parabolic is absent. Counts may include repeated stage processing; rank-max times need not add exactly.')
    selected=[s for s in samples if any(abs(s.tau-q)<1e-8 for q in old.FIGURE7_TAUS)]
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained');cmap=plt.get_cmap('viridis',run.m['max_level']+1)
    norm=BoundaryNorm(np.arange(-.5,run.m['max_level']+1.5),cmap.N)
    for ax,s in zip(axes.flat,selected):
        p=s.planes['xy'];im=old.draw_plane(ax,p,'level',norm,cmap,contour=True)
        ax.add_collection(LineCollection(mesh_edges[s.stem],colors='.15',linewidths=.2,alpha=.65));ax.set_title(s.label);ax.set(xlabel='x [mm]',ylabel='y [mm]')
    fig.colorbar(im,ax=axes,label='Octree level',ticks=range(run.m['max_level']+1),shrink=.8);fig.suptitle('Actual centre-plane leaf boundaries and refinement levels')
    old.save_figure(fig,out/'34_amr_mesh_evolution.png',dpi)
    final=samples[-1];fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    for ax,q in zip(axes.flat,['eta_material','eta_pressure','eta_compression','eta_vorticity','eta_hg','eta_buffered']):
        p=final.planes['xy'];v=p.values[q];im=old.draw_plane(ax,p,q,Normalize(0,max(float(v.max()),1e-12)),'magma',contour=True);ax.set_title(q);fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Final adaptation indicators · white XHe=0.5');old.save_figure(fig,out/'35_amr_indicators.png',dpi)


def plot_schlieren(samples,run):
    selected=[s for s in samples if s.tau>0];ref=max(float(np.quantile(np.concatenate([s.planes['xy'].values['density_gradient_magnitude'].ravel() for s in selected]),.999)),1e-12)
    for s in selected:s.planes['xy'].values['mock_schlieren']=np.exp(-12*s.planes['xy'].values['density_gradient_magnitude']/ref)
    old.plane_series([(s,s.planes['xy']) for s in selected],'mock_schlieren','Mock schlieren · actual saved xy samples','S = exp(−12 |∇ρ| / pooled G99.9)',Normalize(0,1),'gray',run.output/'22_mock_schlieren_evolution.png',run.dpi,columns=3)
    final=selected[-1]
    for zoom,name in [(False,'23_mock_schlieren_final'),(True,'24_mock_schlieren_final_zoom')]:
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained');im=old.draw_plane(ax,final.planes['xy'],'mock_schlieren',Normalize(0,1),'gray')
        if zoom:
            center=run.h.helium_center_x.iloc[-1];ax.set_xlim((center-3*run.mesh.radius)*1e3,(center+3*run.mesh.radius)*1e3);ax.set_ylim(-1.6*run.mesh.radius*1e3,1.6*run.mesh.radius*1e3)
        ax.set(xlabel='x [mm]',ylabel='y [mm]',title=final.label);fig.colorbar(im,ax=ax,label='Mock schlieren');fig.supxlabel('Exported BR1 gradient magnitude; exponential display, no optical line integration or artificial sharpening.',fontsize=9)
        old.save_figure(fig,run.output/(name+'.png'),run.dpi)
    return ref


def density_diagnostics(samples,run):
    out=run.output/'density_wave_diagnostics';out.mkdir(exist_ok=True);mesh=run.mesh
    nominal={s.stem:mesh.shock_x+run.speed*s.time for s in samples};level=.5*(run.p0+run.p2)
    rho=[p.values['density'] for s in samples for p in s.planes.values()];pressure=[p.values['pressure_theta'] for s in samples for p in s.planes.values()]
    rn=Normalize(min(v.min() for v in rho),max(v.max() for v in rho));pn=Normalize(min(v.min() for v in pressure),max(v.max() for v in pressure))
    fronts={};records=[]
    for s in samples:
        for name in density.PLANES:
            p=s.planes[name];front,composition,count=density.pressure_front(p,nominal[s.stem],level,mesh.radius)
            band=density.outer_band(p,mesh.radius);valid=np.isfinite(front);baseline=float(np.nanmedian(front[band])) if np.any(band&valid) else np.nan
            center=np.argmin(abs(p.r));near=valid&(abs(p.r)<=1.5*mesh.radius);fronts[(s.stem,name)]=(front,baseline,composition)
            records.append(dict(stem=s.stem,plane=name,time_us=s.time*1e6,tau=s.tau,pressure_level_Pa=level,nominal_incident_x_mm=nominal[s.stem]*1e3,
                                outer_median_x_mm=baseline*1e3,center_x_mm=front[center]*1e3,center_minus_outer_mm=(front[center]-baseline)*1e3,
                                central_range_mm=float(np.ptp(front[near])*1e3) if near.any() else np.nan,XHe_at_central_crossing=composition[center],
                                missing_rows=int((~valid).sum()),rows_with_multiple_crossings=int((count>1).sum()),slice_dx_mm=float(np.median(np.diff(p.x))*1e3)))
    for name in density.PLANES:density.density_series(samples,mesh,nominal,rn,out,run.dpi,name)
    frames=density.closeups(samples,mesh,nominal,level,rn,pn,out,run.dpi)
    density.final_planes(samples[-1],mesh,nominal[samples[-1].stem],level,rn,pn,out,run.dpi)
    density.final_density(samples[-1],mesh,nominal[samples[-1].stem],level,rn,out,run.dpi)
    density.front_plots(samples,frames,mesh,fronts,records,out,run.dpi)
    return dict(incident_speed_m_s=run.speed,pressure_level_Pa=level,reference='Same-frame outer-band mean; not an independent no-bubble solution')


def cache_identity(run,row,args):
    digest=hashlib.sha256(b'planar-amr-derived-cache-v2-recorded-traces')
    for name in ['run_parameters.txt',old.MANIFEST,'planar_shock_bubble_amr_3d_mpi_history.csv',row.stem+'.pvtu']:
        digest.update((run.folder/name).read_bytes())
    paths=[run.folder/p.get('Source') for p in ET.parse(run.folder/(row.stem+'.pvtu')).getroot().findall('.//Piece')]
    paths.extend([run.folder/(row.stem+'_axis.csv'),*(run.folder/f'{row.stem}_slice_{a}.csv' for a in [0,45,90,135])])
    for path in paths:
        stat=path.stat();digest.update(f'{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n'.encode())
    digest.update(json.dumps(dict(pixels=args.volume_pixels,steps=args.ray_steps,skip_volume=args.skip_volume),sort_keys=True).encode())
    return digest.hexdigest()


def save_sample_cache(path,fingerprint,sample,report,edges,image,closeup):
    payload=dict(fingerprint=fingerprint,report=json.dumps(report),edges=edges,axis_columns=np.asarray(sample.profile.columns,dtype=str),
                 plane_names=np.asarray(list(sample.planes),dtype=str),has_volume=image is not None,has_closeup=closeup is not None)
    for q in sample.profile:payload['axis_'+q]=sample.profile[q].to_numpy()
    for name,plane in sample.planes.items():
        payload[name+'_x']=plane.x;payload[name+'_r']=plane.r;payload[name+'_fields']=np.asarray(list(plane.values),dtype=str)
        for q,value in plane.values.items():payload[name+'_field_'+q]=value
    if image is not None:payload.update(volume_colour=image[0],volume_transmittance=image[1])
    if closeup is not None:payload.update(closeup_colour=closeup[0],closeup_transmittance=closeup[1])
    path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**payload)


def load_sample_cache(path,fingerprint,row):
    if not path.exists():return None
    with np.load(path,allow_pickle=False) as data:
        if str(data['fingerprint'])!=fingerprint:return None
        sample=old.Snapshot(row.stem,row.time,row.tau);sample.native=True
        sample.profile=pd.DataFrame({str(q):data['axis_'+str(q)] for q in data['axis_columns']})
        for name in data['plane_names']:
            name=str(name);sample.planes[name]=old.Plane(data[name+'_x'],data[name+'_r'],{str(q):data[name+'_field_'+str(q)] for q in data[name+'_fields']})
        report=json.loads(str(data['report']));edges=data['edges']
        image=(data['volume_colour'],data['volume_transmittance']) if bool(data['has_volume']) else None
        closeup=(data['closeup_colour'],data['closeup_transmittance']) if bool(data['has_closeup']) else None
    print('Using source-verified postprocessing cache:',row.stem,flush=True)
    return sample,report,edges,image,closeup


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--dpi',type=int,default=180);parser.add_argument('--volume-pixels',type=int,default=650);parser.add_argument('--ray-steps',type=int,default=180)
    parser.add_argument('--skip-volume',action='store_true');parser.add_argument('--only-initial-check',action='store_true')
    parser.add_argument('--cache-dir',type=Path,help='Optional source-verified cache of derived planes, native axis traces and rendered images; never a CFD state')
    args=parser.parse_args();old.configure_plot_style();output=args.output_dir or args.run/'plots';run=load_run(args.run,output,args.dpi)
    if args.dpi < 60 or args.volume_pixels < 200 or args.ray_steps < 30:parser.error('Use dpi>=60, volume-pixels>=200 and ray-steps>=30')
    samples=[];reports=[];edges={};rendered=[];volume_samples=[];volout=output/'volume_rendering';volout.mkdir(exist_ok=True)
    view=volume.make_view(run.mesh,args.volume_pixels,downstream=11.8,transverse=2.65)
    rows=list(run.manifest.itertuples(index=False));rows=rows[:1] if args.only_initial_check else rows
    for row in rows:
        if not row.vtk_written:raise ValueError('Native VTK required for this postprocessing portfolio')
        cache_path=args.cache_dir/(row.stem+'.npz') if args.cache_dir else None
        fingerprint=cache_identity(run,row,args) if cache_path else None
        cached=load_sample_cache(cache_path,fingerprint,row) if cache_path else None
        if cached is None:
            sampler,report=read_volume(run,row);sample=old.Snapshot(row.stem,row.time,row.tau);sample.native=True;sample.profile=native_axis(sampler)
            report['axis_csv_check']=verify_axis_csv(sampler,row);report['slice_csv_checks']=[]
            for angle in [0,45,90,135]:
                plane,check=csv_plane(sampler,row,angle);report['slice_csv_checks'].append(check)
                if angle==0:sample.planes['xy']=plane
                if angle==90:sample.planes['xz']=plane
            sample.planes['rotated30']=rotated_plane(sampler,sample.planes['xy'])
            lo,ww=sampler.lower,sampler.width;select=abs(lo[:,2])<1e-12;xy=lo[select,:2];width=ww[select,None]
            mesh_edge=np.stack([xy,xy+np.c_[width[:,0],np.zeros(len(width))],xy+width,xy+np.c_[np.zeros(len(width)),width[:,0]],xy],axis=1)*1e3
            image=closeup=None
            if not args.skip_volume and any(abs(row.tau-q)<1e-8 for q in old.FIGURE7_TAUS):
                print('Raycasting actual AMR leaves:',sample.label,flush=True)
                image=raycast(sampler,view,args.ray_steps)
                if abs(row.tau-1.4)<1e-8:
                    close=volume.make_view(run.mesh,round(args.volume_pixels*1.25),downstream=2.4,transverse=2.)
                    closeup=raycast(sampler,close,args.ray_steps)
            if cache_path:save_sample_cache(cache_path,fingerprint,sample,report,mesh_edge,image,closeup)
            del sampler
        else:sample,report,mesh_edge,image,closeup=cached
        edges[row.stem]=mesh_edge
        if image is not None:
            save_volume_frame(image,view,sample,volout,args.dpi);rendered.append(image);volume_samples.append(sample)
        if closeup is not None:
            close=volume.make_view(run.mesh,round(args.volume_pixels*1.25),downstream=2.4,transverse=2.)
            volume.plot_closeup(closeup,close,sample,volout,args.dpi)
        reports.append(report);samples.append(sample)
        print('CSV ownership/field checks and 30° cut complete:',row.stem,flush=True)
    if args.only_initial_check:
        print(json.dumps(reports,indent=2));return
    old.plot_planes(samples,output,args.dpi);old.plot_profiles(run.mesh,samples,output,args.dpi);old.plot_histories(run.h,output,args.dpi)
    selected=[s for s in samples if any(abs(s.tau-q)<1e-8 for q in old.FIGURE7_TAUS)]
    old.plot_figure7(selected,run.mesh,output,args.dpi);old.plot_early_axis(samples[:4],run.mesh,output,args.dpi)
    old.plot_compression(run.h,run.mesh,output,args.dpi);old.plot_peak_history(run.h,output,args.dpi)
    peak_rows=[]
    for q,label in [('closure_relative_linf','Nearest saved state to closure peak'),('temperature_max','Nearest saved state to temperature peak')]:
        time=run.h.loc[run.h[q].idxmax(),'time'];s=min(samples,key=lambda s:abs(s.time-time))
        if not any(s.stem==v[0].stem for v in peak_rows):peak_rows.append((s,label))
    old.plot_peak_slices(peak_rows,run.mesh,output,args.dpi)
    plot_amr(run,edges,samples);schlieren=plot_schlieren(samples,run);density_report=density_diagnostics(samples,run)
    if rendered:save_volume_sequence(rendered,view,volume_samples,volout,args.dpi)
    pngs=sorted(str(p.relative_to(output)) for p in output.rglob('*.png'))
    summary=dict(source=str(run.folder.resolve()),source_parameters=run.parameters,actual_times_us=[s.time*1e6 for s in samples],actual_taus=[s.tau for s in samples],
                 validation=reports,schlieren_gradient_reference=schlieren,density_diagnostics=density_report,png_files=pngs,
                 volume=dict(sampling='Direct convex trilinear interpolation inside actual octree leaves; independent face traces; no uniform-grid solution reconstruction',
                             pixels=args.volume_pixels,ray_steps=args.ray_steps,camera_fixed=True,transfer_functions_fixed=True,
                             maximum_ray_step_mm=float(np.max(view.depth)*run.mesh.radius/args.ray_steps*1e3)),
                 relative_rate_balance_definition='B/(abs(rate)+abs(net_outward_flux)+S_initial/t_end); momentum S_initial=(initial total mass)*incident speed',
                 solver_executed=False,original_data_modified=False)
    (output/'postprocess_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str(args.run.resolve()/'plots'),'--dpi',str(args.dpi),'--volume-pixels',str(args.volume_pixels),'--ray-steps',str(args.ray_steps)]
    if args.cache_dir:command+=['--cache-dir',str(args.cache_dir.resolve())]
    (output/'plot_command.txt').write_text(shlex.join(command)+'\n')
    (output/'README.md').write_text(f'''# Planar shock–bubble AMR MPI / {args.run.name}

仅对现有数据作后处理，输出{len(pngs)}张PNG。没有运行CFD、改动流场、安装软件或生成矢量图。专用脚本复用旧平面球泡作图模块、密度诊断、体绘制视图和AMR原生VTU解码器。

八个真实三维时刻：初始、tau=1.4/2.6/5.2/9.9/15/24.9、最终tau=25。物理时间统一用μs，空间用mm；Figure7式图保留x/Rb、r/Rb和论文固定色标。30°切片从各时刻真实AMR叶内的派生LGL数据作凸三线性采样，未将45°文件改名冒充30°。四个已有角度的CSV、轴线CSV均与VTU重新采样核对字段和稳定ID归属。

每帧检查全部{int(run.h.mpi_ranks.iloc[0])}个owned分片、root_id/morton_path/level、LGL坐标、连通性、完整且无重叠的八叉树覆盖、层级计数、节点范围、六分量体积分、氦质心、∫XHe dV和EOS闭合。最细等效{'×'.join(map(str,run.mesh.counts))}、N={run.m['degree']}；图上的叶边界和层级来自真实AMR，未将所有叶伪装成固定网格。

轴线主图保留每个实际叶的两端DG迹，按trace_segment分段连接原生LGL点。CSV只存一个归属侧的迹，核对时以文件记录的稳定叶ID为准；少量浮点面点的选侧与通用正侧容差规则不同，保留文件原选侧，不跨面平均。JSON记录这些面点的数量。切片是叶内线性诊断，不是光学沿程积分。黑白纹影采用共享梯度归一化与指数显示，未跨叶平滑或人为锐化激波。

体绘制位于volume_rendering：蓝色为氦偏密度，橙色为(1-XHe)^2|∇ρ|，传递函数和相机跨时刻固定。光线直接定位实际AMR叶并对原生节点凸插值，没有把粗单元填充成一套更细CFD解。每个通道先在节点构造再插值，与旧脚本保持相同约定；这两种颜色不是压力色标。

本次体绘制宽度采样{args.volume_pixels}像素，每条光线{args.ray_steps}步，最长物理步距约{np.max(view.depth)*run.mesh.radius/args.ray_steps*1e3:.3f} mm。增加显示采样不改变原始CFD分辨率。可选cache-dir仅存校验过的派生切片、原生轴线与渲染结果，按源文件大小、修改时间和渲染参数判定复用；不是求解器状态或重启动文件。

density_wave_diagnostics含全域密度、随名义入射波移动的密度/压力窗口、空气区相对同帧外带均值的差，以及压力等值前沿候选。外带差是经验同帧参照，不是独立无泡解；等值前沿可分支、缺测或进入氦区，仅凭变形不能认定失稳。

收支区分瞬时rate+net_outward_flux、接受SSPRK3阶段通量累计余额和逐次AMR转移差。诊断图中的无量纲瞬时残差定义详见JSON。theta不属于六个物理守恒预算；处理计数不等于不同单元或独立物理事件数。inviscid没有黏性dt约束；CSV中的空白dt_parabolic保留为空。

只按已有历史和实际保存帧标注温度/闭合峰值；未构造峰值时刻缺失的三维场。没有论文数值曲线数字化或精确参考解，也没有网格收敛或加速比结论。

优先看13_figure7_rotated30_six_frames、15_compression_translation、34_amr_mesh_evolution、32_amr_conservation、volume_rendering/planar_amr_3d_evolution。校验、采样约定和图像列表见postprocess_summary.json；复现命令见plot_command.txt。
''')
    print('Completed:',output,'PNGs:',len(pngs),flush=True)


if __name__=='__main__':main()
