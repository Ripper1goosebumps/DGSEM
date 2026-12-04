#!/usr/bin/env python3
"""Postprocess saved Pullin AMR MPI data; PNG only, no solver operations.

Reuses fixed-grid Pullin histories, angular diagnostics and field layouts.
VTU is decoded using actual octree leaf IDs and leaf-specific quadrature.
Independent DG traces are retained, including coarse/fine interfaces.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import sys
import xml.etree.ElementTree as ET

import plot_3d_pullin_air_helium_implosion_mpi as base
import render_3d_pullin_air_helium_cutaway as cut
import render_3d_pullin_air_helium_continuous as normals
import render_3d_pullin_initial_sphere as sphere
import render_3d_pullin_multilevel_cutaway as multi
import plot_3d_pullin_initial_audit as initial_audit
from plot_3d_euler_spherical_riemann_mpi import read_data_array
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, Normalize
import matplotlib.tri as mtri
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre

ETA = ['eta_'+s for s in ['material','pressure','density','compression','vorticity','hg','combined','buffered']]
FIELDS = base.FIELDS+ETA


class Run(base.Run):
    @classmethod
    def load(cls, root, output, dpi):
        paths = list(root.rglob('pullin_air_helium_implosion_amr_3d_mpi_history.csv'))
        if len(paths) != 1: raise ValueError('Pass a batch containing exactly one AMR Pullin run')
        folder = paths[0].parent; text = (folder/'run_parameters.txt').read_text()
        def get(pattern): return re.search(pattern, text)[1]
        degree = int(get(r'Degree\s*:\s*(\d+)')); n = degree+1
        roots = tuple(map(int, re.search(r'Base elements:\s*(\d+)x(\d+)x(\d+)', text).groups()))
        if len(set(roots)) != 1: raise ValueError('Expected cubic root grid')
        level = int(get(r'Extra levels\s*:\s*(\d+)')); k = roots[0]*2**level
        poly = Legendre.basis(degree); nodes = np.r_[-1., poly.deriv().roots(), 1.]
        half = float(get(r'Domain \[m\]\s*:\s*\[[-\d.eE+]+,\s*([\d.eE+-]+)'))
        molar = tuple(map(float, re.search(r'Molar air/He\s*:\s*([\d.eE+-]+)\s*/\s*([\d.eE+-]+)', text).groups()))
        angular = tuple(map(int, re.search(r'Angular grid\s*:\s*(\d+)x(\d+)', text).groups()))
        if 'subcells=0' not in text: raise ValueError('Native LGL output required; display-resampled fields are not accepted')
        m = dict(amr=True, roots=roots[0], max_level=level, k=k, degree=degree, n=n, nodes=nodes,
                 weights=2/(degree*(degree+1)*poly(nodes)**2), half=half, h=2*half/k,
                 radius=float(get(r'Bubble R \[m\]\s*:\s*([\d.eE+-]+)')),
                 nominal_impact=float(get(r'Impact time \[s\]:\s*([\d.eE+-]+)')),
                 ranks=int(get(r'MPI ranks\s*:\s*(\d+)')), polar=angular[0], azimuthal=angular[1],
                 air_R=8.31446261815324/(molar[0]*1e-3), helium_R=8.31446261815324/(molar[1]*1e-3),
                 contour='leaf-local DG polynomial', normalization='unit-power')
        h = base.read_csv(paths[0]); samples = base.read_csv(folder/'pullin_samples.csv')
        if np.any(np.diff(h.time) <= 0): raise ValueError('Non-increasing history time')
        if samples['index'].duplicated().any() or np.any(np.diff(samples.time) <= 0): raise ValueError('Duplicate sample/time')
        datasets = ET.parse(folder/'pullin.pvd').getroot().findall('.//DataSet')
        expected_vtk = {row.stem+'.pvtu':float(row.time) for row in samples.itertuples(index=False) if row.vtk_written}
        if len(datasets) != len(expected_vtk) or {d.get('file') for d in datasets} != set(expected_vtk):
            raise ValueError('PVD and sample manifest disagree')
        for dataset in datasets:
            if abs(float(dataset.get('timestep'))-expected_vtk[dataset.get('file')]) > 1e-15:
                raise ValueError('PVD timestamp mismatch')
        surfaces, rays, spectra = {}, {}, {}
        for row in samples.itertuples(index=False):
            if row.csv_written:
                s = base.read_csv(folder/(row.stem+'_interface.csv'))
                r = base.read_csv(folder/(row.stem+'_rays.csv'))
                if len(s) != m['polar']*m['azimuthal'] or r.ray.nunique() != 26: raise ValueError('Incomplete angular/ray CSV')
                if not np.allclose(s.time, row.time, atol=1e-15, rtol=0) or not np.allclose(r.time, row.time, atol=1e-15, rtol=0):
                    raise ValueError('CSV time mismatch')
                surfaces[row.index], rays[row.index] = s, r
            if row.spectrum_written: spectra[row.index] = base.read_csv(folder/(row.stem+'_spectrum.csv'))
        output.mkdir(parents=True, exist_ok=True)
        run = cls(folder, output, m, h, samples, surfaces, rays, spectra, dpi)
        for i, s in surfaces.items():
            valid = (s.valid == 1) & (s.radius > 0)
            hist = base.history_row(run, samples.loc[samples['index'] == i, 'time'].iloc[0])
            mean = np.average(s.radius[valid], weights=s.weight[valid])
            rms = np.sqrt(np.average((s.radius[valid]-mean)**2, weights=s.weight[valid]))
            if max(abs(mean-hist.interface_mean_radius), abs(rms-hist.interface_rms)) > 1e-12:
                raise ValueError('Angular data disagree with history')
        return run


def read_shard(path, m, field_names=None):
    data = path.read_bytes(); marker = data.find(b'<AppendedData')
    if marker >= 0:
        start = data.index(b'_', data.index(b'>', marker))+1
        root = ET.fromstring(data[:marker]+b'</VTKFile>')
    else:
        start = None; root = ET.fromstring(data)
    if root.get('compressor'): raise ValueError('Compressed VTU needs an explicit supported decoder')
    piece = root.find('.//Piece'); order = root.get('byte_order', 'LittleEndian'); header = root.get('header_type', 'UInt32')
    def array(node):
        if node is None: raise ValueError(f'Missing VTU array: {path}')
        return read_data_array(node, path, data, start, order, header)
    time = float(array(root.find(".//FieldData/DataArray[@Name='TimeValue']"))[0])
    revision = int(array(root.find(".//FieldData/DataArray[@Name='mesh_revision']"))[0])
    n, d = m['n'], m['degree']; points = array(piece.find('./Points/DataArray')).reshape(-1, n, n, n, 3)
    count = len(points)
    if int(piece.get('NumberOfPoints')) != count*n**3 or int(piece.get('NumberOfCells')) != count*d**3:
        raise ValueError('Unexpected native LGL cell layout')
    fields = {q:array(piece.find(f"./PointData/DataArray[@Name='{q}']")).reshape(count, n, n, n)
              for q in (FIELDS if field_names is None else field_names)}
    ids = {}
    for q in ['root_id','morton_path','level','owner_rank','local_element_id']:
        value = array(piece.find(f"./CellData/DataArray[@Name='{q}']")).reshape(count, d**3)
        if not np.all(value == value[:, :1]): raise ValueError('Inconsistent repeated leaf ID')
        ids[q] = value[:, 0].astype(np.int64)
    rank = int(re.search(r'_rank(\d+)\.vtu$', path.name)[1])
    if not np.all(ids['owner_rank'] == rank): raise ValueError('VTU rank/owner mismatch')
    if not np.array_equal(ids['local_element_id'], np.arange(count)): raise ValueError('Invalid local leaf ordering')
    connectivity = array(piece.find("./Cells/DataArray[@Name='connectivity']")).reshape(-1,8)
    expected = []
    for z in range(d):
        for y in range(d):
            for x in range(d): expected.append([(z+dz)*n*n+(y+dy)*n+x+dx for dx,dy,dz in cut.CORNERS])
    expected = (np.asarray(expected)[None]+np.arange(count)[:,None,None]*n**3).reshape(-1,8)
    if not np.array_equal(connectivity, expected): raise ValueError('VTU connectivity is not native adjacent-LGL subcells')
    if not np.array_equal(array(piece.find("./Cells/DataArray[@Name='offsets']")), 8*np.arange(1,count*d**3+1)):
        raise ValueError('Invalid VTU offsets')
    if not np.all(array(piece.find("./Cells/DataArray[@Name='types']")) == 12): raise ValueError('Expected hexahedral display cells')
    return points, fields, ids, time, revision


def leaf_geometry(coords, ids, m):
    level = ids['level']; root = ids['root_id']; path = ids['morton_path']
    root_shape = np.asarray(m.get('root_shape',(m['roots'],)*3),dtype=int)
    origin = np.asarray(m.get('origin',(-m.get('half',0.),)*3),dtype=float)
    root_width = m['root_width'] if 'root_width' in m else 2*m['half']/m['roots']
    if np.any((level < 0) | (level > m['max_level'])) or np.any((root < 0) | (root >= np.prod(root_shape))):
        raise ValueError('Out-of-range octree identity')
    if np.any((path < 0) | (path >= (1 << (3*level)))): raise ValueError('Out-of-range Morton path')
    roots = np.column_stack([root % root_shape[0], root//root_shape[0] % root_shape[1], root//(root_shape[0]*root_shape[1])])
    offset = np.zeros_like(roots)
    for bit in range(m['max_level']):
        for axis in range(3): offset[:,axis] += ((path >> (3*bit+axis)) & 1)*(1 << bit)
    width = root_width/(2.**level)
    lower = origin+root_width*(roots+offset/(2.**level[:,None]))
    n = m['n']
    for axis in range(3):
        shape = [len(coords),1,1,1]; shape[3-axis] = n
        expected = lower[:,axis,None]+width[:,None]*(m['nodes']+1)/2
        if not np.allclose(coords[...,axis], expected.reshape(shape), atol=2e-13, rtol=0):
            raise ValueError('Stable ID, coordinates and LGL nodes disagree')
    fine_lower = np.rint((lower-origin)/m['h']).astype(int)
    return lower, width, fine_lower


def extract_surface(coords, phi, mask):
    n = phi.shape[-1]
    selected = mask & (phi.min(axis=(1,2,3)) < 0) & (phi.max(axis=(1,2,3)) >= 0)
    x, f = coords[selected], phi[selected]
    if not len(x): return np.empty((0,3,3))
    vertices = np.stack([x[:,dz:dz+n-1,dy:dy+n-1,dx:dx+n-1] for dx,dy,dz in cut.CORNERS], axis=-2)
    values = np.stack([f[:,dz:dz+n-1,dy:dy+n-1,dx:dx+n-1] for dx,dy,dz in cut.CORNERS], axis=-1)
    active = (values.min(axis=-1) < 0) & (values.max(axis=-1) >= 0)
    result = []
    for x,f in zip(vertices[active],values[active]):
        for tet in cut.TETS: result.extend(cut.tetra_surface(x[list(tet)],f[list(tet)]))
    return np.asarray(result).reshape(-1,3,3)*1e3


def collect_rays(coords, fields, lower, width, m, rays):
    for index, (_, _, direction) in enumerate(base.DIRECTIONS):
        d = np.asarray(direction); begin = np.zeros(len(coords)); end = np.full(len(coords),m['half']); valid = np.ones(len(coords),bool)
        for axis in range(3):
            if abs(d[axis]) < 1e-14:
                # Positive half-open owner at rays lying on a leaf face.
                valid &= (lower[:,axis] <= 1e-13) & (lower[:,axis]+width > 1e-13)
            else:
                a, b = lower[:,axis]/d[axis], (lower[:,axis]+width)/d[axis]
                begin = np.maximum(begin,np.minimum(a,b)); end = np.minimum(end,np.maximum(a,b))
        valid &= end > begin+1e-12
        for e in np.flatnonzero(valid):
            radius = list(np.linspace(begin[e],end[e],9))
            for axis in range(3):
                if abs(d[axis]) > 1e-14:
                    r = (lower[e,axis]+width[e]*(m['nodes']+1)/2)/d[axis]
                    radius.extend(r[(r > begin[e]+1e-13)&(r < end[e]-1e-13)])
            radius = np.unique(radius); xi = 2*(radius[:,None]*d-lower[e])/width[e]-1
            basis = [base.linear_basis(m['nodes'],np.clip(xi[:,a],-1,1)) for a in range(3)]
            tensor = np.einsum('ri,rj,rk->rkji',*basis)
            values = {q:np.einsum('rkji,kji->r',tensor,fields[q][e]) for q,_,_ in base.RADIAL if q != 'radial_velocity'}
            values['radial_velocity'] = sum(d[a]*np.einsum('rkji,kji->r',tensor,fields['velocity_'+q][e]) for a,q in enumerate('xyz'))
            rays[index].append((radius,values))


def make_plane(coords, values, widths, levels, m, a, b, omega, sign):
    n = m['n']; triangles = []
    for y in range(n-1):
        for x in range(n-1):
            i = y*n+x; triangles.extend([[i,i+1,i+n],[i+1,i+n+1,i+n]])
    coords = np.concatenate(coords); widths = np.concatenate(widths); levels = np.concatenate(levels)
    xy = coords.reshape(-1,2)*1e3
    tri = (np.asarray(triangles)[None]+np.arange(len(coords))[:,None,None]*n*n).reshape(-1,3)
    vals = {q:np.concatenate(values[q]).ravel() for q in FIELDS}
    vals['pressure_eos'] = vals['temperature']*(m['air_R']*vals['rho_air']+m['helium_R']*vals['rho_helium'])
    vals['omega_normal'] = sign*vals[omega]
    derivative = base.differentiation(m['nodes'])
    rho = vals['density'].reshape(-1,n,n)
    gx = np.einsum('ik,ejk->eji',derivative,rho)*2/widths[:,None,None]
    gy = np.einsum('jk,eki->eji',derivative,rho)*2/widths[:,None,None]
    vals['inplane_density_gradient'] = np.sqrt(gx*gx+gy*gy).ravel()
    vals['level'] = np.repeat(levels,n*n)
    area = np.sum(widths**2)
    if abs(area/(2*m['half'])**2-1) > 1e-12: raise ValueError('Centre plane is incomplete')
    edges = coords[:,[0,n-1,n*n-1,n*(n-1),0]]*1e3
    return dict(grid=mtri.Triangulation(xy[:,0],xy[:,1],triangles=tri),values=vals,labels=('xyz'[a],'xyz'[b]),
                mesh_edges=edges, leaf_widths=widths, leaf_levels=levels)


def read_snapshot(run, row):
    m = run.meta; n = m['n']; radius_mm = m['radius']*1.8e3
    pieces = ET.parse(run.folder/(row.stem+'.pvtu')).getroot().findall('.//Piece')
    if len(pieces) != m['ranks'] or len({p.get('Source') for p in pieces}) != len(pieces): raise ValueError('PVTU piece inventory mismatch')
    occupied = np.zeros((m['k'],)*3,dtype=np.uint8); identities = set(); level_counts = np.zeros(m['max_level']+1,dtype=int)
    extrema = {q:[np.inf,-np.inf] for q in FIELDS+['pressure_eos']}
    buffers = [dict(coords=[],widths=[],levels=[],fields={q:[] for q in FIELDS}) for _ in base.SLICES]
    wall = dict(coords=[],p=[]); floor = dict(coords=[],p=[])
    surfaces = [[],[],[]]; full_initial = []; rays = [[] for _ in base.DIRECTIONS]
    quad0 = np.einsum('i,j,k->kji',m['weights'],m['weights'],m['weights'])/8
    integral = np.zeros(6); core_volume = 0.; core_pressure = 0.; core_nodes = 0; consistency = 0.; composition_error = 0.; point_count = 0
    for entry in pieces:
        path = run.folder/entry.get('Source')
        c,f,ids,time,revision = read_shard(path,m)
        if abs(time-row.time) > 1e-15 or revision != row.mesh_revision: raise ValueError('VTU time/revision mismatch')
        lower,width,fine = leaf_geometry(c,ids,m)
        for e in range(len(c)):
            key = tuple(int(ids[q][e]) for q in ['root_id','morton_path','level'])
            if key in identities: raise ValueError('Duplicate owned leaf')
            identities.add(key); x,y,z = fine[e]; size = 2**(m['max_level']-int(ids['level'][e]))
            block = occupied[z:z+size,y:y+size,x:x+size]
            if block.size != size**3 or np.any(block): raise ValueError('Overlapping/out-of-domain leaves')
            block[...] = 1
        level_counts += np.bincount(ids['level'],minlength=len(level_counts)); point_count += len(c)*n**3
        for q in FIELDS:
            if not np.isfinite(f[q]).all(): raise ValueError(f'Non-finite {q}')
            if len(c):
                extrema[q][0] = min(extrema[q][0],float(f[q].min())); extrema[q][1] = max(extrema[q][1],float(f[q].max()))
        if not len(c): continue
        if any(f[q].min() <= 0 for q in ['density','pressure','temperature','theta']): raise ValueError('Nonpositive state')
        rho = f['density']; total = f['rho_air']+f['rho_helium']
        composition_error = max(composition_error,float(np.max(abs(total/rho-1))),float(np.max(abs(f['Y_He']-f['rho_helium']/total))))
        eos = f['temperature']*(m['air_R']*f['rho_air']+m['helium_R']*f['rho_helium'])
        extrema['pressure_eos'][0] = min(extrema['pressure_eos'][0],float(eos.min())); extrema['pressure_eos'][1] = max(extrema['pressure_eos'][1],float(eos.max()))
        consistency = max(consistency,float(np.max(abs(eos/f['pressure']-1-f['closure_relative']))))
        quad = quad0[None]*width[:,None,None,None]**3
        energy = f['pressure']*f['theta']+.5*rho*sum(f['velocity_'+q]**2 for q in 'xyz')
        conserved = [rho*f['velocity_'+q] for q in 'xyz']+[energy,f['rho_air'],f['rho_helium']]
        integral += [float(np.sum(q*quad)) for q in conserved]
        core = np.sum(c*c,axis=-1) <= (m['radius']/4)**2
        core_volume += float(np.sum(core*quad)); core_pressure += float(np.sum(core*quad*f['pressure'])); core_nodes += int(core.sum())
        for buf,(normal,a,b,label,omega,sign) in zip(buffers,base.SLICES):
            mask = abs(lower[:,normal]) < 1e-12
            select = [mask,slice(None),slice(None),slice(None)]; select[3-normal] = 0; select = tuple(select)
            buf['coords'].append(c[select][...,[a,b]].reshape(-1,n*n,2).copy())
            buf['widths'].append(width[mask]); buf['levels'].append(ids['level'][mask])
            for q in FIELDS: buf['fields'][q].append(f[q][select].reshape(-1,n*n).copy())
        for buf,normal,positive in [(wall,1,False),(floor,2,True)]:
            mask = abs(lower[:,normal]+(0 if positive else width)) < 1e-12
            select = [mask,slice(None),slice(None),slice(None)]; select[3-normal] = 0 if positive else -1; select = tuple(select)
            buf['coords'].append(c[select].reshape(-1,n*n,3).copy()); buf['p'].append(f['pressure'][select].reshape(-1,n*n).copy())
        octant = (lower[:,0] >= -1e-12)&(lower[:,1]+width <= 1e-12)&(lower[:,2] >= -1e-12)
        for j,q in enumerate(multi.LEVELS):
            phi = multi.fraction_field(f['rho_air'],f['rho_helium'],q)
            surfaces[j].append(extract_surface(c,phi,octant))
            if row.index == 0 and q == .5: full_initial.append(extract_surface(c,phi,np.ones(len(c),bool)))
        collect_rays(c,f,lower,width,m,rays)
    if not np.all(occupied == 1) or len(identities) != row.leaf_elements: raise ValueError('Missing leaf coverage/count')
    hist = base.history_row(run,row.time)
    if int(hist.leaf_elements) != len(identities): raise ValueError('History leaf count mismatch')
    for level,count in enumerate(level_counts):
        if count != hist[f'leaves_level_{level}']: raise ValueError('History level count mismatch')
    reference = hist[['integral_momentum_'+q for q in 'xyz']+['integral_energy','integral_mass_air','integral_mass_helium']].to_numpy(dtype=float)
    relative = integral[3:]/reference[3:]-1
    if np.max(abs(relative)) > 1e-9 or np.max(abs(integral[:3]-reference[:3])) > 1e-12: raise ValueError('Leaf quadrature differs from history')
    core_mean = core_pressure/core_volume
    if max(abs(core_mean/hist.core_pressure_mean-1),abs(core_volume/hist.core_quadrature_volume-1)) > 1e-9: raise ValueError('Core quadrature mismatch')
    if consistency > 1e-9 or composition_error > 1e-10: raise ValueError('Thermodynamic/composition consistency failed')
    for q in base.FIELDS:
        if not np.allclose(extrema[q],[hist[q+'_min'],hist[q+'_max']],rtol=1e-9,atol=1e-10): raise ValueError('Nodal bounds differ from history: '+q)
    planes = {label:make_plane(buf['coords'],buf['fields'],buf['widths'],buf['levels'],m,a,b,omega,sign)
              for buf,(_,a,b,label,omega,sign) in zip(buffers,base.SLICES)}
    for curves in rays:
        curves.sort(key=lambda pair:pair[0][0]); ends = np.array([[r[0],r[-1]] for r,_ in curves])
        if not len(curves) or abs(ends[0,0]) > 1e-12 or abs(ends[-1,1]-m['half']) > 1e-12 or np.max(abs(ends[1:,0]-ends[:-1,1]),initial=0) > 1e-12:
            raise ValueError('Native ray coverage has gaps/overlap')
    w,wp = cut.pressure_disk(np.concatenate(wall['coords']),np.concatenate(wall['p']),n,radius_mm,True)
    fl,fp = cut.pressure_disk(np.concatenate(floor['coords']),np.concatenate(floor['p']),n,radius_mm,False)
    surfaces = [np.concatenate(s) for s in surfaces]
    report = dict(index=int(row.index),time_us=float(row.time*1e6),mesh_revision=int(row.mesh_revision),mpi_pieces=len(pieces),
                  dg_elements=len(identities),independent_lgl_points=point_count,leaves_per_level=level_counts.tolist(),
                  full_octree_cover=True,stable_leaf_ids_unique=True,connectivity_valid=True,
                  integral_energy_air_helium_relative_disagreements=relative.tolist(),momentum_absolute_disagreements=(integral[:3]-reference[:3]).tolist(),
                  core_pressure_relative_disagreement=float(core_mean/hist.core_pressure_mean-1),core_quadrature_volume=core_volume,core_independent_nodes=core_nodes,
                  pressure_closure_consistency_max=consistency,composition_consistency_max=composition_error,global_field_extrema=extrema)
    old = dict(index=int(row.index),time=float(row.time),vertices=np.concatenate([w,fl,surfaces[1]]),
               pressure=np.concatenate([wp,fp,np.zeros((len(surfaces[1]),3))]),plane_count=len(w)+len(fl),surface_count=len(surfaces[1]),report=report)
    run.validation.append(report)
    print(f'Validated {row.stem}: {len(identities)} leaves, levels {level_counts.tolist()}, integral error {max(abs(relative)):.3g}',flush=True)
    return dict(index=int(row.index),time=float(row.time),planes=planes,rays=rays,report=report,
                cutaway=old,surfaces=surfaces,full_initial=np.concatenate(full_initial) if full_initial else None)


def plot_amr(run, snapshots):
    h = run.h; t = h.time*1e6; a = base.read_csv(run.folder/'amr_history.csv'); ta = a.time*1e6
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    axes[0,0].plot(t,h.leaf_elements,label='Actual leaves'); axes[0,0].axhline(run.meta['k']**3,ls='--',color='.5',label='Uniform finest grid')
    axes[0,0].set_ylabel('Leaf elements'); axes[0,1].plot(t,h.dofs); axes[0,1].set_ylabel('7 (N+1)³ × leaves')
    for level in range(run.meta['max_level']+1): axes[1,0].step(t,h[f'leaves_level_{level}'],where='post',label=f'Level {level}')
    axes[1,0].set_ylabel('Leaves per level')
    for q in ['h_min','h_max']: axes[1,1].step(t,h[q]*1e3,where='post',label=q)
    axes[1,1].set_ylabel('Leaf edge length [mm]'); base.time_axes(axes,run); base.legends(axes)
    fig.suptitle('Adaptive mesh size and resolution'); base.save(fig,run,'24_amr_mesh_history','Finest-equivalent grid is a size reference; cell-count reduction is not a measured speedup.')
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for q in ['refined_parents','coarsened_parents','balance_refined_parents']: axes[0,0].plot(ta,a[q],'.-',label=q)
    axes[0,0].set_ylabel('Parents processed / event'); axes[0,1].plot(ta,a.migrated_cells,'.-'); axes[0,1].set_ylabel('Migrated leaves / event')
    axes[1,0].plot(ta,a.minimum_scaling,'.-',label='Minimum transfer scaling'); axes[1,0].set_ylabel('Scaling factor')
    axes[1,1].plot(ta,a.eta_max,'.-',label='eta max'); axes[1,1].plot(ta,a.characteristic_travel,'.-',label='Characteristic travel')
    axes[1,1].set_ylabel('AMR diagnostics'); base.time_axes(axes,run); base.legends(axes)
    fig.suptitle('Accepted-step mesh events'); base.save(fig,run,'25_amr_events','An AMR check can leave the mesh unchanged. eta is an adaptation indicator, distinct from HG alpha.')
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    energy0 = h.integral_energy.iloc[0]; air0 = h.integral_mass_air.iloc[0]; he0 = h.integral_mass_helium.iloc[0]
    axes[0,0].plot(ta,a.transfer_change_q3/energy0,'.-'); axes[0,0].set_ylabel('Transfer ΔE / initial E')
    axes[0,1].plot(ta,a.transfer_change_q4/air0,'.-',label='Air'); axes[0,1].plot(ta,a.transfer_change_q5/he0,'.-',label='He'); axes[0,1].set_ylabel('Transfer Δmass / initial mass')
    axes[1,0].plot(t,h.cumulative_budget_error_energy/energy0,label='Energy')
    for q,q0 in [('air',air0),('helium',he0)]: axes[1,0].plot(t,h['cumulative_budget_error_mass_'+q]/q0,label=q)
    axes[1,0].set_ylabel('Relative cumulative flux budget')
    theta0 = float(base.read_csv(run.folder/'initialization_audit.csv').set_index('quantity').value['nodal_integral_theta'])
    axes[1,1].plot(ta,a.transfer_change_q6/theta0,'.-'); axes[1,1].set_ylabel('Transfer Δ∫θ / initial ∫θ')
    base.time_axes(axes,run); base.legends(axes); fig.suptitle('AMR transfer checks and accepted SSPRK3 flux budgets')
    base.save(fig,run,'26_amr_transfer_budgets','Transfer changes are per-event signed differences; cumulative budgets include accepted stage boundary fluxes. θ is not one of the six physical conserved budgets.')
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for q in ['dt_hyperbolic','dt_parabolic','dt_accepted']: axes[0,0].plot(t,h[q]*1e9,label=q)
    axes[0,0].set(ylabel='Time step [ns]',yscale='log'); axes[0,1].plot(t,h.rejected_attempts); axes[0,1].set_ylabel('Rejected attempts (cumulative)')
    for q in ['advance_wall_time','amr_wall_time','output_wall_time']: axes[1,0].plot(t,h[q],label=q)
    axes[1,0].set_ylabel('Reported wall time [s]')
    timing = base.read_csv(run.folder/'timing_summary.csv').iloc[0]
    names = ['initialization_seconds','advance_seconds','amr_seconds','output_seconds']; axes[1,1].bar(range(4),[timing[q] for q in names]); axes[1,1].set_xticks(range(4),['Init','Advance','AMR','Output']); axes[1,1].set_ylabel('Final rank-max timings [s]')
    base.time_axes(axes.flat[:3],run); base.legends(axes); fig.suptitle('Time-step restrictions and recorded cost')
    base.save(fig,run,'27_amr_timestep_cost','Rank-max timing columns need not add exactly. No uniform-grid speedup is inferred.')
    fig,axes = plt.subplots(2,3,figsize=(14,9)); cmap = plt.get_cmap('viridis',run.meta['max_level']+1)
    norm = BoundaryNorm(np.arange(-.5,run.meta['max_level']+1.5),cmap.N)
    for ax,s in zip(axes.flat,snapshots):
        p = s['planes']['xy']; artist = base.draw_plane(ax,run,p,'level',norm,cmap)
        ax.add_collection(LineCollection(p['mesh_edges'],colors='.15',linewidths=.25,alpha=.6)); ax.set_title(f"{s['time']*1e6:g} μs · {s['report']['dg_elements']} leaves")
    axes.flat[-1].axis('off'); fig.colorbar(artist,cax=axes.flat[-1].inset_axes([.15,.2,.1,.6]),ticks=range(run.meta['max_level']+1),label='Octree level')
    fig.suptitle('Actual xy centre-plane AMR leaves · cyan YHe=0.5'); base.save(fig,run,'28_amr_mesh_evolution','Actual leaf boundaries, not a uniform-grid overlay. Positive normal trace; no data averaging.')
    final = snapshots[-1]; fig,axes = plt.subplots(2,3,figsize=(14,9))
    for ax,q in zip(axes.flat,['eta_material','eta_pressure','eta_compression','eta_vorticity','eta_hg','eta_buffered']):
        p = final['planes']['xy']; v = p['values'][q]
        artist = base.draw_plane(ax,run,p,q,Normalize(0,max(float(v.max()),1e-12)),'magma'); ax.set_title(q)
        fig.colorbar(artist,ax=ax,shrink=.76)
    fig.suptitle('Final adaptation indicators · xy plane'); base.save(fig,run,'29_amr_indicators','Each panel has its own colour range. Indicators are not fluxes or HG blending coefficients.')


def render_surfaces(run, snapshots, args):
    output = run.output/'pressure_cutaway_three_levels'; output.mkdir(exist_ok=True)
    limits = [min(s['report']['global_field_extrema']['pressure'][0] for s in snapshots),max(s['report']['global_field_extrema']['pressure'][1] for s in snapshots)]
    images = {'shared':[],'local':[]}; ranges = {'shared':[],'local':[]}; frames = []; metrics = []
    for j,s in enumerate(snapshots):
        frame = multi.assemble(s['cutaway'],s['surfaces'])
        buffers = cut.rasterize(frame,run.meta['radius']*1.8e3,args.pixels,args.camera,args.roll)
        for scale in images:
            norm = limits if scale == 'shared' else s['report']['global_field_extrema']['pressure']
            image = cut.colour_image(buffers,norm); images[scale].append(image); ranges[scale].append(norm)
            multi.save_frame(image,frame,norm,scale,output,args,'native')
        frames.append(frame)
        if j in [0,len(snapshots)-1]: multi.save_separate(s['cutaway'],s['surfaces'],None,s['report']['global_field_extrema']['pressure'],output,args,'native',run.meta['radius']*1.8e3)
        topology = [dict(Y_He=q,**normals.topology_and_normals(surface)[0]) for q,surface in zip(multi.LEVELS,s['surfaces'])]
        metrics.append(dict(time_us=s['time']*1e6,levels=topology))
    for scale in images: multi.save_montage(images[scale],frames,ranges[scale],scale,output,args,'native')
    (output/'render_summary.json').write_text(json.dumps(dict(source=str(run.folder),pressure_shared_range_Pa=limits,
        surfaces='Native independent AMR leaf traces, six linear tetrahedra per adjacent LGL subcell; no averaging or geometric smoothing',
        colours='Cyan YHe=.75, green .50, red .25; pressure colour bars apply only to sections',metrics=metrics),indent=2)+'\n')
    (output/'README.md').write_text('三层质量分数等值面与两张正交压力切面。青/绿/红分别为YHe=0.75/0.50/0.25。\n原始AMR叶单元独立提取；没有对粗细面或DG迹平均、几何平滑、填缝或放大扰动。可见开边、条纹包含DG迹和显示离散的影响，不能直接认定为物理裂隙。\nshared共用压力色标；local逐帧色标。外侧红面遮住内部绿/青面是正常遮挡；separate图逐层显示。\n')


def render_initial(run, first, args):
    output = run.output/'initial_sphere'; output.mkdir(exist_ok=True)
    theory = base.read_csv(run.folder/'initial_interface_surface.csv')
    meshes = [sphere.prescribed_mesh(theory),sphere.prescribed_mesh(run.surfaces[0]),first['full_initial']]
    images = []; metrics = []
    for vertices,title in zip(meshes,['Prescribed angular geometry','Solver DG-root angular geometry','Saved AMR volume: native subcell contour']):
        topology,light_normals = normals.topology_and_normals(vertices)
        two_sided = title.startswith('Saved AMR')
        images.append(sphere.rasterize(vertices,light_normals,args.pixels,1,args.camera,args.roll,run.meta['radius']*1e3,two_sided=two_sided))
        metrics.append(dict(label=title,two_sided_shading=two_sided,**topology))
    for image,name,title in zip(images,['prescribed','solver_dg_contour','native_volume'],[m['label'] for m in metrics]):
        sphere.save_clean(image,output/f'pullin_amr_initial_sphere_{name}.png',title+'; no geometry smoothing',args.dpi)
    fig,axes = plt.subplots(1,3,figsize=(16,6.4)); fig.subplots_adjust(left=.01,right=.99,top=.80,bottom=.15,wspace=.01)
    for ax,image,m in zip(axes,images,metrics): ax.imshow(image); ax.axis('off'); ax.set_title(m['label'],fontsize=10)
    fig.suptitle('Initial material interface · t=0 μs · AMR',fontsize=18,y=.96)
    fig.text(.5,.895,'Same physical scale, camera and lighting · green: YHe=0.5',ha='center',fontsize=11)
    fig.text(.5,.06,'Angular root meshes omit multiple crossings. Native volume: two-sided shading, independent DG seams; no vertex movement.',ha='center',fontsize=9)
    fig.savefig(output/'pullin_amr_initial_sphere_comparison.png',dpi=args.dpi,facecolor='white'); plt.close(fig)
    (output/'render_summary.json').write_text(json.dumps(metrics,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('run',type=Path)
    parser.add_argument('--output-dir',type=Path); parser.add_argument('--dpi',type=int,default=180)
    parser.add_argument('--pixels',type=int,default=1100); parser.add_argument('--camera',type=float,nargs=3,default=[-1.6,-2.8,1.8]); parser.add_argument('--roll',type=float,default=-5)
    parser.add_argument('--skip-diagnostics',action='store_true'); parser.add_argument('--skip-3d',action='store_true')
    args = parser.parse_args(); base.configure_plot_style()
    output = args.output_dir or args.run/'plots'; run = Run.load(args.run,output,args.dpi)
    print('Loaded AMR run:',len(run.h),'history rows,',len(run.samples),'CSV times',flush=True)
    if not args.skip_diagnostics:
        base.plot_histories(run); projection = base.plot_interfaces(run); base.plot_csv_rays(run)
        initial_audit.main([str(args.run),'--output-dir',str(output/'initial_audit')])
    else: projection = {}
    snapshots = [read_snapshot(run,row) for row in run.samples.itertuples(index=False) if row.vtk_written]
    spatial = {}
    if not args.skip_diagnostics:
        base.plot_native_rays(run,snapshots); spatial = base.plot_spatial(run,snapshots); plot_amr(run,snapshots)
    if not args.skip_3d:
        render_surfaces(run,snapshots,args); render_initial(run,snapshots[0],args)
    pngs = sorted(str(p.relative_to(output)) for p in output.rglob('*.png'))
    summary = dict(source=str(run.folder.resolve()),source_parameters=(run.folder/'run_parameters.txt').read_text(),
                   actual_vtk_times_us=[s['time']*1e6 for s in snapshots],projection=projection,spatial=spatial,validation=run.validation,
                   source_inventory=dict(vtu=run.meta['ranks']*len(snapshots),csv=len(list(run.folder.glob('*.csv')))),png_files=pngs,
                   mesh='Actual octree IDs, coverage, level counts and leaf-specific LGL quadrature verified',
                   surface='Independent DG leaf subcell contours; no continuous reconstruction across hanging faces',
                   original_data_modified=False,solver_executed=False)
    (output/'postprocess_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    command = [sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--output-dir',str(args.run.resolve()/'plots'),'--dpi',str(args.dpi),'--pixels',str(args.pixels)]
    (output/'plot_command.txt').write_text(shlex.join(command)+'\n')
    text = f'''# Pullin air–helium AMR MPI / {args.run.name}

仅对已保存流场作后处理，输出{len(pngs)}张PNG；没有运行CFD、修改数据或生成矢量图。

复用固定网格Pullin脚本的历史、角向/谱、径向和切面排版；新增自适应读取，按root_id/morton_path/level解码实际叶单元，逐帧核对覆盖、ID唯一性、{run.meta['ranks']}个MPI分片、层级计数、LGL节点/连通性、六分量体积分、中心求积和热力学闭合。没有把AMR叶编号当作固定网格编号。

- 三维快照仅有0、10、20、30、40 μs。历史在这些时刻之间仍有报告；最高温诊断时刻不等于存在该时刻VTK。没有插造缺失时刻。
- 最细等效{run.meta['k']}³、N={run.meta['degree']}；实际叶数随时间变化。h_min/h_max来自history，叶数/层级和eta图来自实际AMR数据。叶数减少不是测得的加速比。
- CSV剖面是守恒状态叶内凸三线性诊断后得到的原始量；按最细可能的八叉树面分段，可能多切开粗单元，但不跨真实叶面连线。原生VTK径向曲线分别保留每叶两端迹，对保存的原始量作叶内凸三线性显示，因此不要求和CSV完全重合。
- 切面取正法向迹；每个叶单元使用自身h计算密度梯度，跨叶不平均。数值纹影不包含面跳跃或光学沿程积分。所有切片和3D压力只用真实保存场。
- 三层曲面和正交压力切面在pressure_cutaway_three_levels。青/绿/红分别为氦质量分数0.75/0.50/0.25，颜色不代表曲面压力；shared压力色标跨帧统一，local逐帧变化。独立DG迹可能出现条纹或开边，没有用几何平滑或填缝隐藏，也没有将固定网格连续重构直接套到悬挂节点。
- initial_sphere对照理论初始几何、求解器DG射线最外根和保存AMR体场的线性子单元等值面；后二者算子不同，不能混称相同的DG多项式等值面。法向平均只用于光照，不移动顶点。
- 波前候选0/无有效射线断开；名义6.099 μs竖线只是无材料反馈背景Rs=R0，不是实际逐点接触时刻。背景不是含泡NS精确参考。
- 收支图区分瞬时RHS+净流出残差、接受SSPRK3阶段边界通量累计余额和每次AMR转移差。theta只作为转移诊断。计数包含重复阶段处理、拒绝尝试等，不是不同单元或独立物理事件数。
- 50.8 μm界面、l0=40扰动在本批最细尺寸下未必充分分辨；初场审计将prescribed、DG和trilinear分开显示。没有人为增加卷吸细节。

优先查看20_evolution_density/pressure/Y_He、28_amr_mesh_evolution、24_amr_mesh_history、26_amr_transfer_budgets、三维三层演化图和initial_sphere对照。复现命令见plot_command.txt，校验详情见postprocess_summary.json。脚本：{Path(__file__).resolve()}。
'''
    (output/'README.md').write_text(text)
    print('Completed:',output,'PNGs:',len(pngs),flush=True)


if __name__ == '__main__': main()
