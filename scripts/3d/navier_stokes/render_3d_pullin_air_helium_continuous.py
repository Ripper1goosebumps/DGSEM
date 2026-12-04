#!/usr/bin/env python3
"""Continuous-display reconstruction of saved Pullin partial densities.

Unifies shared LGL nodes using their physical quadrature weights, contours
the reconstructed densities, and smooths normals without moving vertices.
Raw pressure cuts and the original discontinuous rendering remain separate.
Only postprocessing: no CFD execution or alteration of saved solver states.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import xml.etree.ElementTree as ET

import render_3d_pullin_air_helium_cutaway as raw
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def tetra_weights(m):
    n = m['n']; widths = np.diff((m['nodes']+1)/2)*m['h']
    result = np.zeros((n,n,n))
    for k in range(n-1):
        for j in range(n-1):
            for i in range(n-1):
                volume = widths[k]*widths[j]*widths[i]
                for c,(dx,dy,dz) in enumerate(raw.CORNERS):
                    result[k+dz,j+dy,i+dx] += volume/(4 if c in (0,6) else 12)
    return result


def shared_axis(m):
    q = np.arange(m['k']*m['degree']+1)
    cell = np.minimum(q//m['degree'],m['k']-1)
    node = q-cell*m['degree']
    return -m['half']+m['h']*(cell+(m['nodes'][node]+1)/2)


def read_reconstructed_fields(run,row,*,return_partial_densities=False):
    """Optionally retain both species for multiple mass-fraction contours.

    The default return and reconstruction are unchanged. The optional branch
    returns (independent partial densities, shared partial densities, stats),
    in air/helium order, without allocating the unused difference field.
    """
    m=run.meta;n,k,d=m['n'],m['k'],m['degree'];g=k*d+1
    weighted=[np.zeros((g,g,g)),np.zeros((g,g,g))]
    original_phi=None if return_partial_densities else np.empty((k,k,k,n,n,n))
    original_partial=([np.empty((k,k,k,n,n,n)) for _ in range(2)]
                      if return_partial_densities else None)
    quad=np.einsum('i,j,k->kji',m['weights'],m['weights'],m['weights'])*m['h']**3/8
    linear_quad=tetra_weights(m)
    axis_weight=np.zeros(g)
    for e in range(k):axis_weight[e*d+np.arange(n)] += m['weights']*m['h']/2
    original_mass=np.zeros(2);original_linear_mass=np.zeros(2)
    seen=np.zeros(k**3,dtype=np.int8);minmax=[[np.inf,-np.inf],[np.inf,-np.inf]]
    pvtu=run.folder/(row.stem+'.pvtu')
    pieces=ET.parse(pvtu).getroot().findall('.//Piece')
    if len(pieces)!=m['ranks']:raise ValueError('MPI inventory mismatch')
    for entry in pieces:
        path=pvtu.with_name(entry.get('Source'))
        with path.open('rb') as stream:
            head=stream.read(16384);marker=head.index(b'<AppendedData');end=head.index(b'>',marker)
            base=head.index(b'_',end)+1
            root=ET.fromstring(head[:marker]+b'</VTKFile>');piece=root.find('.//Piece')
            if root.get('header_type')!='UInt64' or root.get('byte_order')!='LittleEndian' or root.get('compressor'):
                raise ValueError('Expected uncompressed raw UInt64 VTU')
            if abs(float(root.find('.//FieldData/DataArray').text)-row.time)>1e-15:raise ValueError('VTU time mismatch')
            def block(node,dtype):
                stream.seek(base+int(node.get('offset')))
                length=int.from_bytes(stream.read(8),'little');payload=stream.read(length)
                if len(payload)!=length:raise ValueError('Truncated VTU block')
                return np.frombuffer(payload,dtype=dtype)
            ids=block(piece.find("./CellData/DataArray[@Name='global_element_id']"),'<i8').reshape(-1,d**3)
            if not np.all(ids==ids[:,:1]):raise ValueError('Unexpected cell ownership')
            ids=ids[:,0];ex=ids%k;ey=(ids//k)%k;ez=ids//(k*k)
            np.add.at(seen,ids,1)
            points=block(piece.find('./Points/DataArray'),'<f8').reshape(-1,n,n,n,3)
            for axis,cell in enumerate([ex,ey,ez]):
                shape=[len(ids),1,1,1];shape[3-axis]=n
                expected=-m['half']+m['h']*(cell[:,None]+(m['nodes']+1)/2)
                if not np.allclose(points[...,axis],expected.reshape(shape),atol=1e-12,rtol=0):raise ValueError('LGL coordinates mismatch')
            values=[block(piece.find(f"./PointData/DataArray[@Name='{q}']"),'<f8').reshape(-1,n,n,n)
                    for q in ['rho_air','rho_helium']]
            gx=ex[:,None]*d+np.arange(n);gy=ey[:,None]*d+np.arange(n);gz=ez[:,None]*d+np.arange(n)
            global_ids=((gz[:,:,None,None]*g+gy[:,None,:,None])*g+gx[:,None,None,:]).ravel()
            for i,value in enumerate(values):
                if not np.isfinite(value).all() or value.min() < -1e-14:raise ValueError('Invalid partial density')
                np.add.at(weighted[i].ravel(),global_ids,(value*quad).ravel())
                original_mass[i]+=np.einsum('ekji,kji->',value,quad)
                original_linear_mass[i]+=np.einsum('ekji,kji->',value,linear_quad)
                minmax[i][0]=min(minmax[i][0],float(value.min()));minmax[i][1]=max(minmax[i][1],float(value.max()))
            if return_partial_densities:
                for i,value in enumerate(values):original_partial[i][ez,ey,ex]=value
            else:
                original_phi[ez,ey,ex]=values[1]-values[0]
    if not np.all(seen==1):raise ValueError('Missing or duplicate DG elements')
    reconstructed_mass=[];reconstructed_linear_mass=[]
    for i,value in enumerate(weighted):
        value/=axis_weight[:,None,None];value/=axis_weight[None,:,None];value/=axis_weight[None,None,:]
        reconstructed_mass.append(float(np.einsum('kji,k,j,i->',value,axis_weight,axis_weight,axis_weight,optimize=True)))
        mass=0.
        for z in range(n):
            for y in range(n):
                for x in range(n):
                    sample=value[np.ix_(np.arange(k)*d+z,np.arange(k)*d+y,np.arange(k)*d+x)]
                    mass+=linear_quad[z,y,x]*sample.sum()
        reconstructed_linear_mass.append(float(mass))
        if value.min()<minmax[i][0]-1e-12 or value.max()>minmax[i][1]+1e-12:raise ValueError('Averaging introduced a new density extremum')
    reconstructed_mass=np.array(reconstructed_mass)
    relative=reconstructed_mass/original_mass-1
    if np.max(abs(relative))>1e-11:raise ValueError('Shared-node LGL mass conservation failed')
    hist=raw.base.history_row(run,row.time)
    reference=hist[['integral_mass_air','integral_mass_helium']].to_numpy(dtype=float)
    if np.max(abs(original_mass/reference-1))>1e-9:raise ValueError('Raw LGL mass disagrees with history')
    stats=dict(original_LGL_mass_air_helium_kg=original_mass.tolist(),continuous_LGL_mass_air_helium_kg=reconstructed_mass.tolist(),
               LGL_mass_relative_change_due_to_reconstruction=relative.tolist(),
               original_LGL_mass_relative_disagreement_with_history=(original_mass/reference-1).tolist(),
               original_piecewise_tetra_mass_air_helium_kg=original_linear_mass.tolist(),
               continuous_piecewise_tetra_mass_air_helium_kg=reconstructed_linear_mass,
               density_global_bounds_original=minmax,
               density_global_bounds_continuous=[[float(v.min()),float(v.max())] for v in weighted],
               original_independent_nodes=k**3*n**3,shared_display_nodes=g**3)
    if return_partial_densities:return original_partial,weighted,stats
    phi=weighted[1]-weighted[0]
    return original_phi,phi,stats


def continuous_element_bounds(phi,m):
    k,n,d=m['k'],m['n'],m['degree']
    low=np.full((k,k,k),np.inf);high=np.full((k,k,k),-np.inf)
    for z in range(n):
        for y in range(n):
            for x in range(n):
                a=phi[np.ix_(np.arange(k)*d+z,np.arange(k)*d+y,np.arange(k)*d+x)]
                np.minimum(low,a,out=low);np.maximum(high,a,out=high)
    return low,high


def extract_continuous_surface(phi,low,high,m,octant=True):
    k,n,d=m['k'],m['n'],m['degree'];axis=shared_axis(m)
    ez,ey,ex=np.indices((k,k,k))
    mask=(low<0)&(high>=0)
    if octant:mask&=(ex>=k//2)&(ey<k//2)&(ez>=k//2)
    cells=np.column_stack([ex[mask],ey[mask],ez[mask]])
    result=[]
    for begin in range(0,len(cells),256):
        ids=cells[begin:begin+256]
        gx=ids[:,0,None]*d+np.arange(n);gy=ids[:,1,None]*d+np.arange(n);gz=ids[:,2,None]*d+np.arange(n)
        values=phi[gz[:,:,None,None],gy[:,None,:,None],gx[:,None,None,:]]
        coords=np.empty((*values.shape,3))
        coords[...,0]=axis[gx][:,None,None,:];coords[...,1]=axis[gy][:,None,:,None];coords[...,2]=axis[gz][:,:,None,None]
        vertices=np.stack([coords[:,dz:dz+n-1,dy:dy+n-1,dx:dx+n-1] for dx,dy,dz in raw.CORNERS],axis=-2)
        signs=np.stack([values[:,dz:dz+n-1,dy:dy+n-1,dx:dx+n-1] for dx,dy,dz in raw.CORNERS],axis=-1)
        active=(signs.min(axis=-1)<0)&(signs.max(axis=-1)>=0)
        for v,f in zip(vertices[active],signs[active]):
            for tet in raw.TETS:result.extend(raw.tetra_surface(v[list(tet)],f[list(tet)]))
    if not result:raise ValueError('No reconstructed material surface')
    return np.array(result)*1e3


def topology_and_normals(vertices,tolerance=1e-7):
    quantized=np.rint(vertices.reshape(-1,3)/tolerance).astype(np.int64)
    coords,inverse=np.unique(quantized,axis=0,return_inverse=True)
    faces=inverse.reshape(-1,3)
    edge=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]);edge.sort(axis=1)
    unique,count=np.unique(edge,axis=0,return_counts=True)
    opened=coords[unique[count==1]].astype(float)*tolerance
    cut=np.any(np.all(abs(opened)<5*tolerance,axis=1),axis=1)
    graph=coo_matrix((np.ones(len(unique)),(unique[:,0],unique[:,1])),shape=(len(coords),len(coords)))
    components=int(connected_components(graph,directed=False,return_labels=False))
    before=hashlib.sha256(vertices.tobytes()).hexdigest()
    normals=np.cross(vertices[:,1]-vertices[:,0],vertices[:,2]-vertices[:,0])
    shared=np.zeros((len(coords),3))
    for corner in range(3):np.add.at(shared,faces[:,corner],normals)
    shared/=np.maximum(np.linalg.norm(shared,axis=1,keepdims=True),1e-30)
    smooth=shared[faces]
    if before!=hashlib.sha256(vertices.tobytes()).hexdigest():raise ValueError('Normal smoothing moved geometry')
    return dict(triangles=len(vertices),shared_surface_vertices=len(coords),open_edges=int((count==1).sum()),
                intended_cut_edges=int(cut.sum()),internal_open_edges=int((~cut).sum()),
                nonmanifold_edges=int((count>2).sum()),connected_components=components,
                normal_smoothing_vertex_displacement_mm=0.),smooth


def make_ray_geometry(run):
    m=run.meta;k=m['k'];h=m['h'];half=m['half']
    table=pd.read_csv(run.folder/'pullin_0000_interface.csv',float_precision='round_trip')
    directions=table[['direction_x','direction_y','direction_z']].to_numpy()
    weights=table.weight.to_numpy();records=[]
    edges=-half+h*np.arange(1,k)
    tolerance=1e-13*h
    for ray,direction in enumerate(directions):
        cuts=[0.,half]
        for component in direction:
            if abs(component)>1e-14:
                values=edges/component;cuts.extend(values[(values>0)&(values<half)])
        cuts.sort();unique=[cuts[0]]
        for value in cuts[1:]:
            if value-unique[-1]>=tolerance:unique.append(value)
        for a,b in zip(unique[:-1],unique[1:]):
            logical=(.5*(a+b)*direction+half)/h
            logical=np.where(abs(logical-np.rint(logical))<128*np.finfo(float).eps*k,np.rint(logical),logical)
            cell=np.minimum(np.floor(logical).astype(int),k-1)
            code=int(cell[0]+k*(cell[1]+k*cell[2]))
            count=max(2,int(np.ceil((b-a)/(h/(4*m['degree']+4)))))
            records.append((ray,code,a,b,count))
    data=np.array(records,dtype=[('ray','i4'),('cell','i4'),('a','f8'),('b','f8'),('count','i4')])
    print(f'Prepared {len(data)} original-style ray segments for {len(directions)} angular directions',flush=True)
    return directions,weights,data


def sample_pair(original,continuous,cells,radii,directions,ray_ids,m):
    k,d,n=m['k'],m['degree'],m['n']
    cell=np.column_stack([cells%k,(cells//k)%k,cells//(k*k)])
    xyz=radii[:,None]*directions[ray_ids]
    logical=2*(xyz-(-m['half']+(cell+.5)*m['h']))/m['h']
    low=np.clip(np.searchsorted(m['nodes'],logical,side='right')-1,0,n-2)
    fraction=np.clip((logical-m['nodes'][low])/(m['nodes'][low+1]-m['nodes'][low]),0,1)
    raw_values=np.zeros(len(radii));new_values=np.zeros(len(radii))
    for bit in range(8):
        offset=np.array([(bit>>axis)&1 for axis in range(3)])
        node=low+offset
        weight=np.prod(np.where(offset,fraction,1-fraction),axis=1)
        raw_values+=weight*original[cell[:,2],cell[:,1],cell[:,0],node[:,2],node[:,1],node[:,0]]
        global_node=cell*d+node
        new_values+=weight*continuous[global_node[:,2],global_node[:,1],global_node[:,0]]
    return raw_values,new_values


def compare_radii(run,row,original,continuous,cmin,cmax,geometry):
    m=run.meta;directions,weights,segments=geometry;k=m['k']
    centre=-m['half']+(np.arange(k)+.5)*m['h']
    near=np.maximum(abs(centre)-m['h']/2,0);far=abs(centre)+m['h']/2
    rnear=np.sqrt(near[:,None,None]**2+near[None,:,None]**2+near[None,None,:]**2)
    rfar=np.sqrt(far[:,None,None]**2+far[None,:,None]**2+far[None,None,:]**2)
    negative=(original.min(axis=(3,4,5))<0)|(cmin<0)
    positive=(original.max(axis=(3,4,5))>=0)|(cmax>=0)
    lower=max(0.,float(rnear[negative].min())-1e-12)
    upper=min(m['half'],float(rfar[positive].max())+1e-12)
    selected=segments[(segments['b']>=lower)&(segments['a']<=upper)]
    radii=[np.zeros(len(directions)),np.zeros(len(directions))]
    for begin in range(0,len(selected),4096):
        s=selected[begin:begin+4096];counts=s['count']+1
        repeat=np.repeat(np.arange(len(s)),counts)
        starts=np.r_[0,np.cumsum(counts)[:-1]]
        j=np.arange(int(counts.sum()))-np.repeat(starts,counts)
        r=s['a'][repeat]+(s['b']-s['a'])[repeat]*j/s['count'][repeat]
        ray=s['ray'][repeat];cell=s['cell'][repeat]
        values=sample_pair(original,continuous,cell,r,directions,ray,m)
        same=repeat[:-1]==repeat[1:]
        for output,value in zip(radii,values):
            good=value>=0
            np.maximum.at(output,ray[good],r[good])
            crossing=same&(value[:-1]*value[1:]<0)
            idx=np.flatnonzero(crossing)
            roots=r[idx]+(r[idx+1]-r[idx])*value[idx]/(value[idx]-value[idx+1])
            np.maximum.at(output,ray[idx],roots)
    if any(np.any(r<=0) for r in radii):raise ValueError('An angular interface was lost during reconstruction')
    csv_radii=run.surfaces[int(row.index)].radius.to_numpy()
    def stats(r):
        mean=np.sum(weights*r)/weights.sum()
        return dict(mean_mm=float(mean*1e3),rms_mm=float(np.sqrt(np.sum(weights*(r-mean)**2)/weights.sum())*1e3))
    difference=radii[1]-radii[0]
    report=dict(source_csv=stats(csv_radii),original_same_sampler=stats(radii[0]),continuous_same_sampler=stats(radii[1]),
                solver_contour_method=m.get('contour','LGL-subcell trilinear'),
                comparison_note='Raw and continuous display use subcell trilinear sampling; their difference from a DG-polynomial solver contour also includes interpolation error.',
                original_sampler_vs_csv_max_difference_mm=float(abs(radii[0]-csv_radii).max()*1e3),
                anglewise_displacement_rms_mm=float(np.sqrt(np.sum(weights*difference**2)/weights.sum())*1e3),
                anglewise_displacement_max_mm=float(abs(difference).max()*1e3),
                valid_directions=len(directions),guaranteed_search_band_mm=[lower*1e3,upper*1e3])
    return radii,report


def reconstruct_frame(run,row,radius_mm,original,geometry,cache_dir):
    angular_hash=hashlib.sha256(geometry[0].tobytes()+geometry[1].tobytes()).hexdigest()
    identity=raw.fingerprint(run,row)+':continuous-LGL-v1:'+angular_hash
    path=cache_dir/(row.stem+'.npz') if cache_dir else None
    cached=False
    if path and path.exists():
        with np.load(path,allow_pickle=False) as a:
            if str(a['fingerprint'])==identity:
                surface=a['surface'];normals=a['normals'];radii=[a['raw_radii'],a['continuous_radii']]
                metrics=json.loads(str(a['metrics']));cached=True
    if not cached:
        original_phi,continuous_phi,mass=read_reconstructed_fields(run,row)
        cmin,cmax=continuous_element_bounds(continuous_phi,run.meta)
        surface=extract_continuous_surface(continuous_phi,cmin,cmax,run.meta)
        topology,normals=topology_and_normals(surface)
        native_surface=original['vertices'][original['plane_count']:]
        native_topology,_=topology_and_normals(native_surface)
        if topology['internal_open_edges'] or topology['nonmanifold_edges']:
            raise ValueError(f'Continuous interface still has internal seams: {topology}')
        radii,radius_report=compare_radii(run,row,original_phi,continuous_phi,cmin,cmax,geometry)
        metrics=dict(time_us=float(row.time*1e6),mass=mass,interface=radius_report,
                     original_topology=native_topology,continuous_topology=topology)
        if path:
            cache_dir.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,fingerprint=identity,surface=surface,normals=normals,
                                raw_radii=radii[0],continuous_radii=radii[1],metrics=json.dumps(metrics))
    else:print('Using continuous reconstruction cache:',row.stem,flush=True)
    count=original['plane_count']
    frame=dict(index=original['index'],time=original['time'],plane_count=count,surface_count=len(surface),
               vertices=np.concatenate([original['vertices'][:count],surface]),
               pressure=np.concatenate([original['pressure'][:count],np.zeros((len(surface),3))]),
               surface_normals=normals,continuous_reconstruction=True,report=original['report'])
    if not np.array_equal(frame['vertices'][:count],original['vertices'][:count]) or not np.array_equal(frame['pressure'][:count],original['pressure'][:count]):
        raise ValueError('Raw pressure cuts were changed')
    m=metrics['mass'];r=metrics['interface']
    print(f"Reconstructed {row.stem}: mass Δ={max(abs(x) for x in m['LGL_mass_relative_change_due_to_reconstruction']):.3g}; "
          f"internal seams {metrics['original_topology']['internal_open_edges']}→{metrics['continuous_topology']['internal_open_edges']}; "
          f"radius mean {r['original_same_sampler']['mean_mm']:.6f}→{r['continuous_same_sampler']['mean_mm']:.6f} mm",flush=True)
    return frame,metrics,radii


def save_figure(fig,output,name,note=''):
    if note:fig.text(.5,.015,note,ha='center',va='bottom',fontsize=8,color='.3')
    fig.tight_layout(rect=(0,.055 if note else 0,1,.94))
    fig.savefig(output/(name+'.png'),dpi=190,facecolor='white');plt.close(fig)
    print('Saved',name+'.png',flush=True)


def validation_plots(run,metrics,radii,output):
    t=np.array([m['time_us'] for m in metrics])
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for species,label in [(0,'Air'),(1,'Helium')]:
        change=np.array([m['mass']['LGL_mass_relative_change_due_to_reconstruction'][species] for m in metrics])
        linear=np.array([(m['mass']['continuous_piecewise_tetra_mass_air_helium_kg'][species]-m['mass']['original_piecewise_tetra_mass_air_helium_kg'][species])/
                         m['mass']['original_LGL_mass_air_helium_kg'][species]*100 for m in metrics])
        axes[0].plot(t,change,'o-',label=label)
        axes[1].plot(t,linear,'o-',label=label)
    axes[0].set_ylabel('(Continuous − raw) / raw mass\nOriginal LGL quadrature')
    axes[0].ticklabel_format(axis='y',style='sci',scilimits=(0,0),useOffset=False)
    axes[1].set_ylabel('Change of display-tetra integral\n/ raw DG LGL mass [%]')
    for ax in axes:ax.axhline(0,color='.5',lw=.6);ax.grid(alpha=.2);ax.legend();ax.set_xlabel('Time [μs]')
    fig.suptitle('Mass verification · distinguish DG quadrature and display interpolation')
    save_figure(fig,output,'validation_mass','Weighted trace unification preserves global LGL quadrature; piecewise-affine display integration uses a different basis.')

    fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
    contour_method=run.meta.get('contour','LGL-subcell trilinear')
    for key,label,style in [('source_csv',f'Solver CSV ({contour_method})','k--'),
                            ('original_same_sampler','Raw display field (trilinear sampler)','o-'),
                            ('continuous_same_sampler','Continuous display field (trilinear sampler)','s-')]:
        axes[0].plot(t,[m['interface'][key]['mean_mm'] for m in metrics],style,label=label)
        axes[1].plot(t,[m['interface'][key]['rms_mm'] for m in metrics],style,label=label)
    axes[0].set_ylabel('Weighted mean radius [mm]');axes[1].set_ylabel('Angular radius RMS [mm]')
    axes[2].plot(t,[m['interface']['anglewise_displacement_rms_mm'] for m in metrics],'o-',label='Weighted RMS of radius displacement')
    axes[2].plot(t,[m['interface']['anglewise_displacement_max_mm'] for m in metrics],'s-',label='Maximum absolute radius displacement')
    axes[2].set_ylabel('Continuous − raw comparison [mm]')
    for ax in axes:ax.set_xlabel('Time [μs]');ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Interface radius comparison · distinguish solver contours and display sampling')
    save_figure(fig,output,'validation_interface_radii',f'Source CSV: {contour_method}. Raw/continuous display fields use the same trilinear sampler and angular directions; no equality of operators is assumed.')

    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for key,label,style in [('original_topology','Raw independent traces','o-'),('continuous_topology','Continuous display field','s-')]:
        axes[0].plot(t,[m[key]['internal_open_edges'] for m in metrics],style,label=label)
        axes[1].plot(t,[m[key]['connected_components'] for m in metrics],style,label=label)
    axes[0].set_ylabel('Internal open triangle edges');axes[1].set(ylabel='Connected surface components',yscale='log')
    for ax in axes:ax.set_xlabel('Time [μs]');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('Interface continuity verification · intentional cut edges excluded')
    save_figure(fig,output,'validation_seams','Topology measured on the retained octant. Vertex positions are unchanged by normal averaging.')

    span=max(float(abs(new-old).max())*1e3 for old,new in radii)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,m,(old,new) in zip(axes.flat,metrics,radii):
        index=int(run.samples.loc[(run.samples.time*1e6-m['time_us']).abs().idxmin(),'index'])
        artist=raw.base.angular_plot(ax,run,run.surfaces[index],(new-old)*1e3,f"{m['time_us']:g} μs",Normalize(-span,span))
    ax=axes.flat[-1];ax.axis('off')
    fig.colorbar(artist,cax=ax.inset_axes([.12,.2,.1,.65]),label='Continuous − raw radius [mm]')
    fig.suptitle('Angular distribution of reconstruction-induced interface displacement')
    save_figure(fig,output,'validation_radius_displacement_maps','Display reconstruction shifts are measured rather than hidden; these are not physical time increments.')


def comparison_figure(original,continuous,limits,render_args,output):
    radius,pixels,camera,roll=render_args
    original_buffers=raw.rasterize(original,radius,pixels,camera,roll)
    flat={k:v for k,v in continuous.items() if k!='surface_normals'}
    flat_buffers=raw.rasterize(flat,radius,pixels,camera,roll)
    smooth_buffers=raw.rasterize(continuous,radius,pixels,camera,roll)
    masks=original_buffers[1]|flat_buffers[1]
    y,x=np.where(masks);a=max(0,int(x.min())-30);b=min(pixels,int(x.max())+31)
    c=max(0,int(y.min())-30);d=min(pixels,int(y.max())+31)
    fig,axes=plt.subplots(1,3,figsize=(15,7.8))
    for ax,buffers,title in zip(axes,[original_buffers,flat_buffers,smooth_buffers],
                              ['Original DG traces\nFlat triangle normals','Continuous reconstruction\nFlat triangle normals','Continuous reconstruction\nSmooth normals; same vertices']):
        ax.imshow(raw.colour_image(buffers,limits)[c:d,a:b],interpolation='nearest');ax.axis('off');ax.set_title(title,fontsize=11)
    fig.suptitle(f"{original['time']*1e6:g} μs · same camera and original pressure sections",fontsize=14)
    save_figure(fig,output,'comparison_native_continuous_normals','Left→middle changes the displayed density reconstruction. Middle→right changes only normals and lighting, not geometry.')


def metric_table(metrics):
    result=[]
    for m in metrics:
        q=m['interface'];a=q['original_same_sampler'];b=q['continuous_same_sampler'];mass=m['mass']
        result.append(dict(time_us=m['time_us'],helium_mass_LGL_raw_kg=mass['original_LGL_mass_air_helium_kg'][1],
                           helium_mass_LGL_continuous_kg=mass['continuous_LGL_mass_air_helium_kg'][1],
                           helium_mass_LGL_relative_change=mass['LGL_mass_relative_change_due_to_reconstruction'][1],
                           helium_mass_display_tetra_raw_kg=mass['original_piecewise_tetra_mass_air_helium_kg'][1],
                           helium_mass_display_tetra_continuous_kg=mass['continuous_piecewise_tetra_mass_air_helium_kg'][1],
                           mean_radius_raw_mm=a['mean_mm'],mean_radius_continuous_mm=b['mean_mm'],
                           mean_radius_change_mm=b['mean_mm']-a['mean_mm'],radius_rms_raw_mm=a['rms_mm'],
                           radius_rms_continuous_mm=b['rms_mm'],radius_rms_change_mm=b['rms_mm']-a['rms_mm'],
                           anglewise_displacement_rms_mm=q['anglewise_displacement_rms_mm'],
                           anglewise_displacement_max_mm=q['anglewise_displacement_max_mm'],
                           raw_sampler_vs_solver_csv_max_mm=q['original_sampler_vs_csv_max_difference_mm'],
                           internal_open_edges_raw=m['original_topology']['internal_open_edges'],
                           internal_open_edges_continuous=m['continuous_topology']['internal_open_edges'],
                           connected_components_continuous=m['continuous_topology']['connected_components']))
    return pd.DataFrame(result)


def write_reports(run,frames,metrics,radii,args,limits):
    table=metric_table(metrics)
    table.to_csv(run.output/'reconstruction_metrics.csv',index=False,float_format='%.17g')
    summary=dict(source=str(run.folder.resolve()),actual_times_us=table.time_us.tolist(),
                 source_solver_contour_method=run.meta.get('contour','LGL-subcell trilinear'),
                 comparison_sampler='Element-local adjacent-LGL trilinear partial-density interpolation for both raw and continuous display fields',
                 reconstruction='Physical LGL quadrature-weighted average of air and helium partial densities at shared faces, edges and vertices',
                 primary_interface='rho_helium-rho_air=0, equivalent to YHe=0.5',
                 preserved_mass_definition='Global original-DG LGL quadrature, after lifting common nodal values back to each DG cell',
                 display_mass_definition='Exact integral of piecewise-affine densities on six tetrahedra per adjacent-LGL hex',
                 pressure_sections='Original independent traces; geometry and pressure values unchanged',
                 normal_method='Area-weighted vertex normals, barycentric pixel interpolation and normalization; no vertex position updates',
                 camera=args.camera,roll_degrees=args.roll,geometry_scale_factor=1,
                 pressure_shared_range_Pa=limits,
                 maximum_LGL_mass_relative_change=max(abs(x) for m in metrics for x in m['mass']['LGL_mass_relative_change_due_to_reconstruction']),
                 maximum_original_sampler_vs_solver_CSV_error_mm=float(table.raw_sampler_vs_solver_csv_max_mm.max()),
                 metrics=metrics,png_files=sorted(p.name for p in run.output.glob('*.png')))
    (run.output/'reconstruction_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    command=[sys.executable,str(Path(__file__).resolve()),str(args.run.resolve()),'--pixels',str(args.pixels),'--dpi',str(args.dpi),
             '--camera',*map(str,args.camera),'--roll',str(args.roll),'--radius-r0',str(args.radius_r0),
             '--times-us',*map(str,args.times_us),'--output-dir',str(args.run.resolve()/'plots'/'pressure_cutaway_continuous')]
    (run.output/'render_command.txt').write_text(' '.join(shlex.quote(s) for s in command)+'\n')
    rows=[]
    for q in table.itertuples(index=False):
        rows.append(f'| {q.time_us:g} | {q.helium_mass_LGL_relative_change:.3g} | {q.mean_radius_raw_mm:.6f} → {q.mean_radius_continuous_mm:.6f} | '
                    f'{q.radius_rms_raw_mm:.6f} → {q.radius_rms_continuous_mm:.6f} | {q.internal_open_edges_raw} → {q.internal_open_edges_continuous} |')
    metric_rows='\n'.join(rows)
    links='\n'.join(f'- [{name}]({name})' for name in summary['png_files'])
    text=f'''# Pullin {args.run.name}：连续重构展示版

实施共享节点连续重构、平滑法向和定量对照。只进行后处理，没有运行CFD、修改求解器或覆盖原始VTK。原始独立DG迹版本仍位于 [pressure_cutaway](../pressure_cutaway/README.md)。

## 展示方法

- 在完整三维{run.meta['k']}³、N={run.meta['degree']}的原始LGL网格上，分别对空气和氦的偏密度做物理LGL体积求积权重加权。共享面、棱和顶点的多个迹赋同一加权值；单元内部的独立节点只保留自身贡献。该操作构造了新的连续展示场，未将它写回数值解。
- 从连续偏密度差rhoHe−rhoAir=0提取YHe=0.5材料面。每个相邻LGL小六面体仍使用与原版一致的6四面体分片线性提取。没有补洞、丢弃小组件或移动顶点来掩盖接缝。
- 对提取曲面做面积加权的顶点法向平均，在像素内插值并归一化；减弱高光。法向步骤前后顶点坐标哈希一致，最大几何位移严格为0。
- 压力切面的原始取迹、数值、裁剪几何、相机、显示半径和跨时刻色标均与原版一致。新旧图中材料面来自不同的展示场，比较时须注意该区别。
- 每张新图明确标记Continuous reconstruction。青色不代表压力；只使用真实保存的{', '.join(f'{t:g}' for t in table.time_us)} μs体场，没有补出26 μs或精确接触时刻。

## 定量核对

质量核对分清两种口径：

1. **原始DG的LGL求积质量**：共享节点加权统一按构造保持全局求积质量。最大空气/氦相对变化为{summary['maximum_LGL_mass_relative_change']:.3g}。这不表示逐单元均值都保持不变；展示场也不是新的NS解。
2. **线性四面体显示插值的精确体积分**：它与N=3 DG的LGL求积使用不同基函数，不能混称一个质量。重构前后该积分另列在CSV及 `validation_mass.png` 下图，未用额外组分缩放强行校正。

原始与连续展示场的比较均使用同一{run.meta['polar']}×{run.meta['azimuthal']}角向网格、同一DG分段扫描、同一相邻LGL三线性偏密度插值及同一最外侧交点判据。本批求解器CSV的轮廓口径为 `{summary['source_solver_contour_method']}`。原场三线性重算与源CSV的最大半径差为{summary['maximum_original_sampler_vs_solver_CSV_error_mm']:.6g} mm；若源CSV采用DG多项式求根，这个差值还包含不同插值/提取口径的差异，不能作为原始数据不一致的判据。下表的原/新半径采用同一三线性求交方法；源CSV单独画作对照。

上述展示场半径统计采用三线性偏密度采样；渲染曲面采用分片线性四面体；源CSV可能采用完整DG多项式求根。三者应分开评价。重构引起的平均半径变化最大为{table.mean_radius_change_mm.abs().max():.6f} mm，半径RMS变化最大为{table.radius_rms_change_mm.abs().max():.6f} mm，单方向半径位移最大为{table.anglewise_displacement_max_mm.max():.6f} mm。连续版可用于展示；评价小尺度失稳和扰动幅度仍应使用原始场及原始统计。

| t [μs] | 氦LGL质量相对变化 | 平均半径 [mm]：原→连续 | 半径RMS [mm]：原→连续 | 内部开边数：原→连续 |
|---|---|---|---|---|
{metric_rows}

`reconstruction_metrics.csv`保存质量、半径均值/RMS、角向位移最大值和RMS、内部开边和连通分量数。`reconstruction_summary.json`保存完整口径、每帧数值和拓扑检查。

## 建议查看

- `pullin_pressure_cutaway_evolution_shared.png`：统一压力色标的新展示版。
- `pullin_pressure_cutaway_evolution_local.png`：逐帧压力色标的新展示版。
- `comparison_native_continuous_normals.png`：30 μs原始面、连续重构面、连续重构加平滑法向三联图，分开说明两项后处理的作用。
- `validation_mass.png`、`validation_interface_radii.png`、`validation_seams.png`：质量、几何和连续性核对。
- `validation_radius_displacement_maps.png`：各角度重构引起的半径变化，不是物理时间演化。

本方法改善的是展示连续性和法向光照。原始数值解的DG跳跃及分辨率限制仍需通过原始剖面和计算加密评价；本批没有新增计算。

脚本：`{Path(__file__).resolve()}`；复现命令见 `render_command.txt`。仅生成PNG，不生成矢量图。

## 图片索引

{links}
'''
    (run.output/'README.md').write_text(text)
    return table,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--original-cache-dir',type=Path)
    parser.add_argument('--reconstruction-cache-dir',type=Path)
    parser.add_argument('--times-us',type=float,nargs='+',default=[0,10,20,30,40])
    parser.add_argument('--pixels',type=int,default=1200)
    parser.add_argument('--dpi',type=int,default=190)
    parser.add_argument('--camera',type=float,nargs=3,default=[-1.6,-2.8,1.8])
    parser.add_argument('--roll',type=float,default=-5)
    parser.add_argument('--radius-r0',type=float,default=1.8)
    args=parser.parse_args()
    output=args.output_dir or args.run/'plots'/'pressure_cutaway_continuous'
    output.mkdir(parents=True,exist_ok=True)
    run=raw.base.Run.load(args.run,output,args.dpi)
    geometry=make_ray_geometry(run)
    rows=[]
    for time in args.times_us:
        q=run.samples[(run.samples.vtk_written==1)&np.isclose(run.samples.time*1e6,time,atol=1e-7,rtol=0)]
        if len(q)!=1:parser.error(f'No saved volume at {time:g} μs')
        rows.append(next(q.itertuples(index=False)))
    radius_mm=run.meta['radius']*args.radius_r0*1e3
    if radius_mm>run.meta['half']*1e3:parser.error('Display radius leaves the cube')
    original=[];frames=[];metrics=[];radii=[]
    for row in rows:
        old=raw.read_frame(run,row,radius_mm,args.original_cache_dir)
        frame,report,rr=reconstruct_frame(run,row,radius_mm,old,geometry,args.reconstruction_cache_dir)
        original.append(old);frames.append(frame);metrics.append(report);radii.append(rr)
    limits=[min(f['report']['global_field_extrema']['pressure'][0] for f in original),max(f['report']['global_field_extrema']['pressure'][1] for f in original)]
    images={'shared':[],'local':[]};ranges={'shared':[],'local':[]}
    for frame in frames:
        buffers=raw.rasterize(frame,radius_mm,args.pixels,args.camera,args.roll)
        for mode in ['shared','local']:
            norm=limits if mode=='shared' else frame['report']['global_field_extrema']['pressure']
            image=raw.colour_image(buffers,norm);images[mode].append(image);ranges[mode].append(norm)
            raw.save_frame(image,frame,norm,mode,output,args.dpi,args.camera,args.roll,radius_mm)
    for mode in ['shared','local']:raw.save_montage(images[mode],frames,ranges[mode],mode,output,args.dpi,args.camera,args.roll)
    validation_plots(run,metrics,radii,output)
    index=int(np.argmin(abs(np.array([f['time']*1e6 for f in frames])-30)))
    comparison_figure(original[index],frames[index],limits,(radius_mm,args.pixels,args.camera,args.roll),output)
    table,summary=write_reports(run,frames,metrics,radii,args,limits)
    print(table[['time_us','helium_mass_LGL_relative_change','mean_radius_change_mm','radius_rms_change_mm','internal_open_edges_continuous']].to_string(index=False),flush=True)
    print('Completed continuous reconstruction:',output,'PNGs:',len(summary['png_files']),flush=True)


if __name__=='__main__':main()
