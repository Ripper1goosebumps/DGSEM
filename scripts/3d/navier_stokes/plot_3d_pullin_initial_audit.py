#!/usr/bin/env python3
"""Compare prescribed, DG-polynomial and trilinear t=0 contours; no CFD run."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args(argv)
    files = list(args.run.rglob('initial_interface_audit.csv'))
    if len(files) != 1:
        parser.error('Pass a directory containing exactly one initial_interface_audit.csv')
    folder = files[0].parent
    output = args.output_dir or folder/'plots'/'initial_audit'
    output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(files[0], float_precision='round_trip')
    audit = pd.read_csv(folder/'initialization_audit.csv', float_precision='round_trip').set_index('quantity').value
    weights = table.weight.to_numpy()
    prescribed = table.prescribed_radius.to_numpy()
    metrics = {'source': str(folder.resolve()), 'solver_audit': audit.to_dict(), 'contours': {}}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # phi=0 is part of every solver angular grid. Do not join opposite traces.
    meridian = (np.abs(table.direction_y) < 1e-12)&(table.direction_x > 0)
    theta = np.arccos(np.clip(table.direction_z.to_numpy(), -1, 1))*180/np.pi
    order = np.flatnonzero(meridian)[np.argsort(theta[meridian])]
    for key, label in [('prescribed_radius', 'Prescribed'), ('dg_radius', 'DG polynomial'),
                       ('trilinear_radius', 'Subcell trilinear')]:
        radius = table[key].to_numpy()
        good = radius > 0
        w = weights[good]/weights[good].sum()
        mean = float(w@radius[good])
        error = radius[good]-prescribed[good]
        values = dict(valid_weight=float(weights[good].sum()), mean_radius_mm=mean*1e3,
                      angular_radius_rms_mm=float(np.sqrt(w@(radius[good]-mean)**2)*1e3),
                      prescribed_radius_bias_mm=float(w@error*1e3),
                      prescribed_radius_rms_error_mm=float(np.sqrt(w@error**2)*1e3))
        metrics['contours'][key] = values
        axes[0].plot(theta[order], radius[order]*1e3, label=label, lw=1.2)
        axes[1].plot(theta[order], (radius[order]-prescribed[order])*1e3, label=label, lw=1.2)
    axes[0].set(xlabel='Polar angle at phi=0 [degrees]', ylabel='Radius [mm]', title='Same meridian, actual amplitude')
    axes[1].set(xlabel='Polar angle at phi=0 [degrees]', ylabel='Radius error vs prescribed [mm]', title='Geometry and interpolation error')
    powers = pd.read_csv(folder/'initial_spherical_harmonics.csv').groupby('degree').degree_power.first()
    axes[2].semilogy(powers.index, powers/(4*np.pi), 'o-')
    axes[2].set(xlabel='Spherical harmonic degree', ylabel='Contribution to spherical mean f squared',
                title=f'Input f variance = {powers.sum()/(4*np.pi):.8g}')
    for ax in axes:
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Initial-state audit: prescribed geometry and independent numerical contours')
    fig.tight_layout(rect=(0, .04, 1, .94))
    fig.text(.5, .015, 'No evolution. DG contours retain element traces; continuous shared-node display is a separate rendering.',
             ha='center', fontsize=9)
    fig.savefig(output/'initial_interface_audit.png', dpi=180, facecolor='white')
    plt.close(fig)
    (output/'initial_audit_summary.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps(metrics['contours'], indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
