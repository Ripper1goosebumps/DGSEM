#!/usr/bin/env python3
"""Plot Wu fixed-uniform octant data using the common Wu postprocessing pipeline.

All numerical input is read from saved output. No CFD is executed.
"""
from pathlib import Path
from plot_3d_wu_air_sf6_implosion_octant_amr_mpi import main


if __name__ == '__main__':
    main(expected_mesh='uniform', script_path=Path(__file__))
