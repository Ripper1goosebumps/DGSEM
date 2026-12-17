#!/usr/bin/env python3
"""Replay saved Wu mirror-face states; no CFD and no source-data mutation.

Requires NumPy and the built dgsem_test_wu_symmetry_3d executable. Native LGL,
uncompressed appended-raw VTU only. Only boundary leaf Q is sent to the C++
checker; the seven production conservative/independent variables are retained.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from numpy.polynomial.legendre import Legendre

FIELDS = ["momentum_x", "momentum_y", "momentum_z", "energy", "rho_air", "rho_SF6", "theta"]
TYPES = {"Float64": "f8", "Float32": "f4", "Int64": "i8", "UInt64": "u8",
         "Int32": "i4", "UInt32": "u4", "UInt8": "u1", "Int8": "i1"}


def export_piece(path, degree, axes, clock, output):
    n = degree + 1
    with path.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        marker = raw.find(b"<AppendedData")
        if marker < 0:
            raise ValueError(f"Expected appended-raw VTU: {path}")
        end = raw.find(b">", marker)
        if b'encoding="raw"' not in raw[marker:end]:
            raise ValueError("Expected raw appended encoding")
        start = raw.find(b"_", end) + 1
        root = ET.fromstring(raw[:marker] + b"</VTKFile>")
        if root.get("compressor") or root.get("byte_order") != "LittleEndian":
            raise ValueError("Only uncompressed little-endian VTU is supported")
        size_type = np.dtype("<" + TYPES[root.get("header_type", "UInt32")])

        def array(node):
            if node is None:
                raise ValueError(f"Missing VTU array in {path}")
            dtype = np.dtype("<" + TYPES[node.get("type")])
            if node.get("format") == "ascii":
                return np.fromstring(node.text or "", sep=" ", dtype=dtype)
            if node.get("format") != "appended":
                raise ValueError("Unsupported VTU array encoding")
            at = start + int(node.get("offset"))
            length = int(np.frombuffer(raw, size_type, count=1, offset=at)[0])
            if length % dtype.itemsize or at + size_type.itemsize + length > len(raw):
                raise ValueError("Invalid VTU appended block length")
            # Copy to release all mmap views before closing the source file.
            return np.frombuffer(raw, dtype, count=length // dtype.itemsize,
                                 offset=at + size_type.itemsize).copy()

        piece = root.find(".//Piece")
        time = float(array(root.find(".//FieldData/DataArray[@Name='TimeValue']"))[0])
        if abs(time - clock) > 1e-15:
            raise ValueError("VTU and manifest time disagree")
        coords = array(piece.find("./Points/DataArray")).reshape(-1, n, n, n, 3)
        count = len(coords)
        if int(piece.get("NumberOfPoints")) != count * n**3 or int(piece.get("NumberOfCells")) != count * degree**3:
            raise ValueError("Unexpected native nodal layout")

        def leaf_id(name):
            data = array(piece.find(f"./CellData/DataArray[@Name='{name}']")).reshape(count, degree**3)
            if not np.all(data == data[:, :1]):
                raise ValueError("Inconsistent repeated leaf identity")
            return data[:, 0].astype(np.int64)

        level, ids, morton = leaf_id("level"), leaf_id("root_id"), leaf_id("morton_path")
        rank = int(re.search(r"_rank(\d+)\.vtu$", path.name)[1])
        if not np.all(leaf_id("owner_rank") == rank) or not np.array_equal(leaf_id("local_element_id"), np.arange(count)):
            raise ValueError("Invalid VTU leaf ownership")
        shape = np.array([len(axis) - 1 for axis in axes])
        if np.any(level < 0) or np.any(level > 20) or np.any(ids < 0) or np.any(ids >= np.prod(shape)):
            raise ValueError("Out-of-range leaf identity")
        if np.any(morton < 0) or np.any(morton >= np.left_shift(np.int64(1), 3*level)):
            raise ValueError("Out-of-range Morton path")
        roots = np.column_stack((ids % shape[0], ids // shape[0] % shape[1], ids // (shape[0]*shape[1])))
        offsets = np.zeros_like(roots)
        for bit in range(int(level.max(initial=0))):
            for d in range(3):
                offsets[:, d] += ((morton >> (3*bit+d)) & 1) * (1 << bit)
        lower, width = np.zeros((count, 3)), np.zeros((count, 3))
        lgl = np.r_[-1., Legendre.basis(degree).deriv().roots(), 1.]
        for d in range(3):
            root_width = axes[d][roots[:, d]+1] - axes[d][roots[:, d]]
            width[:, d] = root_width / (2.**level)
            lower[:, d] = axes[d][roots[:, d]] + width[:, d]*offsets[:, d]
            expected = lower[:, d, None] + width[:, d, None]*(lgl+1)/2
            tensor_shape = [count, 1, 1, 1]
            tensor_shape[3-d] = n
            if not np.allclose(coords[..., d], expected.reshape(tensor_shape), rtol=0, atol=2e-12):
                raise ValueError("Leaf IDs, stretched coordinates and LGL positions disagree")
        mask = sum((np.abs(lower[:, d]) < 1e-13).astype(np.int64) << d for d in range(3))
        selected = np.flatnonzero(mask)
        fields = [array(piece.find(f"./PointData/DataArray[@Name='{name}']")).reshape(count, n**3)[selected]
                  for name in FIELDS]
        q = np.stack(fields, axis=-1)
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite nodal state")
        for row, cell in enumerate(selected):
            np.asarray([time, mask[cell], *lower[cell], *width[cell]], dtype="<f8").tofile(output)
            np.asarray(q[row], dtype="<f8").tofile(output)
        areas = [float(np.prod(width[(mask & (1 << d)) != 0][:, [j for j in range(3) if j != d]], axis=1).sum())
                 for d in range(3)]
        return count, len(selected), areas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing parameters.txt and snapshot_manifest.csv")
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    if output == run or run in output.parents:
        raise ValueError("Write the audit outside the original result directory")
    output.mkdir(parents=True, exist_ok=True)
    parameters = (run / "parameters.txt").read_text()
    degree = int(re.search(r"DG/FV\s*:\s*N=(\d+)", parameters)[1])
    number = r"([\d.eE+-]+)"
    gammas = tuple(map(float, re.search(r"Gas gamma\s*:\s*air="+number+r", SF6="+number, parameters).groups()))
    molars = tuple(map(float, re.search(r"Molar \[g/mol\]:\s*air="+number+r", SF6="+number, parameters).groups()))
    main_length = float(re.search(r"Main box \[m\]\s*:\s*\[0,"+number+r"\]", parameters)[1])
    axis_rows = list(csv.DictReader((run / "root_axis_coordinates.csv").open()))
    axes = [np.array([float(row["coordinate"]) for row in axis_rows if int(row["axis"]) == d]) for d in range(3)]
    if any(axis[0] != 0 or not np.all(np.diff(axis) > 0) for axis in axes):
        raise ValueError("Expected positive-octant stretched root axes")
    digest = hashlib.sha256()
    frames = []
    for name in ("parameters.txt", "root_axis_coordinates.csv", "snapshot_manifest.csv"):
        digest.update((run / name).read_bytes())
    with tempfile.TemporaryFile() as binary:
        binary.write(b"WUSYM002" + struct.pack("<II5d", degree, 7, *gammas, *molars, main_length))
        for row in csv.DictReader((run / "snapshot_manifest.csv").open()):
            if int(row["vtk_written"]) != 1:
                continue
            clock = float(row["time"])
            pvtu = run / (row["stem"] + ".pvtu")
            digest.update(pvtu.read_bytes())
            files = [pvtu.parent / p.get("Source") for p in ET.parse(pvtu).findall(".//Piece")]
            leaves = boundary = 0
            area = np.zeros(3)
            for path in files:
                stat = path.stat()
                digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
                total, selected, face_area = export_piece(path, degree, axes, clock, binary)
                leaves += total
                boundary += selected
                area += face_area
            expected = np.array([axes[(d+1)%3][-1]*axes[(d+2)%3][-1] for d in range(3)])
            if leaves != int(row["leaf_elements"]) or not np.allclose(area, expected, rtol=2e-12, atol=1e-13):
                raise ValueError("Incomplete snapshot leaf count or mirror-face area coverage")
            frames.append(dict(stem=row["stem"], time=clock, shards=len(files), leaves=leaves,
                               boundary_leaves=boundary, mirror_area=area.tolist()))
            print(f"Exported {row['stem']}: leaves={leaves}, boundary={boundary}, area={area.tolist()}", flush=True)
        # /dev/fd allows streaming the anonymous temporary file to the checker;
        # no large replay binary is left in the repository or source folder.
        binary.flush()
        binary.seek(0)
        subprocess.run([str(args.checker.resolve()), "--replay", f"/dev/fd/{binary.fileno()}",
                        str(output / "symmetry_flux_replay.csv")], pass_fds=(binary.fileno(),), check=True)
    report = dict(source=str(run), degree=degree, variables=FIELDS, gammas=gammas, molar_masses=molars,
                  main_length=main_length, source_fingerprint=digest.hexdigest(),
                  fingerprint_scope="metadata contents plus VTU names/sizes/mtimes; not a hash of VTU payloads",
                  frames=frames, gradient_scope="element-local primitive LGL derivative, not RK-stage BR1")
    (output / "symmetry_replay_manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
