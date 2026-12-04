#!/usr/bin/env python3
"""Generate the spherical, uniform-density Sedov reference used by Pan-Xu §4.4.

Specialized to gamma=1.4, geometry index j=3, density exponent omega=0.
Reference: Kamm & Timmes, LA-UR-07-2849 (2007), Eqs. 12-18, 34-38,
54 and 68, Appendix B, and Table 3. This implements their similarity solution,
not digitized Pan-Xu figure data and not the finite hot-cell Euler initial value
problem. It needs NumPy; the optional comparison plot also needs Matplotlib.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np

GAMMA = 1.4
PAN_XU_OCTANT_ENERGY = 0.106384
REPORT_URL = "https://cococubed.com/papers/la-ur-07-2849.pdf"
PAPER_URL = "https://www.math.hkust.edu.hk/~makxu/PAPER/ALE-GKS-3D.pdf"


def _log_functions(log_y: np.ndarray) -> tuple[np.ndarray, ...]:
    """Evaluate Eq. 34-38 after substituting y=21*V-6 in [0,1].

    Solving for log(y), rather than V near V0=2/7, avoids subtractive loss of
    precision at the center. Exponents are exact rational specializations.
    The pressure factor x1**(a0*j) follows Appendix B and the Euler equations;
    using x1**(a0*omega) instead does not reproduce Table 3 or its energy.
    """
    y = np.exp(log_y)
    log_x1 = np.log((y + 6.0) / 7.0)
    log_x3 = np.log((57.0 - 8.0 * y) / 49.0)
    log_x4 = np.log((12.0 - 5.0 * y) / 7.0)
    log_radius = -2.0 / 5.0 * log_x1 + 2.0 / 19.0 * log_y - 173.0 / 380.0 * log_x3
    log_f = log_x1 + log_radius
    log_g = 15.0 / 19.0 * log_y + 865.0 / 228.0 * log_x3 - 10.0 / 3.0 * log_x4
    log_h = 6.0 / 5.0 * log_x1 + 173.0 / 60.0 * log_x3 - 7.0 / 3.0 * log_x4
    return log_radius, log_f, log_g, log_h


def similarity_functions(radius: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return f=u/u2, g=rho/rho2, h=p/p2 for 0 <= r/R <= 1."""
    radius = np.asarray(radius, dtype=float)
    if np.any(~np.isfinite(radius)) or np.any((radius < 0.0) | (radius > 1.0)):
        raise ValueError("Similarity radii must be finite and in [0, 1].")
    f = np.zeros_like(radius)
    g = np.zeros_like(radius)
    center_h = (6.0 / 7.0) ** (6.0 / 5.0) * (57.0 / 49.0) ** (173.0 / 60.0) * (12.0 / 7.0) ** (-7.0 / 3.0)
    h = np.full_like(radius, center_h)
    interior = (radius > 0.0) & (radius < 1.0)
    target = np.log(radius[interior])
    lower = 19.0 / 2.0 * target - 8.0
    upper = np.zeros_like(target)
    # Lambda(y) is monotone. This bracket remains valid arbitrarily close to
    # the center, including when exp(log_y) underflows to zero.
    for _ in range(80):
        midpoint = (lower + upper) / 2.0
        below = _log_functions(midpoint)[0] < target
        lower = np.where(below, midpoint, lower)
        upper = np.where(below, upper, midpoint)
    logs = _log_functions((lower + upper) / 2.0)
    f[interior], g[interior], h[interior] = (np.exp(value) for value in logs[1:])
    for values in (f, g, h):
        values[radius == 1.0] = 1.0
    return f, g, h


@lru_cache(maxsize=8)
def energy_coefficient(points: int = 128) -> float:
    """Compute alpha_ST from Eq. 54, not a rounded tabulated constant."""
    if not isinstance(points, int) or points < 16:
        raise ValueError("Energy quadrature requires at least 16 points.")
    nodes, weights = np.polynomial.legendre.leggauss(points)
    radius = (nodes + 1.0) / 2.0
    f, g, h = similarity_functions(radius)
    return float(4.0 * math.pi / 3.0 * np.sum(weights / 2.0 * (g * f * f + h) * radius**2))


class SedovReference:
    def __init__(self, time: float = 1.0, density: float = 1.0,
                 octant_energy: float = PAN_XU_OCTANT_ENERGY):
        if any(not math.isfinite(value) or value <= 0.0 for value in (time, density, octant_energy)):
            raise ValueError("Time, ambient density and octant energy must be finite and positive.")
        self.time, self.ambient_density, self.octant_energy = time, density, octant_energy
        self.full_energy = 8.0 * octant_energy
        self.alpha = energy_coefficient()
        self.shock_radius = (self.full_energy * time**2 / (self.alpha * density)) ** 0.2
        self.shock_speed = 0.4 * self.shock_radius / time
        self.postshock_density = 6.0 * density
        self.postshock_velocity = 2.0 / (GAMMA + 1.0) * self.shock_speed
        self.postshock_pressure = 2.0 / (GAMMA + 1.0) * density * self.shock_speed**2

    def evaluate(self, radius: np.ndarray, shock_side: str = "inside") -> dict[str, np.ndarray]:
        """Point values; at exactly R select the inside or outside trace."""
        radius = np.asarray(radius, dtype=float)
        if np.any(~np.isfinite(radius)) or np.any(radius < 0.0):
            raise ValueError("Physical radii must be finite and nonnegative.")
        if shock_side not in ("inside", "outside"):
            raise ValueError("shock_side must be inside or outside.")
        downstream = radius <= self.shock_radius if shock_side == "inside" else radius < self.shock_radius
        density = np.full_like(radius, self.ambient_density)
        velocity = np.zeros_like(radius)
        pressure = np.zeros_like(radius)
        f, g, h = similarity_functions(np.minimum(radius[downstream] / self.shock_radius, 1.0))
        density[downstream] = self.postshock_density * g
        velocity[downstream] = self.postshock_velocity * f
        pressure[downstream] = self.postshock_pressure * h
        return {"density_exact": density, "radial_velocity_exact": velocity,
                "pressure_exact": pressure}


def write_curve(path: Path, reference: SedovReference, maximum_radius: float, points: int) -> None:
    if not math.isfinite(maximum_radius) or maximum_radius <= reference.shock_radius:
        raise ValueError("Maximum radius must lie outside the shock.")
    if points < 3:
        raise ValueError("Curve requires at least three sampling points.")
    radius = np.linspace(0.0, maximum_radius, points)
    radius = radius[radius != reference.shock_radius]
    # Duplicate R with its two one-sided states: line plots retain the jump.
    radius = np.sort(np.r_[radius, reference.shock_radius, reference.shock_radius])
    fields = reference.evaluate(radius)
    shock_rows = np.flatnonzero(radius == reference.shock_radius)
    outside_row = int(shock_rows[-1])
    outside = reference.evaluate(np.array([reference.shock_radius]), "outside")
    for name in fields:
        fields[name][outside_row] = outside[name][0]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "radius", "density_exact", "radial_velocity_exact", "pressure_exact", "region"])
        for i, r in enumerate(radius):
            region = "shock_outside" if i == outside_row else "shock_inside" if r == reference.shock_radius else "downstream" if r < reference.shock_radius else "ambient"
            writer.writerow([format(reference.time, ".17g"), format(r, ".17g"),
                             *(format(fields[name][i], ".17g") for name in fields), region])


def write_comparison(path: Path, radial_path: Path, reference: SedovReference) -> np.ndarray:
    table = np.atleast_1d(np.genfromtxt(radial_path, delimiter=",", names=True))
    required = {"time", "r_weighted_mean", "density_mean", "pressure_mean", "radial_velocity_mean"}
    if not table.size or not required.issubset(table.dtype.names or ()):
        raise ValueError("Radial CSV lacks the required time/radius/primitive means.")
    if not np.all(np.isfinite(table["time"])) or not np.allclose(table["time"], reference.time, atol=5.0e-12, rtol=0.0):
        raise ValueError("Radial CSV time does not match the reference time.")
    names = list(table.dtype.names or ())
    exact = reference.evaluate(table["r_weighted_mean"])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names + list(exact))
        for i, row in enumerate(table):
            writer.writerow([*(format(float(row[name]), ".17g") for name in names),
                             *(format(values[i], ".17g") for values in exact.values())])
    return table


def plot_comparison(path: Path, curve_path: Path, radial: np.ndarray | None, reference: SedovReference) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve = np.genfromtxt(curve_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), constrained_layout=True)
    for axis, field, numerical, label in zip(axes,
            ("density_exact", "pressure_exact", "radial_velocity_exact"),
            ("density_mean", "pressure_mean", "radial_velocity_mean"),
            (r"Density $\rho$", r"Pressure $p$", r"Radial velocity $u_r$")):
        axis.plot(curve["radius"], curve[field], color="black", linewidth=1.6,
                  label="Sedov similarity reference")
        if radial is not None:
            axis.plot(radial["r_weighted_mean"], radial[numerical], color="#0072B2",
                      linewidth=1.2, marker="o", markersize=2.2,
                      label="DGSEM quadrature-weighted shell mean")
        axis.axvline(reference.shock_radius, color="#888888", linewidth=.8, linestyle=":")
        axis.set(xlim=(0.0, float(np.max(curve["radius"]))), ylim=(0.0, None), xlabel="Radius r", ylabel=label)
        axis.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(f"Pan-Xu Sedov comparison, t={reference.time:g}\n"
                   "Ideal cold point-blast reference; numerical data use a finite hot cell", fontsize=12)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--time", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--octant-energy", type=float, default=PAN_XU_OCTANT_ENERGY)
    parser.add_argument("--r-max", type=float, default=1.2)
    parser.add_argument("--points", type=int, default=2401)
    parser.add_argument("--radial-csv", type=Path)
    parser.add_argument("--plot", action="store_true", help="Also create PNG (requires Matplotlib).")
    parser.add_argument("--force", action="store_true", help="Allow replacing generated reference outputs.")
    args = parser.parse_args()
    reference = SedovReference(args.time, args.density, args.octant_energy)
    output = args.output_dir.expanduser().resolve()
    paths = {"curve": output / "sedov_pan_xu_exact_profile.csv",
             "metadata": output / "sedov_pan_xu_exact_metadata.json"}
    if args.radial_csv:
        paths["comparison"] = output / "sedov_pan_xu_shell_point_reference.csv"
    if args.plot:
        paths["plot"] = output / "sedov_pan_xu_exact_comparison.png"
        # Fail before creating outputs if the optional dependency is missing.
        import matplotlib  # noqa: F401
    if not args.force and any(path.exists() for path in paths.values()):
        parser.error("Reference outputs already exist; choose another output directory or use --force.")
    if args.radial_csv and args.radial_csv.expanduser().resolve() in paths.values():
        parser.error("An output path would overwrite the source radial CSV.")
    if not math.isfinite(args.r_max) or args.r_max <= reference.shock_radius or args.points < 3:
        parser.error("Require r-max > shock radius and points >= 3.")
    output.mkdir(parents=True, exist_ok=True)
    write_curve(paths["curve"], reference, args.r_max, args.points)
    radial = write_comparison(paths["comparison"], args.radial_csv, reference) if args.radial_csv else None
    metadata = {
        "reference_kind": "Kamm-Timmes spherical Sedov similarity solution, not digitized paper data",
        "report_url": REPORT_URL, "paper_url": PAPER_URL,
        "equations": "Kamm-Timmes 12-18, 34-38 (Appendix B pressure factor), 54, 68",
        "gamma": GAMMA, "geometry_index": 3, "density_exponent": 0,
        "time": reference.time, "ambient_density": reference.ambient_density,
        "ambient_pressure_reference": 0.0, "ambient_pressure_numerical_case": 1.0e-6,
        "octant_energy": reference.octant_energy, "full_sphere_energy": reference.full_energy,
        "energy_coefficient": reference.alpha,
        "energy_quadrature_64_128_difference": abs(energy_coefficient(64) - reference.alpha),
        "shock_radius": reference.shock_radius, "shock_speed": reference.shock_speed,
        "postshock_density": reference.postshock_density,
        "postshock_pressure": reference.postshock_pressure,
        "postshock_radial_velocity": reference.postshock_velocity,
        "center_pressure": float(reference.evaluate(np.array([0.0]))["pressure_exact"][0]),
        "shock_csv_convention": "Two consecutive rows at R: inside followed by outside.",
        "comparison_note": "Numerical shell means versus exact POINT values at weighted mean radius; not exact shell averages or a DG error norm.",
        "model_note": "Cold point source, not an exact solution of finite hot-cell/nonzero ambient-pressure initial data.",
        "source_radial_csv": str(args.radial_csv.expanduser().resolve()) if args.radial_csv else None,
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot_comparison(paths["plot"], paths["curve"], radial, reference)
    print(f"gamma = {GAMMA}, time = {reference.time:g}, full energy = {reference.full_energy:.9g}")
    print(f"alpha_ST = {reference.alpha:.12g}, R = {reference.shock_radius:.12g}")
    print(f"rho_s = {reference.postshock_density:.9g}, p_s = {reference.postshock_pressure:.9g}, u_s = {reference.postshock_velocity:.9g}")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
