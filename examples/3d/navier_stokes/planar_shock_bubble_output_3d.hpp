#pragma once

#include "planar_shock_bubble_3d.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace dgsem::examples::planar_shock_bubble {

inline std::string decimal(double value) {
  std::ostringstream out; out << std::fixed << std::setprecision(17) << value;
  auto s = out.str();
  while (s.back() == '0') s.pop_back();
  if (s.back() == '.') s += '0';
  return s;
}

inline Field3D plotField(const Problem& problem, const Field3D& u,
    const ParabolicGradient3D& gradient, const Eigen::VectorXd& alpha) {
  Field3D result(kPlotVariables, u.numNodesPerElement(), u.numElements());
  for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < u.numNodesPerElement(); ++q) {
    const auto v = plotValues(problem, stateAt(u, q, e), stateAt(gradient.dWdx(), q, e),
        stateAt(gradient.dWdy(), q, e), stateAt(gradient.dWdz(), q, e), alpha(e));
    for (int a = 0; a < kPlotVariables; ++a) result.var(a)(q, e) = v(a);
  }
  return result;
}

// Half-open Cartesian ownership selects the positive-side trace on a DG face;
// at the upper box boundary the last element owns its exterior trace.
inline int pointElement(const Parameters& p, const std::array<int, 3>& dims,
    const Eigen::Vector3d& x, Eigen::Vector3d& logical) {
  std::array<int, 3> cell{};
  for (int d = 0; d < 3; ++d) {
    double s = (x(d) - p.minimum(d)) / (p.maximum(d) - p.minimum(d)) * dims[d];
    const double nearest = std::round(s);
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() * std::max(1., double(dims[d]));
    if (std::abs(s - nearest) <= tolerance) s = nearest;
    if (s < 0 || s > dims[d]) throw std::invalid_argument("Sample point outside Cartesian box.");
    cell[d] = std::min(dims[d] - 1, static_cast<int>(std::floor(s)));
    logical(d) = 2 * (s - cell[d]) - 1;
  }
  return cell[0] + dims[0] * (cell[1] + dims[1] * cell[2]);
}

inline Eigen::Matrix<double, kPlotVariables, 1> interpolateLinear(const Field3D& fields,
    const OrthonormalLegendre3D& ref, int element, const Eigen::Vector3d& logical) {
  const int n = ref.numNodes1D(); std::array<int, 3> low{}; Eigen::Vector3d fraction;
  for (int d = 0; d < 3; ++d) {
    const auto* begin = ref.nodes1D().data();
    low[d] = std::clamp(static_cast<int>(std::upper_bound(begin, begin + n, logical(d)) - begin) - 1, 0, n - 2);
    fraction(d) = (logical(d) - ref.nodes1D()(low[d])) /
        (ref.nodes1D()(low[d] + 1) - ref.nodes1D()(low[d]));
  }
  Eigen::Matrix<double, kPlotVariables, 1> v = Eigen::Matrix<double, kPlotVariables, 1>::Zero();
  for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
    const int q = low[0] + i + n * (low[1] + j + n * (low[2] + k));
    const double weight = (i ? fraction(0) : 1 - fraction(0)) *
        (j ? fraction(1) : 1 - fraction(1)) * (k ? fraction(2) : 1 - fraction(2));
    for (int a = 0; a < kPlotVariables; ++a) v(a) += weight * fields.var(a)(q, element);
  }
  return v;
}

// Only a bounded chunk of the requested line/slice is reduced to rank zero.
// Neither the volume state nor a global plotting-volume copy is gathered.
inline void writeSampledCsv(const std::filesystem::path& path, const Problem& problem,
    const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local, const Field3D& fields,
    const std::array<int, 3>& dims, int nx, int nr, double angleDegrees, double time,
    const MPIEnvironment& mpi) {
  const auto comm = mpi.communicator(); const auto& p = problem.parameters();
  const double angle = angleDegrees * std::acos(-1.) / 180;
  const Eigen::Vector3d radial(0, std::cos(angle), std::sin(angle));
  const Eigen::Vector3d normal(0, -std::sin(angle), std::cos(angle));
  const double half = std::min({p.maximum.y() - p.center.y(), p.center.y() - p.minimum.y(),
      p.maximum.z() - p.center.z(), p.center.z() - p.minimum.z()});
  const auto point = [&](int id) {
    const int i = id % nx, j = id / nx;
    const double r = nr == 1 ? 0 : half * (2. * j / (nr - 1) - 1);
    Eigen::Vector3d x = p.center + r * radial;
    x.x() = p.minimum.x() + (p.maximum.x() - p.minimum.x()) * i / (nx - 1);
    return std::make_pair(x, r);
  };
  std::ofstream out;
  mpiCollectiveTry(comm, "bubble sample CSV open", [&] {
    if (!mpi.isRoot()) return;
    out.open(path); if (!out) throw std::runtime_error("Cannot create bubble sample CSV: " + path.string());
    out << "# time=" << decimal(time) << "; tau=" << decimal(problem.tau(time))
        << "; angle_degrees=" << angleDegrees
        << "; radial=(0,cos(angle),sin(angle)); normal=(0,-sin(angle),cos(angle))"
        << "; piecewise trilinear interpolation of derived LGL fields; positive-side DG trace\n";
    out << "i,j,x,y,z,r,global_element";
    for (auto name : plotNames) out << ',' << name;
    out << ",vorticity_normal,time,tau\n" << std::setprecision(17);
  });
  constexpr int chunkSize = 4096;
  const int total = nx * nr;
  for (int first = 0; first < total; first += chunkSize) {
    const int count = std::min(chunkSize, total - first);
    Eigen::MatrixXd values, reduced;
    mpiCollectiveTry(comm, "bubble sample chunk", [&] {
      values = Eigen::MatrixXd::Zero(kPlotVariables + 1, count);
      if (mpi.isRoot()) reduced.resize(kPlotVariables + 1, count);
      for (int a = 0; a < count; ++a) {
        const auto [x, r] = point(first + a); (void)r;
        Eigen::Vector3d logical;
        const int g = pointElement(p, dims, x, logical);
        if (!local.partition().ownsGlobalElement(g)) continue;
        values.col(a).head(kPlotVariables) = interpolateLinear(fields, ref, local.localElement(g), logical);
        values(kPlotVariables, a) = 1;
      }
    });
#if DGSEM_USE_MPI
    if (MPI_Reduce(values.data(), mpi.isRoot() ? reduced.data() : nullptr,
        static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM, 0, comm) != MPI_SUCCESS)
      throw std::runtime_error("Bubble sample MPI reduction failed.");
#else
    reduced = std::move(values);
#endif
    mpiCollectiveTry(comm, "bubble sample chunk write", [&] {
      if (!mpi.isRoot()) return;
      for (int a = 0; a < count; ++a) {
        if (reduced(kPlotVariables, a) != 1 || !reduced.col(a).allFinite())
          throw std::runtime_error("Missing/duplicate/nonfinite sampled bubble point.");
        const int id = first + a;
        const auto [x, r] = point(id); Eigen::Vector3d logical;
        const int g = pointElement(p, dims, x, logical);
        out << id % nx << ',' << id / nx << ',' << x.x() << ',' << x.y() << ',' << x.z() << ',' << r << ',' << g;
        for (int v = 0; v < kPlotVariables; ++v) out << ',' << reduced(v, a);
        out << ',' << normal.dot(reduced.col(a).segment<3>(14)) << ',' << decimal(time) << ',' << problem.tau(time) << '\n';
      }
      if (!out) throw std::runtime_error("Bubble sample CSV write failed.");
    });
  }
  mpiCollectiveTry(comm, "bubble sample CSV close", [&] {
    if (mpi.isRoot()) { out.flush(); if (!out) throw std::runtime_error("Bubble sample CSV flush failed."); }
  });
}

inline void writeVtk(const std::filesystem::path& directory, const std::string& stem,
    const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local, const Field3D& fields,
    double time, const VtuOutputOptions3D& options, const MPIEnvironment& mpi) {
  const std::vector<std::string> names(plotNames.begin(), plotNames.end());
  writeMPIFieldSolutionVtu3D(directory, stem, ref, local.mesh(), local, fields, names, time, options, mpi.communicator());
}

}  // namespace dgsem::examples::planar_shock_bubble
