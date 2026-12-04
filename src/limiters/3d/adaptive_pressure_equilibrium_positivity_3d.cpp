#include "dgsem/limiters/3d/adaptive_pressure_equilibrium_positivity_3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace dgsem {
AdaptivePressureEquilibriumPositivityHook3D::
    AdaptivePressureEquilibriumPositivityHook3D(
        AdaptivePressureEquilibriumFloors3D f, double repair)
    : hook_(f.partialDensity, f.pressure, f.theta, f.density, repair) {}
void AdaptivePressureEquilibriumPositivityHook3D::apply(
    const AdaptiveDGSpatialOperator3D& spatial, AdaptiveField3D& state) const {
  if (state.layout() != spatial.layout())
    throw std::invalid_argument("Adaptive positivity layout mismatch.");
  auto candidate = state;
  hook_.applyToGeometry(spatial.reference(), spatial.equation(),
                        spatial.geometry().elements().jacobian,
                        candidate.values());
  state = std::move(candidate);
}
namespace {
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
Eigen::VectorXd node(const AdaptiveField3D& u, int q, int e) {
  Eigen::VectorXd result(u.numVars());
  for (int v = 0; v < u.numVars(); ++v)
    result(v) = u.var(v)(q, e);
  return result;
}
Eigen::VectorXd mean(const OrthonormalLegendre3D& ref,
                     const AdaptiveLeafGeometry3D& g, const AdaptiveField3D& u,
                     int e) {
  const Eigen::ArrayXd weights =
      ref.weights().array() * g.elements().jacobian.col(e).array();
  if (!weights.isFinite().all() || !(weights > 0).all())
    throw std::invalid_argument("Invalid AMR transfer quadrature.");
  Eigen::VectorXd result(u.numVars());
  for (int v = 0; v < u.numVars(); ++v)
    result(v) = (weights * u.var(v).col(e).array()).sum() / weights.sum();
  return result;
}
double limitGroup(const Equation& eq, AdaptiveField3D& u,
                  const std::vector<int>& cells, const Eigen::VectorXd& average,
                  AdaptivePressureEquilibriumFloors3D f,
                  const CellId3D& parent) {
  auto valid = [&](const Eigen::VectorXd& q) {
    return eq.isAdmissible(q, f.partialDensity, f.pressure, f.theta, f.density);
  };
  std::ostringstream context;
  context << "AMR transfer parent root=" << parent.rootId()
          << ", path=" << parent.mortonPath() << ", level=" << parent.level();
  if (!valid(average))
    throw PressureEquilibriumPositivityFailure3D(
        context.str() + ": inadmissible physical mean; reject candidate.");
  bool allValid = true;
  for (int e : cells)
    for (int q = 0; q < u.numNodesPerElement(); ++q) {
      const auto value = node(u, q, e);
      if (!value.allFinite())
        throw PressureEquilibriumPositivityFailure3D(context.str() +
                                                     ": nonfinite projection.");
      allValid = allValid && valid(value);
    }
  if (allValid)
    return 1;
  double low = 0, high = 1;
  for (int iteration = 0; iteration < 64; ++iteration) {
    const double beta = .5 * (low + high);
    bool ok = true;
    for (int e : cells)
      for (int q = 0; q < u.numNodesPerElement() && ok; ++q)
        ok = valid(((1 - beta) * average + beta * node(u, q, e)).eval());
    if (ok)
      low = beta;
    else
      high = beta;
  }
  double beta = low * (1 - 64 * std::numeric_limits<double>::epsilon());
  // Check arithmetic exactly as it will be committed, before modifying cells.
  bool ok = true;
  for (int e : cells)
    for (int q = 0; q < u.numNodesPerElement(); ++q)
      ok = ok && valid(((1 - beta) * average + beta * node(u, q, e)).eval());
  if (!ok)
    beta = 0;
  for (int e : cells)
    for (int v = 0; v < u.numVars(); ++v)
      u.var(v).col(e) =
          ((1 - beta) * average(v) + beta * u.var(v).col(e).array()).matrix();
  return beta;
}
} // namespace
double limitAdaptiveTransferGroup3D(const Equation& eq, AdaptiveField3D& u,
                                    const std::vector<int>& cells,
                                    const Eigen::VectorXd& average,
                                    AdaptivePressureEquilibriumFloors3D floors,
                                    const CellId3D& parent) {
  const AdaptivePressureEquilibriumPositivityHook3D validateFloors(floors);
  if (u.numVars() != eq.numVars() || average.size() != eq.numVars() ||
      cells.empty())
    throw std::invalid_argument("AMR transfer positivity group shape.");
  for (int e : cells)
    if (e < 0 || e >= u.numElements())
      throw std::invalid_argument("AMR transfer positivity group index.");
  return limitGroup(eq, u, cells, average, floors, parent);
}
AdaptiveField3D transferPressureEquilibriumWithPositivity3D(
    const OrthonormalLegendre3D& ref, const Equation& eq,
    const AdaptiveField3D& oldState, const AdaptiveLeafGeometry3D& oldGeometry,
    const OctForest3D& newForest, const AdaptiveLeafGeometry3D& newGeometry,
    AdaptivePressureEquilibriumFloors3D floors,
    AdaptiveTransferPositivityStatistics3D* stats) {
  const AdaptivePressureEquilibriumPositivityHook3D validateFloors(floors);
  if (oldState.numVars() != eq.numVars())
    throw std::invalid_argument("AMR PE transfer equation mismatch.");
  AdaptiveTransferPositivityStatistics3D report;
  auto result = DGSEMAMRTransfer3D(ref).transferConservative(
      oldState, oldGeometry, newForest, newGeometry);
  std::map<CellId3D, std::vector<int>> refined;
  for (int e = 0; e < result.numElements(); ++e) {
    const auto id = result.layout().cell(e);
    if (oldState.layout().contains(id))
      continue;
    auto ancestor = id;
    while (ancestor.level() > 0 && !oldState.layout().contains(ancestor))
      ancestor = *ancestor.parent();
    if (oldState.layout().contains(ancestor))
      refined[ancestor].push_back(e);
    else {
      ++report.coarsenedCells;
      const double beta = limitGroup(
          eq, result, {e}, mean(ref, newGeometry, result, e), floors, id);
      report.limitedCoarsenedCells += beta < 1;
      report.minimumScaling = std::min(report.minimumScaling, beta);
    }
  }
  for (const auto& family : refined) {
    ++report.refinedFamilies;
    const auto average =
        mean(ref, oldGeometry, oldState, oldState.elementIndex(family.first));
    const double beta =
        limitGroup(eq, result, family.second, average, floors, family.first);
    report.limitedRefinedFamilies += beta < 1;
    report.minimumScaling = std::min(report.minimumScaling, beta);
  }
  // Includes unchanged leaves: never return a nominally positive candidate
  // when the caller supplied an invalid unadapted part of the old snapshot.
  for (int e = 0; e < result.numElements(); ++e)
    for (int q = 0; q < result.numNodesPerElement(); ++q)
      if (!eq.isAdmissible(node(result, q, e), floors.partialDensity,
                           floors.pressure, floors.theta, floors.density))
        throw PressureEquilibriumPositivityFailure3D(
            "AMR transfer candidate contains an inadmissible node; reject "
            "candidate.");
  if (stats)
    *stats = report;
  return result;
}
} // namespace dgsem
