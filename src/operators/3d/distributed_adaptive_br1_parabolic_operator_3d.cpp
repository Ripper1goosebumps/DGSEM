#include "dgsem/operators/3d/distributed_adaptive_br1_parabolic_operator_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace dgsem {
DistributedAdaptiveBR1ParabolicOperator3D::
    DistributedAdaptiveBR1ParabolicOperator3D(
        std::shared_ptr<const DistributedAdaptiveDGSpatialOperator3D> h,
        std::shared_ptr<CompressibleViscousDiffusionModel3D> d,
        std::shared_ptr<ParabolicBoundaryCondition3D> b)
    : hyperbolic_(std::move(h)), diffusion_(std::move(d)) {
  if (!hyperbolic_)
    throw std::invalid_argument(
        "Distributed BR1 requires a collective hyperbolic operator");
  adaptiveMPICollectiveTry3D(
      hyperbolic_->communicator(), "AMR3D distributed BR1 setup", [&] {
        if (!diffusion_ || !b)
          throw std::invalid_argument("Invalid distributed BR1 strategy");
        diffusion_->validateForEquation(hyperbolic_->equation());
        b->validateForDiffusion(*diffusion_);
        if (auto engine = hyperbolic_->localOperator())
          local_ = std::make_shared<AdaptiveBR1ParabolicOperator3D>(
              engine, diffusion_, b);
      });
  const auto all = amr_mpi3d::gatherWords(
      {static_cast<std::uint64_t>(diffusion_->numGradientVars())},
      hyperbolic_->communicator());
  adaptiveMPICollectiveTry3D(
      hyperbolic_->communicator(), "AMR3D BR1 variable agreement", [&] {
        for (auto n : all)
          if (n != all[0])
            throw std::invalid_argument(
                "BR1 variable counts differ across ranks");
      });
}
ParabolicGradient3D DistributedAdaptiveBR1ParabolicOperator3D::computeGradient(
    const AdaptiveField3D& u, double time) const {
  const auto& h = *hyperbolic_;
  auto stage = h.prepare(u);
  std::unique_ptr<ParabolicGradient3D> result;
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D distributed BR1 gradient", [&] {
        if (!std::isfinite(time))
          throw std::invalid_argument("Invalid BR1 time");
        const auto empty = Field3D::emptyWithShape(
            diffusion_->numGradientVars(), h.reference().numNodes());
        if (!stage) {
          result = std::make_unique<ParabolicGradient3D>(empty, empty, empty);
          return;
        }
        const auto full = local_->computeGradient(stage->state, time);
        Field3D dx(diffusion_->numGradientVars(), h.reference().numNodes(),
                   h.numElements()),
            dy = dx, dz = dx;
        for (int e = 0; e < h.numElements(); ++e)
          for (int v = 0; v < diffusion_->numGradientVars(); ++v) {
            const int k = h.localKnownIndex(e);
            dx.var(v).col(e) = full.dWdx().var(v).col(k);
            dy.var(v).col(e) = full.dWdy().var(v).col(k);
            dz.var(v).col(e) = full.dWdz().var(v).col(k);
          }
        result = std::make_unique<ParabolicGradient3D>(
            std::move(dx), std::move(dy), std::move(dz));
      });
  return std::move(*result);
}
AdaptiveField3D DistributedAdaptiveBR1ParabolicOperator3D::assemble(
    const AdaptiveField3D& u, double time, bool includeHyperbolic,
    AdaptiveRHSStatistics3D* hStats,
    AdaptiveParabolicStatistics3D* pStats) const {
  const auto& h = *hyperbolic_;
  auto stage = h.prepare(u);
  std::unique_ptr<AdaptiveField3D> w, result;
  std::unique_ptr<ParabolicGradient3D> gradient;
  std::unique_ptr<ViscousFluxField3D> flux;
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D BR1 local gradient/constitutive flux", [&] {
        if (!std::isfinite(time))
          throw std::invalid_argument("Nonfinite distributed NS time");
        if (!stage) {
          auto empty = Field3D::emptyWithShape(h.numVariables(),
                                               h.reference().numNodes());
          flux = std::make_unique<ViscousFluxField3D>(
              ViscousFluxField3D{empty, empty, empty});
          result = std::make_unique<AdaptiveField3D>(
              h.numVariables(), h.reference().numNodes(), h.layout());
          if (hStats)
            *hStats = {};
          return;
        }
        if (includeHyperbolic)
          result = std::make_unique<AdaptiveField3D>(
              h.localRHS(*stage, time, hStats));
        w = std::make_unique<AdaptiveField3D>(
            local_->computeGradientVariables(stage->state));
        gradient = std::make_unique<ParabolicGradient3D>(
            local_->computeGradient(stage->state, time));
        flux = std::make_unique<ViscousFluxField3D>(
            computeNavierStokesViscousFluxes3D(*diffusion_, w->values(),
                                               *gradient));
      });
  const auto remote =
      h.exchange().exchangeViscousFlux(*flux, h.localGeometry().layout());
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D BR1 viscous exchange/divergence", [&] {
        if (!stage) {
          if (pStats)
            pStats->boundaryFluxIntegral =
                Eigen::VectorXd::Zero(h.numVariables());
          return;
        }
        Field3D* fields[3] = {&flux->fluxX, &flux->fluxY, &flux->fluxZ};
        for (const auto& t : remote) {
          const int e = stage->state.elementIndex(t.face.cell);
          for (int d = 0; d < 3; ++d)
            for (int v = 0; v < h.numVariables(); ++v)
              for (int a = 0; a < h.reference().numFaceNodes(); ++a)
                fields[d]->var(v)(
                    h.reference().faceNodeIndices()(t.face.localFace, a), e) =
                    t.flux[d](a, v);
        }
        auto full = local_->rhsFromFluxes(stage->state, *w, *gradient, *flux,
                                          time, pStats);
        auto owned = h.extract(full.values());
        if (includeHyperbolic)
          result->values() += owned.values();
        else
          result = std::make_unique<AdaptiveField3D>(std::move(owned));
      });
  return std::move(*result);
}
AdaptiveField3D DistributedAdaptiveBR1ParabolicOperator3D::computeParabolicRHS(
    const AdaptiveField3D& u, double time,
    AdaptiveParabolicStatistics3D* stats) const {
  return assemble(u, time, false, nullptr, stats);
}
double DistributedAdaptiveBR1ParabolicOperator3D::estimateParabolicDt(
    const AdaptiveField3D& u, double cfl) const {
  const auto& h = *hyperbolic_;
  auto stage = h.prepare(u);
  double dt = std::numeric_limits<double>::infinity();
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D distributed viscous CFL", [&] {
        if (!std::isfinite(cfl) || cfl <= 0)
          throw std::invalid_argument("Invalid distributed parabolic CFL");
        if (stage)
          dt = local_->estimateParabolicDt(stage->state, cfl);
      });
  return mpiAllReduceMin(dt, h.communicator());
}
double DistributedAdaptiveBR1ParabolicOperator3D::jointDt(
    const AdaptiveField3D& u, double cfl, double cflV) const {
  const auto& h = *hyperbolic_;
  auto stage = h.prepare(u);
  double dt = std::numeric_limits<double>::infinity();
  adaptiveMPICollectiveTry3D(
      h.communicator(), "AMR3D fused hyperbolic/parabolic CFL", [&] {
        if (!std::isfinite(cfl) || cfl <= 0 || !std::isfinite(cflV) ||
            cflV <= 0)
          throw std::invalid_argument("Invalid AMR3D CFL pair");
        if (stage) {
          const double a = h.localHyperbolicDt(*stage, cfl),
                       b = local_->estimateParabolicDt(stage->state, cflV);
          dt = std::min(a, b);
        }
      });
  return mpiAllReduceMin(dt, h.communicator());
}
DistributedAdaptiveHyperbolicParabolicOperator3D::
    DistributedAdaptiveHyperbolicParabolicOperator3D(
        std::shared_ptr<DistributedAdaptiveBR1ParabolicOperator3D> p)
    : parabolic_(std::move(p)) {
  if (!parabolic_)
    throw std::invalid_argument("Missing distributed adaptive BR1");
}
AdaptiveField3D DistributedAdaptiveHyperbolicParabolicOperator3D::computeRHS(
    const AdaptiveField3D& u, double t, AdaptiveRHSStatistics3D* stats,
    AdaptiveParabolicStatistics3D* parabolicStats) const {
  return parabolic_->assemble(u, t, true, stats, parabolicStats);
}
AdaptiveField3D
DistributedAdaptiveHyperbolicParabolicOperator3D::computeParabolicRHS(
    const AdaptiveField3D& u, double t,
    AdaptiveParabolicStatistics3D* stats) const {
  return parabolic_->computeParabolicRHS(u, t, stats);
}
double DistributedAdaptiveHyperbolicParabolicOperator3D::estimateHyperbolicDt(
    const AdaptiveField3D& u, double cfl) const {
  return hyperbolicOperator().estimateHyperbolicDt(u, cfl);
}
double DistributedAdaptiveHyperbolicParabolicOperator3D::estimateParabolicDt(
    const AdaptiveField3D& u, double cfl) const {
  return parabolic_->estimateParabolicDt(u, cfl);
}
double
DistributedAdaptiveHyperbolicParabolicOperator3D::estimateHyperbolicParabolicDt(
    const AdaptiveField3D& u, double cfl, double cflV) const {
  return parabolic_->jointDt(u, cfl, cflV);
}
} // namespace dgsem
