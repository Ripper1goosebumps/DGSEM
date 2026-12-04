#include "dgsem/operators/3d/distributed_adaptive_spatial_operator_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace dgsem {
namespace {
namespace mpi = amr_mpi3d;
}
struct DistributedAdaptiveDGSpatialOperator3D::Storage {
  mpi::Communicator comm;
  OrthonormalLegendre3D ref;
  DistributedLocalLeafForest3D forest;
  AdaptiveLeafLayout3D owned;
  std::shared_ptr<HyperbolicEquation3D> equation;
  std::shared_ptr<AdaptiveDGSpatialOperator3D> engine;
  std::unique_ptr<AdaptiveLeafGeometry3D> emptyGeometry;
  std::unique_ptr<AdaptiveMPITraceExchange3D> trace;
  Eigen::MatrixXd jac;
  std::vector<int> indices;
  double localVolume = 0, volume = 0;
  Storage(OrthonormalLegendre3D r, const Mesh3D& roots,
          DistributedLocalLeafForest3D f,
          std::shared_ptr<HyperbolicEquation3D> e,
          std::shared_ptr<HyperbolicNumericalFlux3D> flux,
          std::shared_ptr<HyperbolicBoundaryRegistry3D> boundary,
          std::shared_ptr<VolumeIntegral3D> v, SourceTermFunction3D source,
          MPI_Comm c, std::size_t chunk)
      : comm(c), ref(std::move(r)), forest(std::move(f)),
        owned(forest.ownedLayout()), equation(std::move(e)) {
    adaptiveMPICollectiveTry3D(
        comm.get(), "AMR3D distributed operator setup", [&] {
          if (!equation || !flux || !boundary || !v ||
              forest.rank() != mpi::rank(comm.get()) ||
              forest.size() != mpi::size(comm.get()) ||
              forest.numRoots() !=
                  static_cast<std::size_t>(roots.numElements()))
            throw std::invalid_argument(
                "Invalid distributed AMR3D operator configuration");
          boundary->validateForEquation(*equation);
        });
    const auto signatures = mpi::gatherWords(
        {static_cast<std::uint64_t>(ref.degree()),
         static_cast<std::uint64_t>(equation->numVars()), forest.numRoots(),
         forest.numGlobalLeaves(), forest.ownedCells().size()},
        comm.get());
    adaptiveMPICollectiveTry3D(
        comm.get(), "AMR3D distributed operator agreement", [&] {
          std::uint64_t count = 0;
          for (int p = 0; p < forest.size(); ++p) {
            for (int a = 0; a < 4; ++a)
              if (signatures[5 * p + a] != signatures[a])
                throw std::invalid_argument(
                    "AMR3D discretization differs across ranks");
            count += signatures[5 * p + 4];
          }
          if (count != forest.numGlobalLeaves())
            throw std::invalid_argument("AMR3D global leaf count mismatch");
        });
    (void)distributedMortonPartition3D(forest.numRoots(), forest.ownedCells(),
                                       comm.get());
    OctForestConnectivity3D connections;
    adaptiveMPICollectiveTry3D(
        comm.get(), "AMR3D local geometry and plans", [&] {
          connections =
              OctForestConnectivityBuilder3D(roots.topology())
                  .buildLocal(forest.knownLayout(), [&](const CellId3D& id) {
                    return forest.owns(id);
                  });
          std::vector<CellId3D> cells = forest.ownedCells();
          cells.insert(cells.end(), forest.faceGhostCells().begin(),
                       forest.faceGhostCells().end());
          std::sort(cells.begin(), cells.end());
          AdaptiveLeafLayout3D known(forest.numRoots(), cells);
          AdaptiveLeafGeometry3D geometry(
              known, buildAdaptiveCellGeometry3D(roots, cells, ref));
          if (!forest.ownedCells().empty()) {
            std::vector<bool> owns;
            for (const auto& id : cells)
              owns.push_back(forest.owns(id));
            engine = std::shared_ptr<AdaptiveDGSpatialOperator3D>(
                new AdaptiveDGSpatialOperator3D(
                    ref, std::move(geometry), connections, equation, flux,
                    boundary, v, source, std::move(owns)));
            for (const auto& id : owned.leafCells())
              indices.push_back(engine->layout().elementIndex(id));
          } else
            emptyGeometry = std::make_unique<AdaptiveLeafGeometry3D>(
                AdaptiveLeafLayout3D(forest.numRoots(),
                                     std::vector<CellId3D>{}),
                buildAdaptiveCellGeometry3D(roots, {}, ref));
          jac.resize(ref.numNodes(), owned.numElements());
          for (int e = 0; e < owned.numElements(); ++e)
            jac.col(e) = engine->geometry().elements().jacobian.col(indices[e]);
          localVolume = (ref.weights().transpose() * jac).sum();
        });
    volume = mpiAllReduceSum(localVolume, comm.get());
    trace = std::make_unique<AdaptiveMPITraceExchange3D>(
        ref, forest, connections, equation->numVars(), comm.get(), chunk);
  }
  void validate(const AdaptiveField3D& u) const {
    if (u.layout() != owned || u.numVars() != equation->numVars() ||
        u.numNodesPerElement() != ref.numNodes())
      throw std::invalid_argument(
          "Distributed AMR3D owned state shape/layout mismatch");
    for (int v = 0; v < u.numVars(); ++v)
      if (!u.var(v).allFinite())
        throw std::invalid_argument("Distributed AMR3D nonfinite owned state");
  }
  AdaptiveField3D knownState(const AdaptiveField3D& u) const {
    AdaptiveField3D result(u.numVars(), ref.numNodes(), engine->layout());
    for (int v = 0; v < u.numVars(); ++v) {
      result.var(v).setConstant(u.var(v)(0, 0));
      for (int e = 0; e < u.numElements(); ++e)
        result.var(v).col(indices[e]) = u.var(v).col(e);
    }
    return result;
  }
};
DistributedAdaptiveDGSpatialOperator3D::DistributedAdaptiveDGSpatialOperator3D(
    OrthonormalLegendre3D r, const Mesh3D& roots,
    DistributedLocalLeafForest3D f, std::shared_ptr<HyperbolicEquation3D> e,
    std::shared_ptr<HyperbolicNumericalFlux3D> flux,
    std::shared_ptr<HyperbolicBoundaryRegistry3D> b,
    std::shared_ptr<VolumeIntegral3D> v, SourceTermFunction3D source,
    MPI_Comm comm, std::size_t chunk)
    : storage_(std::make_unique<Storage>(
          std::move(r), roots, std::move(f), std::move(e), std::move(flux),
          std::move(b), std::move(v), std::move(source), comm, chunk)) {}
DistributedAdaptiveDGSpatialOperator3D::
    ~DistributedAdaptiveDGSpatialOperator3D() = default;
MPI_Comm DistributedAdaptiveDGSpatialOperator3D::communicator() const noexcept {
  return storage_->comm.get();
}
const OrthonormalLegendre3D&
DistributedAdaptiveDGSpatialOperator3D::reference() const noexcept {
  return storage_->ref;
}
const HyperbolicEquation3D&
DistributedAdaptiveDGSpatialOperator3D::equation() const noexcept {
  return *storage_->equation;
}
const DistributedLocalLeafForest3D&
DistributedAdaptiveDGSpatialOperator3D::forest() const noexcept {
  return storage_->forest;
}
const AdaptiveLeafLayout3D&
DistributedAdaptiveDGSpatialOperator3D::layout() const noexcept {
  return storage_->owned;
}
const Eigen::MatrixXd&
DistributedAdaptiveDGSpatialOperator3D::ownedJacobians() const noexcept {
  return storage_->jac;
}
int DistributedAdaptiveDGSpatialOperator3D::numVariables() const noexcept {
  return equation().numVars();
}
int DistributedAdaptiveDGSpatialOperator3D::numElements() const noexcept {
  return layout().numElements();
}
double DistributedAdaptiveDGSpatialOperator3D::domainVolume() const noexcept {
  return storage_->volume;
}
std::size_t
DistributedAdaptiveDGSpatialOperator3D::numFaceMessages() const noexcept {
  return storage_->trace->numReceiveFaces();
}
const AdaptiveLeafGeometry3D&
DistributedAdaptiveDGSpatialOperator3D::localGeometry() const noexcept {
  return storage_->engine ? storage_->engine->geometry()
                          : *storage_->emptyGeometry;
}
int DistributedAdaptiveDGSpatialOperator3D::localKnownIndex(int e) const {
  if (e < 0 || e >= numElements())
    throw std::out_of_range("AMR3D owned element index");
  return storage_->indices[e];
}
std::shared_ptr<const AdaptiveDGSpatialOperator3D>
DistributedAdaptiveDGSpatialOperator3D::localOperator() const {
  return storage_->engine;
}
const AdaptiveMPITraceExchange3D&
DistributedAdaptiveDGSpatialOperator3D::exchange() const {
  return *storage_->trace;
}
AdaptiveField3D DistributedAdaptiveDGSpatialOperator3D::sample(
    const std::function<Eigen::VectorXd(double, double, double)>& f) const {
  std::unique_ptr<AdaptiveField3D> result;
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D distributed initializer", [&] {
        if (!f)
          throw std::invalid_argument("Missing AMR3D initializer");
        result = std::make_unique<AdaptiveField3D>(
            numVariables(), reference().numNodes(), layout());
        const auto& g = localGeometry().elements();
        for (int e = 0; e < numElements(); ++e)
          for (int q = 0; q < reference().numNodes(); ++q) {
            const int k = localKnownIndex(e);
            const auto v = f(g.x(q, k), g.y(q, k), g.z(q, k));
            if (v.size() != numVariables() || !v.allFinite())
              throw std::invalid_argument("Invalid AMR3D initializer output");
            for (int a = 0; a < numVariables(); ++a)
              result->var(a)(q, e) = v(a);
          }
      });
  return std::move(*result);
}
std::unique_ptr<DistributedAdaptiveDGSpatialOperator3D::Stage>
DistributedAdaptiveDGSpatialOperator3D::prepare(
    const AdaptiveField3D& u) const {
  std::unique_ptr<Stage> stage;
  Eigen::VectorXd rawOwned;
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D stage validation/raw indicator", [&] {
        storage_->validate(u);
        rawOwned.resize(numElements());
        if (storage_->engine) {
          auto known = storage_->knownState(u);
          auto raw = storage_->engine->rawBlendingWeights(known);
          for (int e = 0; e < numElements(); ++e)
            rawOwned(e) = raw(localKnownIndex(e));
          Eigen::MatrixXd means =
              Eigen::MatrixXd::Zero(numVariables(), known.numElements());
          stage.reset(
              new Stage{std::move(known), std::move(means), std::move(raw)});
        }
      });
  const auto remote = exchange().exchangeState(u, ownedJacobians(), rawOwned);
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D stage halo installation", [&] {
        if (!stage)
          return;
        std::vector<bool> seen(stage->state.numElements(), false);
        for (const auto& t : remote) {
          int e = stage->state.elementIndex(t.face.cell);
          if (!seen[e]) {
            stage->means.col(e) = t.mean;
            stage->alpha(e) = t.rawAlpha;
            for (int v = 0; v < numVariables(); ++v)
              stage->state.var(v).col(e).setConstant(t.mean(v));
            seen[e] = true;
          }
        }
        for (const auto& t : remote) {
          int e = stage->state.elementIndex(t.face.cell);
          for (int v = 0; v < numVariables(); ++v)
            for (int a = 0; a < reference().numFaceNodes(); ++a)
              stage->state.var(v)(
                  reference().faceNodeIndices()(t.face.localFace, a), e) =
                  t.values(a, v);
        }
        for (const auto& id : forest().faceGhostCells())
          if (!seen[stage->state.elementIndex(id)])
            throw std::invalid_argument("AMR3D missing ghost face packet");
        stage->alpha = storage_->engine->smoothBlendingWeights(stage->alpha);
      });
  return stage;
}
AdaptiveField3D
DistributedAdaptiveDGSpatialOperator3D::extract(const Field3D& known) const {
  AdaptiveField3D result(numVariables(), reference().numNodes(), layout());
  for (int e = 0; e < numElements(); ++e)
    for (int v = 0; v < numVariables(); ++v)
      result.var(v).col(e) = known.var(v).col(localKnownIndex(e));
  return result;
}
AdaptiveField3D DistributedAdaptiveDGSpatialOperator3D::localRHS(
    const Stage& stage, double time, AdaptiveRHSStatistics3D* stats) const {
  auto rhs = storage_->engine->assemble(stage.state, stage.alpha, time, stats,
                                        &stage.means);
  if (stats) {
    stats->alphaMin = 1;
    stats->alphaMax = 0;
    stats->alphaMean = 0;
    stats->activeBlendedElements = 0;
    for (int e = 0; e < numElements(); ++e) {
      double a = stage.alpha(localKnownIndex(e));
      stats->alphaMin = std::min(stats->alphaMin, a);
      stats->alphaMax = std::max(stats->alphaMax, a);
      stats->alphaMean += a;
      stats->activeBlendedElements += a > 0;
    }
    stats->alphaMean /= numElements();
  }
  return extract(rhs.values());
}
AdaptiveField3D DistributedAdaptiveDGSpatialOperator3D::computeRHS(
    const AdaptiveField3D& u, double time,
    AdaptiveRHSStatistics3D* stats) const {
  auto stage = prepare(u);
  std::unique_ptr<AdaptiveField3D> result;
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D distributed hyperbolic assembly", [&] {
        if (!std::isfinite(time))
          throw std::invalid_argument("Nonfinite AMR3D stage time");
        if (stage)
          result =
              std::make_unique<AdaptiveField3D>(localRHS(*stage, time, stats));
        else {
          result = std::make_unique<AdaptiveField3D>(
              numVariables(), reference().numNodes(), layout());
          if (stats)
            *stats = {};
        }
      });
  return std::move(*result);
}
Eigen::VectorXd DistributedAdaptiveDGSpatialOperator3D::computeBlendingWeights(
    const AdaptiveField3D& u) const {
  auto stage = prepare(u);
  Eigen::VectorXd result;
  adaptiveMPICollectiveTry3D(communicator(), "AMR3D blending result", [&] {
    result.resize(numElements());
    if (stage)
      for (int e = 0; e < numElements(); ++e)
        result(e) = stage->alpha(localKnownIndex(e));
  });
  return result;
}
Eigen::VectorXd DistributedAdaptiveDGSpatialOperator3D::integral(
    const AdaptiveField3D& u) const {
  std::vector<double> local(numVariables(), 0);
  adaptiveMPICollectiveTry3D(communicator(), "AMR3D distributed integral", [&] {
    storage_->validate(u);
    for (int e = 0; e < numElements(); ++e)
      for (int v = 0; v < numVariables(); ++v)
        local[v] += (reference().weights().array() *
                     ownedJacobians().col(e).array() * u.var(v).col(e).array())
                        .sum();
  });
  const auto global = mpi::reduceVector(local, communicator());
  return Eigen::Map<const Eigen::VectorXd>(global.data(), global.size());
}
double
DistributedAdaptiveDGSpatialOperator3D::localHyperbolicDt(const Stage& stage,
                                                          double cfl) const {
  return storage_->engine->estimateDt(stage.state, cfl, &stage.means);
}
double DistributedAdaptiveDGSpatialOperator3D::estimateHyperbolicDt(
    const AdaptiveField3D& u, double cfl) const {
  auto stage = prepare(u);
  double dt = std::numeric_limits<double>::infinity();
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D distributed hyperbolic CFL", [&] {
        if (!std::isfinite(cfl) || cfl <= 0)
          throw std::invalid_argument("Invalid AMR3D CFL");
        if (stage)
          dt = localHyperbolicDt(*stage, cfl);
      });
  return mpiAllReduceMin(dt, communicator());
}
AdaptiveErrorNorms3D DistributedAdaptiveDGSpatialOperator3D::errorNorms(
    const AdaptiveField3D& u,
    const std::function<Eigen::VectorXd(double, double, double)>& exact,
    int degree) const {
  return transformedErrorNorms(u, exact, {}, numVariables(), degree);
}
AdaptiveErrorNorms3D
DistributedAdaptiveDGSpatialOperator3D::transformedErrorNorms(
    const AdaptiveField3D& u,
    const std::function<Eigen::VectorXd(double, double, double)>& exact,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& transform,
    int components, int degree) const {
  adaptiveMPICollectiveTry3D(communicator(), "AMR3D observable shape", [&] {
    if (components < 1 || (!transform && components != numVariables()) ||
        degree < 0)
      throw std::invalid_argument("Invalid AMR3D observable shape/degree.");
  });
  const auto signatures =
      mpi::gatherWords({std::uint64_t(components), std::uint64_t(degree),
                        std::uint64_t(bool(transform))},
                       communicator());
  for (int p = 0; p < mpi::size(communicator()); ++p)
    if (signatures[3 * p] != std::uint64_t(components) ||
        signatures[3 * p + 1] != std::uint64_t(degree) ||
        signatures[3 * p + 2] != std::uint64_t(bool(transform)))
      throw std::invalid_argument(
          "AMR3D analysis settings differ across ranks.");
  AdaptiveErrorNorms3D result{Eigen::VectorXd::Zero(components),
                              Eigen::VectorXd::Zero(components),
                              degree ? degree : 2 * reference().degree() + 3};
  std::vector<double> squares(components, 0), maxima(components, 0);
  adaptiveMPICollectiveTry3D(
      communicator(), "AMR3D distributed error analysis", [&] {
        storage_->validate(u);
        if (!exact || result.analysisDegree < reference().degree())
          throw std::invalid_argument("Invalid AMR3D exact/analysis degree");
        if (storage_->engine) {
          auto known = storage_->knownState(u);
          auto local = storage_->engine->transformedErrorNorms(
              known, exact, transform, components, degree);
          for (int v = 0; v < components; ++v) {
            squares[v] =
                local.rmsL2(v) * local.rmsL2(v) * storage_->localVolume;
            maxima[v] = local.linf(v);
          }
        }
      });
  const auto summed = mpi::reduceVector(squares, communicator()),
             largest = mpi::reduceVector(maxima, communicator(), true);
  for (int v = 0; v < components; ++v) {
    result.rmsL2(v) = std::sqrt(summed[v] / domainVolume());
    result.linf(v) = largest[v];
  }
  return result;
}
} // namespace dgsem
