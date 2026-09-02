#include "dgsem/core/2d/quad/cartesian_quad_mesh_2d.hpp"
#include "dgsem/core/2d/quad/hohq_mesh_reader_2d.hpp"
#include "dgsem/core/2d/amr/dgsem_amr_transfer_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/equations/2d/euler_2d.hpp"
#include "dgsem/equations/2d/navier_stokes_2d.hpp"
#include "dgsem/operators/2d/adaptive_br1_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/adaptive_spatial_operator_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <memory>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void testDistributedHohqMeshRead(
    const dgsem::MPIEnvironment& mpi) {
  const std::filesystem::path path =
      std::filesystem::path(DGSEM_SOURCE_DIR) /
      "examples/2d/mesh/data/hohq_curved_quad.mesh";
  const dgsem::CurvilinearQuadMeshData2D data =
      dgsem::readHohqMeshDistributed2D(path, mpi.communicator());
  require(data.geometryDegree == 4 && data.cornerPoints.size() == 4 &&
              data.elements.size() == 1 &&
              data.topology.numElements == 1 &&
              data.topology.numFaces == 4 &&
              data.topology.numGlobalNodes == 4 &&
              !data.curvedFaces.empty(),
          "Collective MPI-IO HOHQMesh read returned invalid mesh data.");
}

dgsem::AMRConfig2D amrConfig() {
  dgsem::AMRConfig2D config;
  config.minLevel = 0;
  config.maxLevel = 2;
  config.interval = 1;
  return config;
}

dgsem::Field2D extractOwnedField(
    const dgsem::AdaptiveField2D& globalField,
    const dgsem::DistributedLeafDirectory2D& directory) {
  if (directory.numLocalLeaves() == 0) {
    return {};
  }
  dgsem::Field2D local(globalField.numVars(),
                       globalField.numNodesPerElement(),
                       directory.numLocalLeaves());
  for (const dgsem::DistributedLeafRecord2D& leaf :
       directory.localRecords()) {
    for (int variable = 0; variable < globalField.numVars(); ++variable) {
      local.var(variable).col(leaf.ownerLocalIndex) =
          globalField.var(variable).col(leaf.globalLeafIndex);
    }
  }
  return local;
}

double compareOwnedRhs(
    const dgsem::Field2D& localRhs,
    const dgsem::AdaptiveField2D& serialRhs,
    const dgsem::DistributedLeafDirectory2D& directory) {
  double maximum = 0.0;
  for (const dgsem::DistributedLeafRecord2D& leaf :
       directory.localRecords()) {
    for (int variable = 0; variable < serialRhs.numVars(); ++variable) {
      maximum = std::max(
          maximum,
          (localRhs.var(variable).col(leaf.ownerLocalIndex) -
           serialRhs.var(variable).col(leaf.globalLeafIndex))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  return maximum;
}

double compareOwnedField(
    const dgsem::Field2D& localField,
    const dgsem::Field2D& globalField,
    const dgsem::DistributedLeafDirectory2D& directory) {
  double maximum = 0.0;
  for (const dgsem::DistributedLeafRecord2D& leaf :
       directory.localRecords()) {
    for (int variable = 0; variable < globalField.numVars();
         ++variable) {
      maximum = std::max(
          maximum,
          (localField.var(variable).col(leaf.ownerLocalIndex) -
           globalField.var(variable).col(leaf.globalLeafIndex))
              .cwiseAbs()
              .maxCoeff());
    }
  }
  return maximum;
}

double localIntegral(
    const dgsem::Field2D& localField,
    const dgsem::AdaptiveLeafGeometry2D& globalGeometry,
    const dgsem::DistributedLeafDirectory2D& directory,
    const dgsem::OrthonormalLegendre2D& reference,
    int variable) {
  double integral = 0.0;
  for (const dgsem::DistributedLeafRecord2D& leaf :
       directory.localRecords()) {
    integral +=
        (reference.weights().array() *
         globalGeometry.elements().jacobian.col(leaf.globalLeafIndex).array() *
         localField.var(variable).col(leaf.ownerLocalIndex).array())
            .sum();
  }
  return integral;
}

void runSerialDistributedComparison(
    const dgsem::MPIEnvironment& mpi,
    std::shared_ptr<dgsem::VolumeIntegral2D> volumeIntegral) {
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation2D>(
      Eigen::Vector2d(0.7, -0.2));
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary,
      std::move(volumeIntegral));

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  dgsem::AdaptiveField2D empty(1, reference.numNodes(), forest);
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig());
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(std::move(forest), std::move(empty));
  require(!state.connectivity().interfaces.empty() &&
              !state.connectivity().mortars.empty(),
          "Distributed spatial fixture must contain interfaces and mortars.");

  dgsem::AdaptiveField2D globalState(
      1, reference.numNodes(), state.solution().layout());
  for (int element = 0; element < globalState.numElements(); ++element) {
    for (int node = 0; node < globalState.numNodesPerElement(); ++node) {
      const double x = state.geometry().elements().x(node, element);
      const double y = state.geometry().elements().y(node, element);
      globalState.var(0)(node, element) =
          0.8 + 0.13 * element + 0.2 * std::sin(1.3 * x) -
          0.1 * std::cos(0.7 * y) + 0.03 * x * y;
    }
  }
  const dgsem::AdaptiveField2D serialRhs = spatial.computeHyperbolicRHS(
      globalState, state.geometry(), state.connectivity());

  // Isolate one mortar to exercise a genuine topology-only halo. In the full
  // periodic fixture its two fine leaves also share another face, so that
  // third leaf is correctly promoted to a face ghost instead.
  if (mpi.size() > 1) {
    const dgsem::AdaptiveMortar2D& mortar =
        state.connectivity().mortars.front();
    std::vector<int> haloOwners(
        static_cast<std::size_t>(globalState.numElements()), 0);
    haloOwners[static_cast<std::size_t>(globalState.layout().elementIndex(
        mortar.coarse.cell))] = 0;
    haloOwners[static_cast<std::size_t>(globalState.layout().elementIndex(
        mortar.fineFaces[0].cell))] = 0;
    haloOwners[static_cast<std::size_t>(globalState.layout().elementIndex(
        mortar.fineFaces[1].cell))] = 1;
    const dgsem::DistributedLeafCatalog2D haloCatalog(
        globalState.layout(), mpi.size(), std::move(haloOwners));
    dgsem::QuadForestConnectivity2D haloConnectivity;
    haloConnectivity.mortars.push_back(mortar);
    const dgsem::DistributedLeafDirectory2D haloDirectory(
        haloCatalog, haloConnectivity, mpi.rank(), mpi.size());
    const int globalHaloLeaves = static_cast<int>(dgsem::mpiAllReduceSum(
        static_cast<double>(haloDirectory.numHaloLeaves()),
        mpi.communicator()));
    require(globalHaloLeaves > 0,
            "Distributed mortar fixture must persist a topology-only halo.");
    for (const dgsem::HaloLeafRecord2D& halo :
         haloDirectory.haloRecords()) {
      require(haloDirectory.isHalo(halo.cell) &&
                  !haloDirectory.owns(halo.cell) &&
                  !haloDirectory.isGhost(halo.cell) &&
                  haloDirectory.ownerOf(halo.cell) == halo.ownerRank,
              "Persistent topology halo directory metadata is inconsistent.");
    }
  }
  const dgsem::DistributedLeafDirectory2D directory(
      globalState.layout(), state.connectivity(), mpi.rank(), mpi.size());
  const dgsem::AdaptiveMPITraceExchangeCache2D exchange(
      directory, reference, mpi.communicator());
  const dgsem::Field2D localState =
      extractOwnedField(globalState, directory);
  const dgsem::Field2D distributedRhs =
      spatial.computeDistributedHyperbolicRHS(
          localState, state.geometry(), state.connectivity(), directory,
          exchange);

  const double globalDifference = dgsem::mpiAllReduceMax(
      compareOwnedRhs(distributedRhs, serialRhs, directory),
      mpi.communicator());
  require(globalDifference < 3.0e-12,
          "Distributed adaptive RHS must match the serial AMR RHS.");

  const double globalResidualIntegral = dgsem::mpiAllReduceSum(
      localIntegral(distributedRhs, state.geometry(), directory, reference,
                    0),
      mpi.communicator());
  require(std::abs(globalResidualIntegral) < 2.0e-11,
          "Distributed periodic adaptive RHS must be globally conservative.");

  dgsem::AdaptiveField2D constant(
      1, reference.numNodes(), state.solution().layout());
  constant.var(0).setConstant(1.75);
  const dgsem::Field2D localConstant = extractOwnedField(constant, directory);
  const dgsem::Field2D constantRhs =
      spatial.computeDistributedHyperbolicRHS(
          localConstant, state.geometry(), state.connectivity(), directory,
          exchange);
  double localMaximum = 0.0;
  for (int variable = 0; variable < constantRhs.numVars(); ++variable) {
    localMaximum = std::max(
        localMaximum, constantRhs.var(variable).cwiseAbs().maxCoeff());
  }
  require(dgsem::mpiAllReduceMax(localMaximum, mpi.communicator()) <
              2.0e-11,
          "Distributed adaptive operator must preserve a constant state.");
}

void runEulerSerialDistributedComparison(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto numericalFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  const dgsem::AdaptiveDGSpatialOperator2D spatial(
      reference, equation, numericalFlux, boundary);

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  dgsem::AdaptiveField2D empty(4, reference.numNodes(), forest);
  const dgsem::AMRTransaction2D transaction(*rootMesh, reference,
                                             amrConfig());
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(std::move(forest), std::move(empty));
  dgsem::AdaptiveField2D globalState(
      4, reference.numNodes(), state.solution().layout());
  for (int element = 0; element < globalState.numElements(); ++element) {
    for (int node = 0; node < globalState.numNodesPerElement(); ++node) {
      const double x = state.geometry().elements().x(node, element);
      const double y = state.geometry().elements().y(node, element);
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0 + 0.02 * element + 0.03 * std::sin(x),
              0.25 + 0.02 * std::cos(y),
              -0.1 + 0.015 * std::sin(x + y),
              1.0 + 0.01 * element + 0.02 * std::cos(x - y));
      for (int variable = 0; variable < globalState.numVars(); ++variable) {
        globalState.var(variable)(node, element) = conservative(variable);
      }
    }
  }
  // Activate a high mode on one side of a rank boundary. Its conforming
  // neighbor lives on the other rank under the default Morton partition, so
  // matching the serial HG RHS exercises cross-rank alpha smoothing.
  if (globalState.numElements() > 2) {
    const Eigen::Vector4d perturbed = equation->primitiveToConservative(
        1.8, 0.25, -0.1, 1.7);
    for (int variable = 0; variable < globalState.numVars(); ++variable) {
      globalState.var(variable)(globalState.numNodesPerElement() - 1, 2) =
          perturbed(variable);
    }
  }

  // Positive p=3 DG face nodes can interpolate to a negative density on a
  // half mortar. This is the production failure mode seen by AGARD05.
  const dgsem::AdaptiveMortar2D& positivityMortar =
      state.connectivity().mortars.front();
  const int coarseElement = globalState.elementIndex(
      positivityMortar.coarse.cell);
  const Eigen::MatrixXi& faceNodeIndices = reference.faceNodeIndices();
  const std::array<double, 4> coarseFaceDensity = {
      0.01, 0.01, 1.0, 0.01};
  Eigen::MatrixXd coarseFaceState(reference.numFaceNodes(), 4);
  for (int faceNode = 0; faceNode < reference.numFaceNodes(); ++faceNode) {
    const Eigen::Vector4d conservative =
        equation->primitiveToConservative(
            coarseFaceDensity[static_cast<std::size_t>(faceNode)],
            0.0, 0.0, 1.0);
    const int volumeNode = faceNodeIndices(
        positivityMortar.coarse.localFace, faceNode);
    for (int variable = 0; variable < globalState.numVars(); ++variable) {
      globalState.var(variable)(volumeNode, coarseElement) =
          conservative(variable);
      coarseFaceState(faceNode, variable) = conservative(variable);
    }
  }
  const dgsem::DGSEMAMRTransfer2D mortarTransfer(reference);
  require((mortarTransfer.forwardLower() * coarseFaceState)
              .col(dgsem::EulerEquation2D::kDensityIndex)
              .minCoeff() < 0.0,
          "Distributed Euler mortar fixture must reproduce negative "
          "coarse-to-fine interpolation from positive DG nodes.");

  const dgsem::AdaptiveField2D serialRhs = spatial.computeHyperbolicRHS(
      globalState, state.geometry(), state.connectivity());
  const dgsem::DistributedLeafDirectory2D directory(
      globalState.layout(), state.connectivity(), mpi.rank(), mpi.size());
  const dgsem::AdaptiveMPITraceExchangeCache2D exchange(
      directory, reference, mpi.communicator());
  if (mpi.size() > 1) {
    int localRemoteMortars = 0;
    for (const dgsem::DistributedLeafNeighbor2D& neighbor :
         directory.remoteNeighbors()) {
      localRemoteMortars +=
          neighbor.relation !=
                  dgsem::DistributedLeafFaceRelation2D::kConforming
              ? 1
              : 0;
    }
    require(dgsem::mpiAllReduceSum(
                static_cast<double>(localRemoteMortars),
                mpi.communicator()) > 0.0,
            "Distributed Euler positivity fixture must cross an MPI mortar.");
  }
  const dgsem::Field2D localState =
      extractOwnedField(globalState, directory);
  const dgsem::Field2D distributedRhs =
      spatial.computeDistributedHyperbolicRHS(
          localState, state.geometry(), state.connectivity(), directory,
          exchange);

  const double globalDifference = dgsem::mpiAllReduceMax(
      compareOwnedRhs(distributedRhs, serialRhs, directory),
      mpi.communicator());
  require(globalDifference < 2.0e-11,
          "Distributed Euler AMR RHS must match the serial AMR RHS.");
  for (int variable = 0; variable < globalState.numVars(); ++variable) {
    const double globalResidualIntegral = dgsem::mpiAllReduceSum(
        localIntegral(distributedRhs, state.geometry(), directory,
                      reference, variable),
        mpi.communicator());
    require(std::abs(globalResidualIntegral) < 2.0e-10,
            "Distributed Euler AMR RHS must conserve every variable.");
  }

  const dgsem::AdaptiveDGSpatialOperator2D hgSpatial(
      reference, equation, numericalFlux, boundary,
      std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>());
  const dgsem::AdaptiveField2D serialHgRhs =
      hgSpatial.computeHyperbolicRHS(globalState, state.geometry(),
                                     state.connectivity());
  const dgsem::Field2D distributedHgRhs =
      hgSpatial.computeDistributedHyperbolicRHS(
          localState, state.geometry(), state.connectivity(), directory,
          exchange);
  const double globalHgDifference = dgsem::mpiAllReduceMax(
      compareOwnedRhs(distributedHgRhs, serialHgRhs, directory),
      mpi.communicator());
  require(globalHgDifference < 3.0e-11,
          "Distributed adaptive HG alpha smoothing/RHS must match serial.");
}

void runNavierStokesSerialDistributedComparison(
    const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(3);
  const auto rootMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      0.0, 2.0, 0.0, 1.0, 2, 1, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(1.4);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, 0.025, 0.72);
  auto boundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  const dgsem::AdaptiveBR1ParabolicOperator2D parabolic(
      reference, diffusion, boundary);

  dgsem::QuadForest2D forest(2);
  forest.refineUnbalanced(dgsem::CellId2D::root(0));
  dgsem::AdaptiveField2D empty(
      4, reference.numNodes(), forest);
  const dgsem::AMRTransaction2D transaction(
      *rootMesh, reference, amrConfig());
  dgsem::AdaptiveAMRState2D state =
      transaction.createInitialState(
          std::move(forest), std::move(empty));
  require(!state.connectivity().mortars.empty(),
          "Distributed BR1 fixture must contain a 2:1 mortar.");

  dgsem::AdaptiveField2D globalState(
      4, reference.numNodes(), state.solution().layout());
  for (int element = 0; element < globalState.numElements(); ++element) {
    for (int node = 0; node < globalState.numNodesPerElement(); ++node) {
      const double x = state.geometry().elements().x(node, element);
      const double y = state.geometry().elements().y(node, element);
      const Eigen::Vector4d conservative =
          equation->primitiveToConservative(
              1.0 + 0.04 * std::sin(1.1 * x - 0.3 * y) +
                  0.01 * element,
              0.25 + 0.06 * std::cos(0.8 * x + y),
              -0.12 + 0.05 * std::sin(x - 0.7 * y),
              1.0 + 0.03 * std::cos(0.6 * x - 0.4 * y));
      for (int variable = 0; variable < globalState.numVars();
           ++variable) {
        globalState.var(variable)(node, element) =
            conservative(variable);
      }
    }
  }

  const dgsem::ParabolicGradient2D serialGradient =
      parabolic.computeGradient(
          globalState, state.geometry(), state.connectivity(), 0.21);
  const dgsem::AdaptiveField2D serialRhs =
      parabolic.computeParabolicRHS(
          globalState, state.geometry(), state.connectivity(), 0.21);

  const dgsem::DistributedLeafDirectory2D directory(
      globalState.layout(), state.connectivity(), mpi.rank(), mpi.size());
  const dgsem::DistributedAdaptiveMeshStorage2D localMesh(
      state.geometry(), state.connectivity(), directory);
  const dgsem::AdaptiveMPITraceExchangeCache2D exchange(
      directory, reference, mpi.communicator());
  if (mpi.size() > 1) {
    int localRemoteMortars = 0;
    for (const dgsem::DistributedLeafNeighbor2D& neighbor :
         directory.remoteNeighbors()) {
      localRemoteMortars +=
          neighbor.relation !=
                  dgsem::DistributedLeafFaceRelation2D::kConforming
              ? 1
              : 0;
    }
    require(
        dgsem::mpiAllReduceSum(
            static_cast<double>(localRemoteMortars),
            mpi.communicator()) > 0.0,
        "Distributed BR1 fixture must place a mortar across MPI ranks.");
  }

  const dgsem::Field2D localState =
      extractOwnedField(globalState, directory);
  const dgsem::ParabolicGradient2D distributedGradient =
      parabolic.computeDistributedGradient(
          localState, localMesh, directory, exchange, 0.21);
  const double gradientDifference = dgsem::mpiAllReduceMax(
      std::max(
          compareOwnedField(
              distributedGradient.dWdx(), serialGradient.dWdx(),
              directory),
          compareOwnedField(
              distributedGradient.dWdy(), serialGradient.dWdy(),
              directory)),
      mpi.communicator());
  require(
      gradientDifference < 2.0e-11,
      "Distributed adaptive BR1 gradient must match serial AMR.");

  const dgsem::Field2D distributedRhs =
      parabolic.computeDistributedParabolicRHS(
          localState, localMesh, directory, exchange, 0.21);
  const double rhsDifference = dgsem::mpiAllReduceMax(
      compareOwnedRhs(distributedRhs, serialRhs, directory),
      mpi.communicator());
  require(rhsDifference < 4.0e-11,
          "Distributed adaptive BR1 RHS must match serial AMR.");
  for (int variable = 0; variable < globalState.numVars(); ++variable) {
    const double globalResidualIntegral = dgsem::mpiAllReduceSum(
        localIntegral(distributedRhs, state.geometry(), directory,
                      reference, variable),
        mpi.communicator());
    require(
        std::abs(globalResidualIntegral) < 3.0e-10,
        "Distributed periodic BR1 RHS must conserve every variable.");
  }

  const Eigen::Vector4d constantConservative =
      equation->primitiveToConservative(1.0, 0.2, -0.1, 1.0);
  dgsem::AdaptiveField2D constant(
      4, reference.numNodes(), state.solution().layout());
  for (int variable = 0; variable < constant.numVars(); ++variable) {
    constant.var(variable).setConstant(
        constantConservative(variable));
  }
  const dgsem::Field2D localConstant =
      extractOwnedField(constant, directory);
  const dgsem::Field2D constantRhs =
      parabolic.computeDistributedParabolicRHS(
          localConstant, localMesh, directory, exchange);
  double localMaximum = 0.0;
  for (int variable = 0; variable < constantRhs.numVars(); ++variable) {
    localMaximum = std::max(
        localMaximum,
        constantRhs.var(variable).cwiseAbs().maxCoeff());
  }
  require(
      dgsem::mpiAllReduceMax(localMaximum, mpi.communicator()) <
          3.0e-11,
      "Distributed adaptive BR1 must preserve a constant state.");
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  testDistributedHohqMeshRead(mpi);
  runSerialDistributedComparison(
      mpi, std::make_shared<dgsem::StandardVolumeIntegral2D>());
  runSerialDistributedComparison(
      mpi, std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
               std::make_shared<dgsem::CentralVolumeFlux2D>()));
  runEulerSerialDistributedComparison(mpi);
  runNavierStokesSerialDistributedComparison(mpi);
  return 0;
}
