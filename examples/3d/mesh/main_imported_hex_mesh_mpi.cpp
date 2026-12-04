#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class ExtrapolationBoundary3D final
    : public dgsem::HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "ExtrapolationBoundary3D"; }
  void validateForEquation(
      const dgsem::HyperbolicEquation3D&) const override {}
  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation3D&,
      const dgsem::HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd& interiorState, double) const override {
    return interiorState;
  }
};

double maxAbs(const dgsem::Field3D& field) {
  double result = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    if (field.var(variable).size() > 0) {
      result = std::max(result,
                        field.var(variable).cwiseAbs().maxCoeff());
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  if (argc < 2 || argc > 3) {
    if (mpi.isRoot()) {
      std::cerr << "Usage: " << argv[0]
                << " <DGSEM_HEX_MESH_V1 file> [solution_degree]\n";
    }
    return 2;
  }
  const std::filesystem::path path(argv[1]);
  const int solutionDegree = argc == 3 ? std::stoi(argv[2]) : 3;
  if (solutionDegree < 1) {
    throw std::invalid_argument("Solution degree must be positive.");
  }

  const dgsem::OrthonormalLegendre3D reference(solutionDegree);
  const dgsem::ExternalHexMeshData3D imported =
      dgsem::readExternalHexMeshDistributed3D(path, mpi.communicator());
  const auto globalMesh = imported.buildMesh(reference);
  if (globalMesh->numElements() < mpi.size()) {
    throw std::invalid_argument(
        "Imported mesh validation requires at least one element per rank.");
  }
  const dgsem::HexMeshQualityReport3D meshQuality =
      dgsem::analyzeHexMeshQuality3D(*globalMesh, reference);
  const std::vector<int> owners =
      dgsem::buildBalancedGraphElementOwners3D(globalMesh->topology(),
                                               mpi.size());
  const dgsem::GraphPartitionQuality3D partitionQuality =
      dgsem::analyzeGraphPartition3D(globalMesh->topology(), owners,
                                     mpi.size());
  const dgsem::StaticElementPartition3D partition(owners, mpi.rank(),
                                                   mpi.size());
  const dgsem::StaticLocalMesh3D localMesh =
      dgsem::buildStaticLocalMesh3D(*globalMesh, partition, reference);
  const dgsem::MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, reference, mpi.communicator());
  auto equation = std::make_shared<dgsem::LinearAdvectionEquation3D>(
      Eigen::Vector3d(0.7, -0.4, 0.2));
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  const auto extrapolation = std::make_shared<ExtrapolationBoundary3D>();
  std::set<std::string> physicalBoundaryNames;
  for (const std::string& name : localMesh.mesh().faceBoundaryNames()) {
    if (!name.empty() && name.rfind("mpi_", 0) != 0) {
      physicalBoundaryNames.insert(name);
    }
  }
  for (const std::string& name : physicalBoundaryNames) {
    boundary->registerBoundary(name, extrapolation);
  }
  dgsem::DGSpatialOperator3D spatial(
      reference, localMesh.meshPtr(), equation, flux, boundary);
  const dgsem::Field3D constant = spatial.sampleScalar(
      [](double, double, double) { return 1.0; });
  const double freeStreamResidual = dgsem::mpiAllReduceMax(
      maxAbs(spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          constant, 0.0, localMesh, exchangeCache)),
      mpi.communicator());

  if (mpi.isRoot()) {
    std::cout << "DGSEM 3D external conforming hexahedron MPI validation\n"
              << "Mesh file                 : " << path << '\n'
              << "Format                    : DGSEM_HEX_MESH_V1\n"
              << "Geometry degree           : " << imported.geometryDegree
              << '\n'
              << "Solution degree           : " << solutionDegree << '\n'
              << "MPI ranks                 : " << mpi.size() << '\n'
              << "Partition                 : deterministic recursive graph BFS\n"
              << "Elements/rank range       : ["
              << partitionQuality.minimumElementsPerPart << ", "
              << partitionQuality.maximumElementsPerPart << "]\n"
              << "Cut interior faces        : "
              << partitionQuality.cutInteriorFaces << '\n'
              << "Cut periodic pairs        : "
              << partitionQuality.cutPeriodicPairs << '\n'
              << "Communicating rank pairs  : "
              << partitionQuality.communicatingPartPairs << '\n';
    dgsem::writeHexMeshQualityReport3D(std::cout, meshQuality);
    std::cout << std::scientific << std::setprecision(6)
              << "Linear free-stream residual: " << freeStreamResidual
              << '\n';
  }
  return meshQuality.valid() && freeStreamResidual < 1.0e-8 ? 0 : 1;
}
