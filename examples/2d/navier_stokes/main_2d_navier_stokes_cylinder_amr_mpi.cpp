#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kPrandtlNumber = 0.72;
constexpr double kDensityInf = 1.0;
constexpr double kPressureInf = 1.0;
constexpr double kMachInf = 0.2;
constexpr double kCylinderRadius = 0.35;
constexpr double kCylinderDiameter = 2.0 * kCylinderRadius;
constexpr double kReynoldsDiameter = 100.0;
constexpr double kDefaultCfl = 0.5;
constexpr double kDefaultParabolicCfl = 0.5;
constexpr const char* kCylinderBoundaryName = "cylinder";
constexpr const char* kOutputBaseName =
    "dgsem2d_navier_stokes_cylinder_amr_mpi";

struct Configuration {
  int degree = 3;
  int mediumLevel = 1;
  int maximumLevel = 2;
  int minimumCylinderLevel = 1;
  int amrInterval = 10;
  int coarseningDelay = 5;
  int analysisInterval = 20;
  double mediumThreshold = 0.02;
  double maximumThreshold = 0.08;
  double cfl = kDefaultCfl;
  double parabolicCfl = kDefaultParabolicCfl;
  double endTime = 0.05;
  double absoluteTolerance = 1.0e-7;
  double relativeTolerance = 1.0e-7;
  double minimumTimeStep = 1.0e-12;
  double maximumTimeStep = std::numeric_limits<double>::infinity();
  double adaptiveSafetyFactor = 0.9;
  double adaptiveMinimumFactor = 0.2;
  double adaptiveMaximumFactor = 5.0;
  int adaptiveMaximumAttempts = 20;
  double densityFloor = 1.0e-10;
  double pressureFloor = 1.0e-10;
  std::string timeIntegrator = "ssprk3";
  bool writeOutput = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  dgsem::EulerAMRIndicatorVariable2D indicator =
      dgsem::EulerAMRIndicatorVariable2D::kVorticity;
  std::filesystem::path meshPath =
      "examples/2d/mesh/data/hohq_cylinder_quad.mesh";
  std::filesystem::path outputDirectory =
      "docs/results/2d/navier_stokes/cylinder_amr_mpi";
  std::filesystem::path checkpoint;
  std::filesystem::path restart;
};

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct CylinderDiagnostics {
  double dragCoefficient = 0.0;
  double liftCoefficient = 0.0;
  double maximumAbsVorticity = 0.0;
  int boundaryLeaves = 0;
  int maximumBoundaryLevel = 0;
};

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(
        std::string(option) + " requires an integer.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(
        std::string(option) + " requires a finite value.");
  }
  return value;
}

double parsePositiveDoubleAllowInfinity(
    const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || std::isnan(value) || !(value > 0.0)) {
    throw std::invalid_argument(
        std::string(option) + " requires a positive number.");
  }
  return value;
}

dgsem::EulerAMRIndicatorVariable2D parseIndicator(
    const std::string& name) {
  if (name == "vorticity") {
    return dgsem::EulerAMRIndicatorVariable2D::kVorticity;
  }
  if (name == "density-pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensityPressure;
  }
  if (name == "density") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensity;
  }
  if (name == "pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kPressure;
  }
  if (name == "entropy") {
    return dgsem::EulerAMRIndicatorVariable2D::kEntropy;
  }
  if (name == "velocity-x") {
    return dgsem::EulerAMRIndicatorVariable2D::kVelocityX;
  }
  if (name == "velocity-magnitude") {
    return dgsem::EulerAMRIndicatorVariable2D::kVelocityMagnitude;
  }
  throw std::invalid_argument(
      "--indicator must be vorticity, density-pressure, density, "
      "pressure, entropy, velocity-x, or velocity-magnitude.");
}

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "Low-Re curved-cylinder MPI Navier-Stokes AMR using BR1 and "
         "selectable SSPRK3/RDPK3SpFSAL49 time integration.\n\n"
      << "  --mesh PATH                  HOHQMesh input\n"
      << "  --degree N                   DG degree (default 3)\n"
      << "  --medium-level N             Intermediate AMR level\n"
      << "  --max-level N                Maximum AMR level\n"
      << "  --min-cylinder-level N       Minimum cylinder-wall level\n"
      << "  --indicator NAME             vorticity (default), "
         "density-pressure,\n"
      << "                               density, pressure, entropy,\n"
      << "                               velocity-x, or velocity-magnitude\n"
      << "  --medium-threshold X         Lohner medium threshold\n"
      << "  --max-threshold X            Lohner maximum threshold\n"
      << "  --amr-interval N             Steps between AMR cycles\n"
      << "  --coarsening-delay K         Consecutive coarsen requests\n"
      << "  --cfl X                      Hyperbolic CFL (default 0.5)\n"
      << "  --cfl-parabolic X            Parabolic CFL (default 0.5)\n"
      << "  --time-integrator NAME       ssprk3 (default) or "
         "rdpk3spfsal49\n"
      << "  --abstol X                   RDPK absolute tolerance\n"
      << "  --reltol X                   RDPK relative tolerance\n"
      << "  --min-dt X                   RDPK minimum time step\n"
      << "  --max-dt X                   RDPK maximum time step\n"
      << "  --adaptive-safety X          RDPK safety factor\n"
      << "  --adaptive-min-factor X      RDPK minimum step factor\n"
      << "  --adaptive-max-factor X      RDPK maximum step factor\n"
      << "  --adaptive-max-attempts N    RDPK attempts per accepted step\n"
      << "  --t-end X                    Final time\n"
      << "  --analysis-interval N        Root log interval\n"
      << "  --output-dir PATH            Final rank-sharded CSV directory\n"
      << "  --checkpoint PATH            Final MPI-IO checkpoint\n"
      << "  --restart PATH               Resume an MPI-IO checkpoint\n"
      << "  --no-output                  Disable final CSV output\n"
      << "  --require-amr                Fail unless the mesh changes\n"
      << "  --require-nonconforming      Fail unless a mortar exists\n"
      << "  --help                       Show this message\n";
}

Configuration parseArguments(int argc, char** argv, int rank) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    const auto value = [&](const char* option) {
      if (index + 1 >= argc) {
        throw std::invalid_argument(
            std::string(option) + " requires a value.");
      }
      return std::string(argv[++index]);
    };
    if (argument == "--mesh") {
      config.meshPath = value("--mesh");
    } else if (argument == "--degree") {
      config.degree =
          parseInteger(value("--degree"), "--degree");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(value("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(value("--max-level"), "--max-level");
    } else if (argument == "--min-cylinder-level") {
      config.minimumCylinderLevel = parseInteger(
          value("--min-cylinder-level"), "--min-cylinder-level");
    } else if (argument == "--indicator") {
      config.indicator = parseIndicator(value("--indicator"));
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold = parseDouble(
          value("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold = parseDouble(
          value("--max-threshold"), "--max-threshold");
    } else if (argument == "--amr-interval") {
      config.amrInterval =
          parseInteger(value("--amr-interval"), "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay = parseInteger(
          value("--coarsening-delay"), "--coarsening-delay");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(value("--cfl"), "--cfl");
    } else if (argument == "--cfl-parabolic") {
      config.parabolicCfl = parseDouble(
          value("--cfl-parabolic"), "--cfl-parabolic");
    } else if (argument == "--time-integrator") {
      config.timeIntegrator = value("--time-integrator");
    } else if (argument == "--abstol") {
      config.absoluteTolerance =
          parseDouble(value("--abstol"), "--abstol");
    } else if (argument == "--reltol") {
      config.relativeTolerance =
          parseDouble(value("--reltol"), "--reltol");
    } else if (argument == "--min-dt") {
      config.minimumTimeStep =
          parseDouble(value("--min-dt"), "--min-dt");
    } else if (argument == "--max-dt") {
      config.maximumTimeStep = parsePositiveDoubleAllowInfinity(
          value("--max-dt"), "--max-dt");
    } else if (argument == "--adaptive-safety") {
      config.adaptiveSafetyFactor = parseDouble(
          value("--adaptive-safety"), "--adaptive-safety");
    } else if (argument == "--adaptive-min-factor") {
      config.adaptiveMinimumFactor = parseDouble(
          value("--adaptive-min-factor"), "--adaptive-min-factor");
    } else if (argument == "--adaptive-max-factor") {
      config.adaptiveMaximumFactor = parseDouble(
          value("--adaptive-max-factor"), "--adaptive-max-factor");
    } else if (argument == "--adaptive-max-attempts") {
      config.adaptiveMaximumAttempts = parseInteger(
          value("--adaptive-max-attempts"),
          "--adaptive-max-attempts");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(value("--t-end"), "--t-end");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval = parseInteger(
          value("--analysis-interval"), "--analysis-interval");
    } else if (argument == "--output-dir") {
      config.outputDirectory = value("--output-dir");
    } else if (argument == "--checkpoint") {
      config.checkpoint = value("--checkpoint");
    } else if (argument == "--restart") {
      config.restart = value("--restart");
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--require-amr") {
      config.requireAmr = true;
    } else if (argument == "--require-nonconforming") {
      config.requireNonconforming = true;
    } else if (argument == "--help") {
      if (rank == 0) {
        printUsage(argv[0]);
      }
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown option: " + argument);
    }
  }

  if (config.timeIntegrator != "ssprk3" &&
      config.timeIntegrator != "rdpk3spfsal49") {
    throw std::invalid_argument(
        "--time-integrator must be ssprk3 or rdpk3spfsal49.");
  }
  if (config.meshPath.empty() || config.degree < 2 ||
      config.mediumLevel < 0 ||
      config.maximumLevel < config.mediumLevel ||
      config.minimumCylinderLevel < 0 ||
      config.minimumCylinderLevel > config.maximumLevel ||
      config.amrInterval < 1 || config.coarseningDelay < 1 ||
      config.analysisInterval < 1 ||
      config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold ||
      !(config.cfl > 0.0) || !(config.parabolicCfl > 0.0) ||
      !(config.endTime > 0.0) ||
      !(config.absoluteTolerance > 0.0) ||
      !(config.relativeTolerance > 0.0) ||
      !(config.minimumTimeStep > 0.0) ||
      config.maximumTimeStep < config.minimumTimeStep ||
      !(config.adaptiveSafetyFactor > 0.0) ||
      !(config.adaptiveSafetyFactor < 1.0) ||
      !(config.adaptiveMinimumFactor > 0.0) ||
      config.adaptiveMaximumFactor < config.adaptiveMinimumFactor ||
      config.adaptiveMaximumAttempts < 1) {
    throw std::invalid_argument(
        "Invalid curved-cylinder MPI Navier-Stokes AMR configuration.");
  }
  return config;
}

double soundSpeedInf() {
  return std::sqrt(kGamma * kPressureInf / kDensityInf);
}

double velocityInf() {
  return kMachInf * soundSpeedInf();
}

double dynamicViscosity() {
  return kDensityInf * velocityInf() * kCylinderDiameter /
         kReynoldsDiameter;
}

dgsem::EulerPrimitiveState2D freestreamPrimitive() {
  return {kDensityInf, velocityInf(), 0.0, kPressureInf};
}

Eigen::Vector4d freestreamConservative(
    const dgsem::EulerEquation2D& equation) {
  const dgsem::EulerPrimitiveState2D primitive =
      freestreamPrimitive();
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

std::set<dgsem::CellId2D::RootId> cylinderRootIds(
    const dgsem::Mesh2D& mesh) {
  std::set<dgsem::CellId2D::RootId> roots;
  for (int face = 0; face < mesh.numFaces(); ++face) {
    if (mesh.faceBoundaryNames()[static_cast<std::size_t>(face)] !=
        kCylinderBoundaryName) {
      continue;
    }
    const int element = mesh.faceToElement()(0, face);
    if (element < 0) {
      throw std::runtime_error(
          "Cylinder boundary face has no owning root element.");
    }
    roots.insert(static_cast<dgsem::CellId2D::RootId>(element));
  }
  if (roots.empty()) {
    throw std::runtime_error(
        "HOHQMesh input has no 'cylinder' boundary.");
  }
  return roots;
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D>
makeHyperbolicBoundaries(const dgsem::Mesh2D& mesh) {
  auto registry =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto wall = std::make_shared<dgsem::SlipWallEulerBoundary2D>();
  auto farfield = std::make_shared<
      dgsem::SubsonicCharacteristicFarfieldEulerBoundary2D>(
      freestreamPrimitive());
  std::set<std::string> names;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      names.insert(name);
    }
  }
  for (const std::string& name : names) {
    if (name == kCylinderBoundaryName) {
      registry->registerBoundary(name, wall);
    } else {
      registry->registerBoundary(name, farfield);
    }
  }
  return registry;
}

std::shared_ptr<dgsem::ParabolicBoundaryRegistry2D>
makeParabolicBoundaries(
    const dgsem::Mesh2D& mesh,
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
    const Eigen::Vector4d& freeStream) {
  auto registry =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  auto wall = std::make_shared<
      dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
      Eigen::Vector2d::Zero(), kPressureInf / kDensityInf);
  auto farfield =
      std::make_shared<dgsem::DirichletParabolicBoundary2D>(
          diffusion.gradientVariables(freeStream));
  std::set<std::string> names;
  for (const std::string& name : mesh.faceBoundaryNames()) {
    if (!name.empty()) {
      names.insert(name);
    }
  }
  for (const std::string& name : names) {
    if (name == kCylinderBoundaryName) {
      registry->registerBoundary(name, wall);
    } else {
      registry->registerBoundary(name, farfield);
    }
  }
  return registry;
}

Diagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DistributedAdaptiveAMRState2D& state,
    MPI_Comm communicator) {
  Diagnostics local;
  for (int element = 0;
       element < state.localSolution().numElements(); ++element) {
    for (int node = 0;
         node < state.localSolution().numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const double mach =
          equation.velocity(conservative).norm() /
          equation.soundSpeed(conservative);
      local.minDensity = std::min(local.minDensity, density);
      local.maxDensity = std::max(local.maxDensity, density);
      local.minPressure = std::min(local.minPressure, pressure);
      local.maxPressure = std::max(local.maxPressure, pressure);
      local.maxMach = std::max(local.maxMach, mach);
    }
  }
  Diagnostics global;
  global.minDensity =
      dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.maxDensity =
      dgsem::mpiAllReduceMax(local.maxDensity, communicator);
  global.minPressure =
      dgsem::mpiAllReduceMin(local.minPressure, communicator);
  global.maxPressure =
      dgsem::mpiAllReduceMax(local.maxPressure, communicator);
  global.maxMach = dgsem::mpiAllReduceMax(local.maxMach, communicator);
  return global;
}

CylinderDiagnostics computeCylinderDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::AdaptiveBR1ParabolicOperator2D& parabolic,
    const dgsem::DistributedAdaptiveAMRState2D& state, double time,
    MPI_Comm communicator) {
  const dgsem::ParabolicGradient2D gradient =
      parabolic.computeDistributedGradient(
          state.localSolution(), state.localMesh(), state.directory(),
          state.traceExchange(), time);
  const dgsem::ElementGeometryCache2D& geometry =
      state.localMesh().ownedGeometry();
  const Eigen::MatrixXi& faceNodeIndices =
      parabolic.reference().faceNodeIndices();
  const Eigen::VectorXd& faceWeights =
      parabolic.reference().weights1D();
  double localForceX = 0.0;
  double localForceY = 0.0;
  double localMaximumAbsVorticity = 0.0;
  int localMaximumBoundaryLevel = 0;
  std::set<dgsem::CellId2D> localBoundaryLeaves;

  for (const dgsem::AdaptiveBoundaryFace2D& boundary :
       state.localMesh().connectivity().boundaryFaces) {
    if (boundary.boundaryName != kCylinderBoundaryName ||
        !state.directory().owns(boundary.face.cell)) {
      continue;
    }
    localBoundaryLeaves.insert(boundary.face.cell);
    localMaximumBoundaryLevel = std::max(
        localMaximumBoundaryLevel, boundary.face.cell.level());
    const int element =
        state.directory().localIndex(boundary.face.cell);
    const int localFace = boundary.face.localFace;
    for (int faceNode = 0;
         faceNode < parabolic.numFaceNodes(); ++faceNode) {
      const int volumeNode =
          faceNodeIndices(localFace, faceNode);
      const int faceRow =
          localFace * parabolic.numFaceNodes() + faceNode;
      Eigen::Vector4d conservative;
      Eigen::Vector4d gradientVariablesX;
      Eigen::Vector4d gradientVariablesY;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) =
            state.localSolution().var(variable)(
                volumeNode, element);
        gradientVariablesX(variable) =
            gradient.dWdx().var(variable)(volumeNode, element);
        gradientVariablesY(variable) =
            gradient.dWdy().var(variable)(volumeNode, element);
      }
      const Eigen::Vector4d gradientVariables =
          parabolic.diffusion().gradientVariables(conservative);
      dgsem::ParabolicFaceGeometry2D faceGeometry;
      faceGeometry.boundaryName = kCylinderBoundaryName;
      faceGeometry.element = element;
      faceGeometry.localFace = localFace;
      faceGeometry.localNode = faceNode;
      faceGeometry.coordinate = Eigen::Vector2d(
          geometry.faceNodeX(faceRow, element),
          geometry.faceNodeY(faceRow, element));
      faceGeometry.outwardNormal = Eigen::Vector2d(
          geometry.faceNormalsX(faceRow, element),
          geometry.faceNormalsY(faceRow, element));
      faceGeometry.surfaceJacobian =
          geometry.faceJacobians(faceRow, element);
      const Eigen::VectorXd viscousNormalFlux =
          parabolic.parabolicBoundary().normalViscousFlux(
              parabolic.diffusion(), faceGeometry,
              gradientVariables, gradientVariablesX,
              gradientVariablesY, time);
      const double pressure = equation.pressure(conservative);
      const double quadratureWeight =
          faceWeights(faceNode) * faceGeometry.surfaceJacobian;
      // The geometry normal points out of the fluid and into the cylinder.
      // Pressure*n - tau*n is therefore the force exerted on the body.
      localForceX +=
          quadratureWeight *
          (pressure * faceGeometry.outwardNormal(0) -
           viscousNormalFlux(
               dgsem::EulerEquation2D::kMomentumXIndex));
      localForceY +=
          quadratureWeight *
          (pressure * faceGeometry.outwardNormal(1) -
           viscousNormalFlux(
               dgsem::EulerEquation2D::kMomentumYIndex));
      const double vorticity =
          gradientVariablesX(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityYIndex) -
          gradientVariablesY(
              dgsem::CompressibleNavierStokesDiffusion2D::
                  kVelocityXIndex);
      localMaximumAbsVorticity =
          std::max(localMaximumAbsVorticity,
                   std::abs(vorticity));
    }
  }

  const double forceX =
      dgsem::mpiAllReduceSum(localForceX, communicator);
  const double forceY =
      dgsem::mpiAllReduceSum(localForceY, communicator);
  const double dynamicPressure =
      0.5 * kDensityInf * velocityInf() * velocityInf();
  CylinderDiagnostics diagnostics;
  diagnostics.dragCoefficient =
      forceX / (dynamicPressure * kCylinderDiameter);
  diagnostics.liftCoefficient =
      forceY / (dynamicPressure * kCylinderDiameter);
  diagnostics.maximumAbsVorticity =
      dgsem::mpiAllReduceMax(
          localMaximumAbsVorticity, communicator);
  diagnostics.boundaryLeaves = static_cast<int>(
      dgsem::mpiAllReduceSum(
          static_cast<double>(localBoundaryLeaves.size()),
          communicator));
  diagnostics.maximumBoundaryLevel = static_cast<int>(
      dgsem::mpiAllReduceMax(
          static_cast<double>(localMaximumBoundaryLevel),
          communicator));
  return diagnostics;
}

std::vector<int> globalLevelCounts(
    const dgsem::DistributedAdaptiveAMRState2D& state,
    int maximumLevel, MPI_Comm communicator) {
  std::vector<int> counts(
      static_cast<std::size_t>(maximumLevel + 1), 0);
  for (const dgsem::DistributedLeafRecord2D& leaf :
       state.directory().localRecords()) {
    ++counts[static_cast<std::size_t>(leaf.cell.level())];
  }
  for (int& count : counts) {
    count = static_cast<int>(
        dgsem::mpiAllReduceSum(
            static_cast<double>(count), communicator));
  }
  return counts;
}

void createParentDirectory(
    const std::filesystem::path& path,
    const dgsem::MPIEnvironment& mpi) {
  if (path.empty()) {
    return;
  }
  if (mpi.isRoot() && !path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
#if DGSEM_USE_MPI
  MPI_Barrier(mpi.communicator());
#endif
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  try {
    const Configuration config =
        parseArguments(argc, argv, mpi.rank());
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMeshDistributed2D(
            config.meshPath, mpi.communicator());
    const int geometryDegree = meshData.geometryDegree;
    const int curvedFaces =
        static_cast<int>(meshData.curvedFaces.size());
    dgsem::CurvilinearQuadMesh2D rootMesh(
        std::move(meshData), reference);
    if (mpi.size() > rootMesh.numElements()) {
      throw std::invalid_argument(
          "MPI rank count cannot exceed the root element count.");
    }
    const std::set<dgsem::CellId2D::RootId> cylinderRoots =
        cylinderRootIds(rootMesh);

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(kGamma);
    const Eigen::Vector4d freeStream =
        freestreamConservative(*equation);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    auto diffusion = std::make_shared<
        dgsem::CompressibleNavierStokesDiffusion2D>(
        *equation, dynamicViscosity(), kPrandtlNumber);
    auto parabolic = std::make_shared<
        dgsem::AdaptiveBR1ParabolicOperator2D>(
        reference, diffusion,
        makeParabolicBoundaries(rootMesh, *diffusion, freeStream));
    dgsem::AdaptiveDGSpatialOperator2D hyperbolic(
        reference, equation, surfaceFlux,
        makeHyperbolicBoundaries(rootMesh), volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = 0;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = true;
    amrConfig.loadBalanceRemoteFaceWeight = 0.25;
    amrConfig.loadBalanceMortarWeight = 0.5;
    auto positivity = std::make_shared<
        dgsem::DistributedAdaptiveEulerPositivityPreservingHook2D>(
        config.densityFloor, config.pressureFloor);
    dgsem::RDPK3SpFSAL49Options2D adaptiveTimeOptions;
    adaptiveTimeOptions.absoluteTolerance =
        config.absoluteTolerance;
    adaptiveTimeOptions.relativeTolerance =
        config.relativeTolerance;
    adaptiveTimeOptions.minTimeStep = config.minimumTimeStep;
    adaptiveTimeOptions.maxTimeStep = config.maximumTimeStep;
    adaptiveTimeOptions.safetyFactor =
        config.adaptiveSafetyFactor;
    adaptiveTimeOptions.minFactor =
        config.adaptiveMinimumFactor;
    adaptiveTimeOptions.maxFactor =
        config.adaptiveMaximumFactor;
    adaptiveTimeOptions.maxAttempts =
        config.adaptiveMaximumAttempts;
    const bool useAdaptiveTimeIntegrator =
        config.timeIntegrator == "rdpk3spfsal49";
    const dgsem::DistributedAdaptiveTimeScheme2D timeScheme =
        useAdaptiveTimeIntegrator
            ? dgsem::DistributedAdaptiveTimeScheme2D::
                  kRDPK3SpFSAL49Adaptive
            : dgsem::DistributedAdaptiveTimeScheme2D::kSSPRK3;
    dgsem::DistributedAdaptiveDGSolver2D solver(
        rootMesh, std::move(hyperbolic), amrConfig,
        timeScheme, mpi.communicator(), positivity, parabolic,
        adaptiveTimeOptions);

    dgsem::ThreeLevelAMRControllerConfig2D levelConfig;
    levelConfig.baseLevel = 0;
    levelConfig.mediumLevel = config.mediumLevel;
    levelConfig.maximumLevel = config.maximumLevel;
    levelConfig.mediumThreshold = config.mediumThreshold;
    levelConfig.maximumThreshold = config.maximumThreshold;
    levelConfig.mediumCoarseningThreshold =
        0.6 * config.mediumThreshold;
    levelConfig.maximumCoarseningThreshold =
        std::max(*levelConfig.mediumCoarseningThreshold,
                 0.65 * config.maximumThreshold);
    const dgsem::DistributedLoehnerEulerAMRController2D
        indicatorController(
            reference, *equation, config.indicator, levelConfig, 0.2);
    const double vorticityActivationFloor =
        1.0e-8 * velocityInf() / kCylinderDiameter;
    const auto controller =
        [&indicatorController, &cylinderRoots, &config,
         vorticityActivationFloor](
            const dgsem::DistributedAdaptiveAMRState2D& state,
            double time, std::size_t acceptedSteps) {
          std::vector<dgsem::AMRDecision> decisions =
              indicatorController(state, time, acceptedSteps);
          if (config.indicator ==
              dgsem::EulerAMRIndicatorVariable2D::kVorticity) {
            const Eigen::MatrixXd scalarValues =
                indicatorController.scalarNodalValues(state);
            for (const dgsem::DistributedLeafRecord2D& leaf :
                 state.directory().localRecords()) {
              const int localIndex = leaf.ownerLocalIndex;
              if (scalarValues.col(localIndex)
                      .cwiseAbs()
                      .maxCoeff() >= vorticityActivationFloor) {
                continue;
              }
              decisions[static_cast<std::size_t>(localIndex)] =
                  leaf.cell.level() > 0
                      ? dgsem::AMRDecision::kCoarsen
                      : dgsem::AMRDecision::kKeep;
            }
          }
          for (const dgsem::DistributedLeafRecord2D& leaf :
               state.directory().localRecords()) {
            if (cylinderRoots.find(leaf.cell.rootId()) ==
                cylinderRoots.end()) {
              continue;
            }
            dgsem::AMRDecision& decision =
                decisions[static_cast<std::size_t>(
                    leaf.ownerLocalIndex)];
            if (leaf.cell.level() <
                config.minimumCylinderLevel) {
              decision = dgsem::AMRDecision::kRefine;
            } else if (
                leaf.cell.level() <=
                    config.minimumCylinderLevel &&
                decision == dgsem::AMRDecision::kCoarsen) {
              decision = dgsem::AMRDecision::kKeep;
            }
          }
          return decisions;
        };

    double startTime = 0.0;
    dgsem::DistributedAdaptiveSolveStart2D solveStart;
    dgsem::DistributedAdaptiveAMRState2D state = [&]() {
      if (!config.restart.empty()) {
        dgsem::LoadedDistributedAMRRestart2D loaded =
            dgsem::loadDistributedAMRRestart2D(
                config.restart, solver);
        startTime = loaded.metadata.time;
        solveStart = loaded.solveStart();
        return std::move(loaded.state);
      }
      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh.numElements()));
      dgsem::AdaptiveField2D initial(
          equation->numVars(), reference.numNodes(), forest);
      for (int variable = 0; variable < initial.numVars();
           ++variable) {
        initial.var(variable).setConstant(freeStream(variable));
      }
      return solver.createInitialState(
          std::move(forest), initial);
    }();
    if (startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time exceeds --t-end.");
    }

    const dgsem::AdaptiveConservationAnalysis2D initialAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const auto observer =
        [&](const dgsem::DistributedAdaptiveAMRState2D& current,
            const dgsem::DistributedAdaptiveSolveObservation2D&
                observation) {
          const bool report =
              observation.initialState || observation.finalState ||
              (observation.acceptedSteps > 0 &&
               observation.acceptedSteps %
                       static_cast<std::size_t>(
                           config.analysisInterval) ==
                   0);
          if (report && mpi.isRoot()) {
            std::cout
                << std::setprecision(9)
                << "t=" << observation.time
                << " step=" << observation.acceptedSteps
                << " dt=" << observation.stepSize
                << " leaves=" << current.numGlobalLeaves()
                << " mortars=" << current.numGlobalMortars()
                << " revision=" << current.meshRevision() << '\n';
          }
        };
    const auto wallStart = std::chrono::steady_clock::now();
    const dgsem::DistributedAdaptiveSolveStatistics2D statistics =
        solver.solveNavierStokesWithCfl(
            state, startTime, config.endTime, config.cfl,
            config.parabolicCfl, controller, observer, solveStart);
    const double elapsedSeconds =
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wallStart)
            .count();

    const Diagnostics diagnostics =
        computeDiagnostics(*equation, state, mpi.communicator());
    if (!(diagnostics.minDensity > config.densityFloor) ||
        !(diagnostics.minPressure > config.pressureFloor) ||
        !std::isfinite(diagnostics.maxDensity) ||
        !std::isfinite(diagnostics.maxPressure) ||
        !std::isfinite(diagnostics.maxMach)) {
      throw std::runtime_error(
          "Curved-cylinder MPI Navier-Stokes AMR solution is not "
          "admissible.");
    }
    if (config.requireAmr &&
        statistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error(
          "--require-amr: no mesh-changing cycle ran.");
    }
    if (config.requireNonconforming &&
        state.numGlobalMortars() == 0) {
      throw std::runtime_error(
          "--require-nonconforming: final mesh has no 2:1 mortar.");
    }

    const CylinderDiagnostics cylinder =
        computeCylinderDiagnostics(
            *equation, *parabolic, state, statistics.finalTime,
            mpi.communicator());
    if (!std::isfinite(cylinder.dragCoefficient) ||
        !std::isfinite(cylinder.liftCoefficient) ||
        !std::isfinite(cylinder.maximumAbsVorticity) ||
        cylinder.boundaryLeaves <= 0 ||
        cylinder.maximumBoundaryLevel <
            config.minimumCylinderLevel) {
      throw std::runtime_error(
          "Curved-cylinder surface diagnostics are invalid.");
    }

    if (!config.checkpoint.empty()) {
      createParentDirectory(config.checkpoint, mpi);
      dgsem::DistributedAMRRestartMetadata2D metadata;
      metadata.time = statistics.finalTime;
      metadata.stepSize =
          statistics.acceptedSteps == 0
              ? 0.0
              : statistics.lastAcceptedStepSize;
      metadata.acceptedSteps = statistics.acceptedStepsAtEnd;
      metadata.coarseningDelayHistory =
          statistics.coarseningDelayHistory;
      dgsem::writeDistributedAMRRestart2D(
          config.checkpoint, state, metadata, mpi.communicator());
    }
    if (config.writeOutput) {
      dgsem::writeMPIAdaptiveEulerStateSolutionCsv2D(
          config.outputDirectory, kOutputBaseName, *equation, state,
          statistics.finalTime, mpi.communicator());
    }

    const dgsem::AdaptiveConservationAnalysis2D finalAnalysis =
        dgsem::analyzeDistributedAdaptiveState2D(
            solver.spatialOperator(), state.localSolution(),
            state.localMesh().ownedGeometry(), state.directory(),
            mpi.communicator());
    const Eigen::VectorXd conservationDrift =
        finalAnalysis.conservativeIntegrals -
        initialAnalysis.conservativeIntegrals;
    const std::vector<int> levelCounts =
        globalLevelCounts(
            state, config.maximumLevel, mpi.communicator());
    if (mpi.isRoot()) {
      std::cout
          << "MPI curved-cylinder Navier-Stokes AMR complete\n"
          << "  ranks                 : " << mpi.size() << '\n'
          << "  roots/curved faces    : " << rootMesh.numElements()
          << " / " << curvedFaces << '\n'
          << "  degree/geometry       : " << config.degree << " / "
          << geometryDegree << '\n'
          << "  time integrator       : "
          << (useAdaptiveTimeIntegrator
                  ? "RDPK3SpFSAL49 adaptive"
                  : "SSPRK3")
          << '\n'
          << "  Re_D / Ma / Pr / mu   : " << kReynoldsDiameter
          << " / " << kMachInf << " / " << kPrandtlNumber
          << " / " << dynamicViscosity() << '\n'
          << "  AMR indicator         : "
          << dgsem::eulerAMRIndicatorVariableName(config.indicator)
          << '\n'
          << "  accepted steps        : " << statistics.acceptedSteps
          << " (global " << statistics.acceptedStepsAtStart << " -> "
          << statistics.acceptedStepsAtEnd << ")\n"
          << "  rejected steps / RHS  : " << statistics.rejectedSteps
          << " / " << statistics.rhsEvaluations << '\n'
          << "  FSAL resets           : "
          << statistics.adaptiveFsalResets << '\n'
          << "  last error / next dt  : "
          << statistics.lastErrorEstimate << " / "
          << statistics.nextSuggestedStepSize << '\n'
          << "  dt min/max            : "
          << statistics.minimumAcceptedStepSize << " / "
          << statistics.maximumAcceptedStepSize << '\n'
          << "  AMR cycles/changed    : "
          << statistics.controllerEvaluations << " / "
          << statistics.meshChangingAdaptationCycles << '\n'
          << "  migrated leaves       : "
          << statistics.totalMigratedLeaves << '\n'
          << "  final leaves/mortars  : " << state.numGlobalLeaves()
          << " / " << state.numGlobalMortars() << '\n'
          << "  level counts          :";
      for (int level = 0; level <= config.maximumLevel; ++level) {
        std::cout << " L" << level << "="
                  << levelCounts[static_cast<std::size_t>(level)];
      }
      std::cout
          << '\n'
          << "  cylinder leaves/level : " << cylinder.boundaryLeaves
          << " / " << cylinder.maximumBoundaryLevel << '\n'
          << "  Cd / Cl               : "
          << cylinder.dragCoefficient << " / "
          << cylinder.liftCoefficient << '\n'
          << "  max wall |vorticity|  : "
          << cylinder.maximumAbsVorticity << '\n'
          << "  density min/max       : " << diagnostics.minDensity
          << " / " << diagnostics.maxDensity << '\n'
          << "  pressure min/max      : " << diagnostics.minPressure
          << " / " << diagnostics.maxPressure << '\n'
          << "  max Mach              : " << diagnostics.maxMach << '\n'
          << "  conservation drift    : "
          << conservationDrift.transpose() << '\n'
          << "  elapsed seconds       : " << elapsedSeconds << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "[rank " << mpi.rank() << "] "
              << error.what() << '\n';
    return 1;
  }
}
