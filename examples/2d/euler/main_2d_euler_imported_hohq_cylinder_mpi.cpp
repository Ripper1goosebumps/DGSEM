#include "dgsem2d.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

constexpr double kGamma = 1.4;
constexpr double kDensityInf = 1.0;
constexpr double kPressureInf = 1.0;
constexpr double kMachInf = 0.25;
constexpr double kCfl = 0.06;
constexpr double kShortFinalTime = 0.01;
constexpr double kDefaultResidualDropTolerance = 1.0e-8;
constexpr double kMaxSteadyTime = 100.0;
constexpr int kMaxSteadySteps = 500000;
constexpr int kResidualCheckFrequency = 25;
constexpr int kResidualStatusFrequency = 1000;
constexpr int kDegree = 4;

const std::filesystem::path kMeshPath =
    "examples/2d/mesh/data/hohq_cylinder_quad.mesh";
const std::filesystem::path kOutputDir =
    "docs/results/2d/euler/imported_hohq_cylinder_mpi";
constexpr const char* kOutputBaseName =
    "dgsem2d_euler_imported_hohq_cylinder_mpi";

struct SolveSummary {
  dgsem::Field2D state;
  int numSteps = 0;
  double finalTime = 0.0;
  double initialDt = 0.0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  double initialDensityResidualL2 = 0.0;
  double finalDensityResidualL2 = 0.0;
  double densityResidualRatio = 1.0;
  bool reachedResidualTolerance = false;
  std::string stopReason;
};

class FreestreamEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit FreestreamEulerBoundary2D(Eigen::Vector4d state)
      : state_(std::move(state)) {}

  std::string name() const override { return "EulerFreestream2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "FreestreamEulerBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)equation;
    (void)faceGeometry;
    (void)interiorState;
    (void)time;
    return state_;
  }

 private:
  Eigen::Vector4d state_ = Eigen::Vector4d::Zero();
};

Eigen::Vector4d freestreamState(const dgsem::EulerEquation2D& equation) {
  const double soundSpeed =
      std::sqrt(kGamma * kPressureInf / kDensityInf);
  return equation.primitiveToConservative(
      kDensityInf, kMachInf * soundSpeed, 0.0, kPressureInf);
}

std::shared_ptr<dgsem::HyperbolicBoundaryRegistry2D> makeBoundary(
    const Eigen::Vector4d& freeStream) {
  auto boundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto farfield = std::make_shared<FreestreamEulerBoundary2D>(freeStream);
  boundary
      ->registerBoundary(
          "cylinder", std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      .registerBoundary("Left", farfield)
      .registerBoundary("Right", farfield)
      .registerBoundary("Top", farfield)
      .registerBoundary("Bottom", farfield);
  return boundary;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral() {
  return std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
}

bool hasFlag(int argc, char** argv, const std::string& flag) {
  for (int argument = 1; argument < argc; ++argument) {
    if (argv[argument] == flag) {
      return true;
    }
  }
  return false;
}

double optionValue(int argc, char** argv, const std::string& option,
                   double defaultValue) {
  for (int argument = 1; argument + 1 < argc; ++argument) {
    if (argv[argument] == option) {
      const double value = std::stod(argv[argument + 1]);
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(option + " requires a positive value.");
      }
      return value;
    }
  }
  return defaultValue;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

double globalDensityResidualL2(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& state, double time,
    const dgsem::StaticLocalMesh2D& localMesh, MPI_Comm communicator) {
  const dgsem::Field2D rhs =
      spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          state, time, localMesh, communicator);
  return spatial.globalVariableL2Norm(
      rhs, dgsem::EulerEquation2D::kDensityIndex, communicator);
}

SolveSummary solveMPI(const dgsem::DGSolver2D& solver,
                      const dgsem::Field2D& initialState,
                      const dgsem::StaticLocalMesh2D& localMesh,
                      dgsem::RankAwareLogger& logger,
                      bool shortRun, double residualDropTolerance,
                      MPI_Comm communicator) {
  SolveSummary summary;
  summary.state = initialState;
  summary.initialDt = solver.estimateGlobalHyperbolicDt(
      summary.state, kCfl, communicator);
  summary.initialDensityResidualL2 = globalDensityResidualL2(
      solver.spatialOperator(), summary.state, 0.0, localMesh, communicator);
  summary.finalDensityResidualL2 = summary.initialDensityResidualL2;

  if (!std::isfinite(summary.initialDt) || summary.initialDt <= 0.0 ||
      !std::isfinite(summary.initialDensityResidualL2) ||
      summary.initialDensityResidualL2 <= 0.0) {
    throw std::runtime_error(
        "HOHQ cylinder MPI solve has an invalid initial dt or residual.");
  }

  const double finalTimeLimit = shortRun ? kShortFinalTime : kMaxSteadyTime;
  const int finalStepLimit = shortRun ? kMaxSteadySteps : kMaxSteadySteps;
  while (summary.numSteps < finalStepLimit &&
         summary.finalTime < finalTimeLimit &&
         (shortRun ||
          summary.densityResidualRatio > residualDropTolerance)) {
    const double estimatedDt = solver.estimateGlobalHyperbolicDt(
        summary.state, kCfl, communicator);
    if (!std::isfinite(estimatedDt) || estimatedDt <= 0.0) {
      throw std::runtime_error(
          "HOHQ cylinder MPI solve produced an invalid global dt.");
    }
    const double dt =
        std::min(estimatedDt, finalTimeLimit - summary.finalTime);
    solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
        summary.state, summary.finalTime, dt, localMesh, communicator);
    summary.finalTime += dt;
    summary.minDt = std::min(summary.minDt, dt);
    summary.maxDt = std::max(summary.maxDt, dt);
    ++summary.numSteps;

    const bool checkResidual =
        summary.numSteps % kResidualCheckFrequency == 0 ||
        summary.finalTime >= finalTimeLimit;
    if (checkResidual) {
      summary.finalDensityResidualL2 = globalDensityResidualL2(
          solver.spatialOperator(), summary.state, summary.finalTime,
          localMesh, communicator);
      summary.densityResidualRatio =
          summary.finalDensityResidualL2 /
          summary.initialDensityResidualL2;
      if (!std::isfinite(summary.densityResidualRatio)) {
        throw std::runtime_error(
            "HOHQ cylinder MPI solve produced a non-finite residual.");
      }
    }

    if (!shortRun &&
        summary.numSteps % kResidualStatusFrequency == 0) {
      logger.root() << "  step " << summary.numSteps
                    << ", t = " << summary.finalTime
                    << ", rho residual ratio = "
                    << summary.densityResidualRatio << '\n';
    }
  }

  if (summary.numSteps == 0) {
    summary.minDt = 0.0;
  }
  summary.reachedResidualTolerance =
      summary.densityResidualRatio <= residualDropTolerance;
  if (shortRun) {
    summary.stopReason = "short_final_time";
  } else if (summary.reachedResidualTolerance) {
    summary.stopReason = "density_residual_drop";
  } else if (summary.numSteps >= kMaxSteadySteps) {
    summary.stopReason = "max_steps";
  } else {
    summary.stopReason = "max_time";
  }
  return summary;
}

void writeMetadata(const std::filesystem::path& path, int ranks,
                   int globalElements, int partitionedElements,
                   int geometryDegree, const SolveSummary& solve,
                   bool shortRun, double residualDropTolerance,
                   double minDensity, double minPressure) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open HOHQ cylinder MPI metadata: " +
                             path.string());
  }
  out << "ranks,degree,geometry_degree,global_elements,partitioned_elements,"
         "mach_inf,cfl,mode,residual_drop_tolerance,max_steady_time,"
         "max_steady_steps,final_time,num_steps,initial_dt,min_dt,max_dt,"
         "stop_reason,reached_residual_tolerance,"
         "initial_density_residual_l2,final_density_residual_l2,"
         "density_residual_ratio,min_density,min_pressure\n";
  out << std::setprecision(16) << ranks << ',' << kDegree << ','
      << geometryDegree << ',' << globalElements << ','
      << partitionedElements << ',' << kMachInf << ',' << kCfl << ','
      << (shortRun ? "short" : "steady") << ','
      << residualDropTolerance << ',' << kMaxSteadyTime << ','
      << kMaxSteadySteps << ',' << solve.finalTime << ',' << solve.numSteps
      << ',' << solve.initialDt << ',' << solve.minDt << ',' << solve.maxDt
      << ',' << solve.stopReason << ','
      << (solve.reachedResidualTolerance ? 1 : 0) << ','
      << solve.initialDensityResidualL2 << ','
      << solve.finalDensityResidualL2 << ',' << solve.densityResidualRatio
      << ',' << minDensity << ',' << minPressure << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    dgsem::MPIEnvironment mpi(argc, argv);
    dgsem::RankAwareLogger logger(mpi);
    const bool shortRun = hasFlag(argc, argv, "--short");
    const double residualDropTolerance = optionValue(
        argc, argv, "--residual-drop", kDefaultResidualDropTolerance);

    const dgsem::OrthonormalLegendre2D reference(kDegree);
    const dgsem::CurvilinearQuadMeshData2D meshData =
        dgsem::readHohqMesh2D(kMeshPath);
    auto globalMesh = std::make_shared<dgsem::CurvilinearQuadMesh2D>(
        meshData, reference);
    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::HLLCFlux2D>();
    const Eigen::Vector4d freeStream = freestreamState(*equation);

    const dgsem::StaticElementPartition2D partition(
        globalMesh->numElements(), mpi.rank(), mpi.size());
    const dgsem::StaticLocalMesh2D localMesh =
        dgsem::buildStaticLocalCurvilinearQuadMesh2D(
            *globalMesh, partition, reference);
    if (!localMesh.hasMesh()) {
      throw std::runtime_error(
          "HOHQ cylinder MPI run requires at least one element per rank.");
    }

    if (mpi.isRoot()) {
      std::filesystem::create_directories(kOutputDir);
      dgsem::removeMPIRankCsvFiles(kOutputDir, kOutputBaseName,
                                   "solution");
    }
#if DGSEM_USE_MPI
    MPI_Barrier(mpi.communicator());
#endif

    auto localMeshPtr = localMesh.meshPtr();
    dgsem::DGSpatialOperator2D localSpatial(
        reference, localMeshPtr, equation, surfaceFlux,
        makeBoundary(freeStream), makeVolumeIntegral());
    dgsem::DGSolver2D localSolver(
        localSpatial, std::make_shared<dgsem::RK4Integrator2D>());
    const dgsem::Field2D localInitial = localSpatial.sample(
        [&](double, double) { return freeStream; });
    const SolveSummary solve = solveMPI(
        localSolver, localInitial, localMesh, logger, shortRun,
        residualDropTolerance, mpi.communicator());

    double minDensity = std::numeric_limits<double>::infinity();
    double minPressure = std::numeric_limits<double>::infinity();
    for (int element = 0; element < solve.state.numElements(); ++element) {
      for (int node = 0; node < solve.state.numNodesPerElement(); ++node) {
        const Eigen::Vector4d state = nodalState(solve.state, node, element);
        minDensity = std::min(minDensity, equation->density(state));
        minPressure = std::min(minPressure, equation->pressure(state));
      }
    }
    dgsem::writeMPIEulerStateSolutionCsv2D(
        dgsem::mpiRankCsvPath(kOutputDir, kOutputBaseName, "solution",
                              mpi.rank()),
        *equation, localSpatial.mesh(), localMesh, solve.state,
        solve.finalTime, mpi.rank());

    const double globalMinDensity =
        dgsem::mpiAllReduceMin(minDensity, mpi.communicator());
    const double globalMinPressure =
        dgsem::mpiAllReduceMin(minPressure, mpi.communicator());
    const int partitionedElements = static_cast<int>(dgsem::mpiAllReduceSum(
        static_cast<double>(localMesh.numLocalElements()),
        mpi.communicator()));

    if (mpi.isRoot()) {
      writeMetadata(
          kOutputDir /
              "dgsem2d_euler_imported_hohq_cylinder_mpi_metadata.csv",
          mpi.size(), globalMesh->numElements(), partitionedElements,
          meshData.geometryDegree, solve, shortRun, residualDropTolerance,
          globalMinDensity, globalMinPressure);
    }

    logger.root() << std::setprecision(16)
                  << "2D Euler imported HOHQ cylinder MPI run\n"
                  << "  ranks              : " << mpi.size() << '\n'
                  << "  mode               : "
                  << (shortRun ? "short" : "steady") << '\n'
                  << "  degree/geometry    : " << kDegree << "/"
                  << meshData.geometryDegree << '\n'
                  << "  global elements    : " << globalMesh->numElements()
                  << '\n'
                  << "  partitioned elems  : " << partitionedElements << '\n'
                  << "  steps/final time   : " << solve.numSteps << "/"
                  << solve.finalTime << '\n'
                  << "  CFL                : " << kCfl
                  << '\n'
                  << "  initial global dt  : " << solve.initialDt << '\n'
                  << "  residual target    : "
                  << residualDropTolerance << '\n'
                  << "  rho residual       : "
                  << solve.initialDensityResidualL2 << " -> "
                  << solve.finalDensityResidualL2 << '\n'
                  << "  residual ratio     : "
                  << solve.densityResidualRatio << '\n'
                  << "  stop reason        : " << solve.stopReason << '\n'
                  << "  min rho/p          : " << globalMinDensity << "/"
                  << globalMinPressure << '\n'
                  << "  output directory   : " << kOutputDir << '\n';

    const bool incompleteSteadyRun =
        !shortRun && !solve.reachedResidualTolerance;
    if (partitionedElements != globalMesh->numElements() ||
        globalMinDensity <= 0.0 || globalMinPressure <= 0.0 ||
        incompleteSteadyRun) {
      logger.rootError() << "HOHQ cylinder MPI run failed.\n";
      return 1;
    }
    logger.root() << "  status             : passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "HOHQ cylinder MPI run failed: " << error.what()
              << '\n';
    return 1;
  }
}
