#include "dgsem2d.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 2.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 2.0;
constexpr double kEndTime = 10.0;
const std::vector<int> kPaperMeshSizes = {40, 60, 80, 100};
const std::filesystem::path kDefaultOutputDirectory =
    "docs/results/2d/euler/systems_example7_convergence_mpi";

struct NormalizedDensityErrors {
  double l1 = 0.0;
  double l2 = 0.0;
  double linf = 0.0;
};

struct StudyOptions {
  std::vector<int> degrees = {1, 2, 3};
  std::vector<int> meshSizes;
  double cfl = 0.3;
  int progressInterval = 5000;
  int residualInterval = 100;
  std::filesystem::path outputDirectory;
  bool showHelp = false;
};

std::vector<int> parsePositiveIntegerList(const std::string& text,
                                          const char* optionName) {
  std::vector<int> values;
  std::stringstream input(text);
  std::string token;
  while (std::getline(input, token, ',')) {
    if (token.empty()) {
      throw std::invalid_argument(std::string(optionName) +
                                  " contains an empty value.");
    }
    std::size_t parsedCharacters = 0;
    const int value = std::stoi(token, &parsedCharacters);
    if (parsedCharacters != token.size() || value <= 0) {
      throw std::invalid_argument(std::string(optionName) +
                                  " requires positive integers.");
    }
    values.push_back(value);
  }
  if (values.empty()) {
    throw std::invalid_argument(std::string(optionName) +
                                " requires at least one value.");
  }
  return values;
}

StudyOptions parseStudyOptions(
    int argc, char** argv, std::vector<int> defaultMeshSizes,
    std::filesystem::path defaultOutputDirectory) {
  StudyOptions options;
  options.meshSizes = std::move(defaultMeshSizes);
  options.outputDirectory = std::move(defaultOutputDirectory);

  for (int argument = 1; argument < argc; ++argument) {
    const std::string option = argv[argument];
    auto requireValue = [&]() -> std::string {
      if (argument + 1 >= argc) {
        throw std::invalid_argument(option + " requires a value.");
      }
      return argv[++argument];
    };

    if (option == "--degrees") {
      options.degrees =
          parsePositiveIntegerList(requireValue(), "--degrees");
    } else if (option == "--meshes") {
      options.meshSizes =
          parsePositiveIntegerList(requireValue(), "--meshes");
    } else if (option == "--cfl") {
      options.cfl = std::stod(requireValue());
      if (!(options.cfl > 0.0) || !std::isfinite(options.cfl)) {
        throw std::invalid_argument("--cfl requires a finite value > 0.");
      }
    } else if (option == "--progress-interval") {
      options.progressInterval = std::stoi(requireValue());
      if (options.progressInterval < 0) {
        throw std::invalid_argument(
            "--progress-interval requires a value >= 0.");
      }
    } else if (option == "--residual-interval") {
      options.residualInterval = std::stoi(requireValue());
      if (options.residualInterval <= 0) {
        throw std::invalid_argument(
            "--residual-interval requires a value > 0.");
      }
    } else if (option == "--output-dir") {
      options.outputDirectory = requireValue();
    } else if (option == "--help" || option == "-h") {
      options.showHelp = true;
    } else {
      throw std::invalid_argument("Unknown option: " + option);
    }
  }

  for (int degree : options.degrees) {
    if (degree > 12) {
      throw std::invalid_argument(
          "This convergence driver limits --degrees to values <= 12.");
    }
  }
  return options;
}

double observedOrder(double previousError, double currentError,
                     int previousMeshSize, int currentMeshSize) {
  if (!(previousError > 0.0) || !(currentError > 0.0) ||
      previousMeshSize <= 0 || currentMeshSize <= previousMeshSize) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double refinementRatio =
      static_cast<double>(currentMeshSize) /
      static_cast<double>(previousMeshSize);
  return std::log(previousError / currentError) /
         std::log(refinementRatio);
}

void writeMaybeNan(std::ostream& output, double value) {
  if (std::isnan(value)) {
    output << "nan";
  } else {
    output << value;
  }
}

struct ResidualSample {
  int degree = 0;
  int numElements = 0;
  long long step = 0;
  double time = 0.0;
  double averageConservativeResidual = 0.0;
};

struct CaseResult {
  NormalizedDensityErrors errors;
  long long numSteps = 0;
  double minDt = 0.0;
  double maxDt = 0.0;
  double elapsedSeconds = 0.0;
  double finalAverageConservativeResidual = 0.0;
  std::vector<ResidualSample> residualSamples;
};

struct ConvergenceRow {
  int degree = 0;
  int numElements = 0;
  int numRanks = 0;
  double meshSize = 0.0;
  CaseResult result;
  double l1Order = std::numeric_limits<double>::quiet_NaN();
  double l2Order = std::numeric_limits<double>::quiet_NaN();
  double linfOrder = std::numeric_limits<double>::quiet_NaN();
};

double exactDensity(double x, double y, double) {
  return 1.0 + 0.2 * std::sin(x - y);
}

NormalizedDensityErrors computeNormalizedDensityErrors(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& numerical, int numElementsX, int numElementsY,
    double timeValue, MPI_Comm communicator = MPI_COMM_WORLD) {
  if (numElementsX <= 0 || numElementsY <= 0) {
    throw std::invalid_argument(
        "Normalized error calculation requires positive mesh dimensions.");
  }
  if (numerical.numVars() <= dgsem::EulerEquation2D::kDensityIndex ||
      numerical.numNodesPerElement() != solutionReference.numNodes() ||
      numerical.numElements() != localMesh.numLocalElements()) {
    throw std::invalid_argument(
        "Normalized error calculation received an incompatible field.");
  }

  const int postprocessingDegree = 2 * solutionReference.degree() + 3;
  const dgsem::OrthonormalLegendre2D postReference(postprocessingDegree);
  const Eigen::MatrixXd nodalToModal =
      solutionReference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(solutionReference.numNodes(),
                                    solutionReference.numNodes()));
  Eigen::MatrixXd interpolation(postReference.numNodes(),
                                solutionReference.numNodes());
  for (int node = 0; node < postReference.numNodes(); ++node) {
    interpolation.row(node) =
        solutionReference
            .evalBasis(postReference.rNodes()(node),
                       postReference.sNodes()(node))
            .transpose() *
        nodalToModal;
  }

  const double dx =
      (kXRight - kXLeft) / static_cast<double>(numElementsX);
  const double dy =
      (kYTop - kYBottom) / static_cast<double>(numElementsY);
  const double elementJacobian = 0.25 * dx * dy;
  const double domainArea =
      (kXRight - kXLeft) * (kYTop - kYBottom);
  if (!(domainArea > 0.0)) {
    throw std::invalid_argument(
        "Normalized error calculation requires positive domain area.");
  }

  double localL1Integral = 0.0;
  double localL2SquaredIntegral = 0.0;
  double localLinf = 0.0;
  for (int localElement = 0;
       localElement < localMesh.numLocalElements(); ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    const int elementX = globalElement % numElementsX;
    const int elementY = globalElement / numElementsX;
    if (elementY >= numElementsY) {
      throw std::out_of_range(
          "Local element index lies outside the Cartesian mesh.");
    }

    const Eigen::VectorXd nodalDensity =
        numerical.var(dgsem::EulerEquation2D::kDensityIndex)
            .col(localElement);
    const Eigen::VectorXd postDensity = interpolation * nodalDensity;
    for (int node = 0; node < postReference.numNodes(); ++node) {
      const double r = postReference.rNodes()(node);
      const double s = postReference.sNodes()(node);
      const double x =
          kXLeft +
          (static_cast<double>(elementX) + 0.5 * (r + 1.0)) * dx;
      const double y =
          kYBottom +
          (static_cast<double>(elementY) + 0.5 * (s + 1.0)) * dy;
      const double error = postDensity(node) - exactDensity(x, y, timeValue);
      const double quadratureWeight =
          postReference.weights()(node) * elementJacobian;
      localL1Integral += quadratureWeight * std::abs(error);
      localL2SquaredIntegral += quadratureWeight * error * error;
      localLinf = std::max(localLinf, std::abs(error));
    }
  }

  const double globalL1Integral =
      dgsem::mpiAllReduceSum(localL1Integral, communicator);
  const double globalL2SquaredIntegral =
      dgsem::mpiAllReduceSum(localL2SquaredIntegral, communicator);
  const double globalLinf =
      dgsem::mpiAllReduceMax(localLinf, communicator);
  return {globalL1Integral / domainArea,
          std::sqrt(globalL2SquaredIntegral / domainArea), globalLinf};
}

Eigen::MatrixXd conservativeCellAverages(
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::Field2D& state) {
  Eigen::MatrixXd averages(state.numVars(), state.numElements());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    for (int element = 0; element < state.numElements(); ++element) {
      averages(variable, element) =
          0.25 * reference.weights().dot(state.var(variable).col(element));
    }
  }
  return averages;
}

double globalAverageConservativeResidual(
    const Eigen::MatrixXd& previousAverages,
    const Eigen::MatrixXd& currentAverages, double dt,
    int numGlobalElements, MPI_Comm communicator = MPI_COMM_WORLD) {
  if (previousAverages.rows() != currentAverages.rows() ||
      previousAverages.cols() != currentAverages.cols() || !(dt > 0.0) ||
      numGlobalElements <= 0) {
    throw std::invalid_argument(
        "Average conservative residual received incompatible inputs.");
  }
  const double localSum =
      ((currentAverages - previousAverages) / dt).cwiseAbs().sum();
  const double globalSum = dgsem::mpiAllReduceSum(localSum, communicator);
  return globalSum /
         (static_cast<double>(currentAverages.rows()) *
          static_cast<double>(numGlobalElements));
}

Eigen::Vector4d exactConservativeState(
    const dgsem::EulerEquation2D& equation, double x, double y) {
  return equation.primitiveToConservative(exactDensity(x, y, 0.0), 1.0,
                                          1.0, 1.0);
}

class ExactSteadyEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  using dgsem::HyperbolicBoundaryCondition2D::exteriorState;

  std::string name() const override {
    return "SystemsExample7ExactSteadyEulerBoundary2D";
  }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "Systems Example 7 boundary requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd&, double) const override {
    const auto* euler = dynamic_cast<const dgsem::EulerEquation2D*>(&equation);
    if (euler == nullptr) {
      throw std::invalid_argument(
          "Systems Example 7 boundary requires EulerEquation2D.");
    }
    return exactConservativeState(*euler, faceGeometry.coordinate(0),
                                  faceGeometry.coordinate(1));
  }
};

CaseResult runCase(int degree, int numElementsPerDirection,
                   const StudyOptions& options,
                   const dgsem::MPIEnvironment& mpi) {
  const dgsem::OrthonormalLegendre2D reference(degree);
  auto globalMesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference);
  if (mpi.size() > globalMesh->numElements()) {
    throw std::invalid_argument(
        "Systems Example 7 requires no more MPI ranks than elements.");
  }

  const dgsem::StaticElementPartition2D partition(
      globalMesh->numElements(), mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      dgsem::buildStaticLocalCartesianMesh2D(*globalMesh, partition,
                                             reference);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Systems Example 7 produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto exactBoundary = std::make_shared<ExactSteadyEulerBoundary2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  boundary->registerBoundary("left", exactBoundary)
      .registerBoundary("right", exactBoundary)
      .registerBoundary("bottom", exactBoundary)
      .registerBoundary("top", exactBoundary);
  auto volumeIntegral =
      std::make_shared<dgsem::StandardVolumeIntegral2D>();
  dgsem::DGSpatialOperator2D spatial(reference, localMesh.meshPtr(), equation,
                                     surfaceFlux, boundary, volumeIntegral);
  dgsem::RK4Integrator2D integrator;
  dgsem::NoOpHyperbolicStageHook2D stageHook;

  dgsem::Field2D state = spatial.sample([&](double x, double y) {
    return exactConservativeState(*equation, x, y);
  });

  const auto start = std::chrono::steady_clock::now();
  double timeValue = 0.0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
  double finalResidual = std::numeric_limits<double>::quiet_NaN();
  long long numSteps = 0;
  std::vector<ResidualSample> residualSamples;
  while (timeValue < kEndTime) {
    const double estimatedDt = spatial.estimateGlobalHyperbolicDt(
        state, options.cfl, mpi.communicator());
    const double dt = std::min(estimatedDt, kEndTime - timeValue);
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      throw std::runtime_error(
          "Systems Example 7 produced an invalid time step.");
    }

    const long long nextStep = numSteps + 1;
    const bool finalStep = timeValue + dt >= kEndTime;
    const bool sampleResidual =
        nextStep == 1 ||
        nextStep % static_cast<long long>(options.residualInterval) == 0 ||
        finalStep;
    Eigen::MatrixXd previousAverages;
    if (sampleResidual) {
      previousAverages = conservativeCellAverages(reference, state);
    }

    integrator.stepHyperbolicWithMPIInterfaceFaces(
        spatial, state, timeValue, dt, localMesh, stageHook,
        mpi.communicator());
    timeValue += dt;
    numSteps = nextStep;
    minDt = std::min(minDt, dt);
    maxDt = std::max(maxDt, dt);

    if (sampleResidual) {
      const Eigen::MatrixXd currentAverages =
          conservativeCellAverages(reference, state);
      finalResidual = globalAverageConservativeResidual(
          previousAverages, currentAverages, dt,
          globalMesh->numElements(), mpi.communicator());
      residualSamples.push_back(
          {degree, numElementsPerDirection, numSteps, timeValue,
           finalResidual});
    }

    if (mpi.isRoot() && options.progressInterval > 0 &&
        numSteps % options.progressInterval == 0) {
      std::cout << "  progress: step=" << numSteps << ", t=" << timeValue
                << ", dt=" << dt;
      if (sampleResidual) {
        std::cout << ", average residual=" << finalResidual;
      }
      std::cout << std::endl;
    }
  }
  const double localElapsed = std::chrono::duration<double>(
                                  std::chrono::steady_clock::now() - start)
                                  .count();
  const double elapsed =
      dgsem::mpiAllReduceMax(localElapsed, mpi.communicator());

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != globalMesh->numElements()) {
    throw std::runtime_error(
        "Systems Example 7 MPI partition does not cover the global mesh.");
  }

  const auto errors = computeNormalizedDensityErrors(
      reference, localMesh, state, numElementsPerDirection,
      numElementsPerDirection, kEndTime, mpi.communicator());
  return {errors, numSteps, minDt, maxDt, elapsed, finalResidual,
          std::move(residualSamples)};
}

void writeConvergenceCsv(
    const std::filesystem::path& path,
    const std::vector<ConvergenceRow>& rows,
    const StudyOptions& options) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error(
        "Cannot open Systems Example 7 convergence CSV: " + path.string());
  }

  output << "degree,num_elements_x,num_elements_y,num_ranks,mesh_size,"
            "domain_area,cfl,time_end,num_steps,min_dt,max_dt,"
            "elapsed_seconds,final_average_conservative_residual,"
            "density_mean_l1_error,density_rms_l2_error,density_linf_error,"
            "density_l1_order,density_l2_order,density_linf_order,"
            "expected_order,postprocessing_degree\n";
  output << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    output << row.degree << ',' << row.numElements << ',' << row.numElements
           << ',' << row.numRanks << ',' << row.meshSize << ',' << 4.0
           << ',' << options.cfl << ',' << kEndTime << ','
           << row.result.numSteps << ',' << row.result.minDt << ','
           << row.result.maxDt << ',' << row.result.elapsedSeconds << ','
           << row.result.finalAverageConservativeResidual << ','
           << row.result.errors.l1 << ',' << row.result.errors.l2 << ','
           << row.result.errors.linf << ',';
    writeMaybeNan(output, row.l1Order);
    output << ',';
    writeMaybeNan(output, row.l2Order);
    output << ',';
    writeMaybeNan(output, row.linfOrder);
    output << ',' << (row.degree + 1) << ',' << (2 * row.degree + 3)
           << '\n';
  }
}

void writeResidualCsv(const std::filesystem::path& path,
                      const std::vector<ConvergenceRow>& rows) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error(
        "Cannot open Systems Example 7 residual CSV: " + path.string());
  }
  output << "degree,num_elements_x,num_elements_y,num_ranks,step,time,"
            "average_conservative_residual\n";
  output << std::setprecision(16);
  for (const ConvergenceRow& row : rows) {
    for (const ResidualSample& sample : row.result.residualSamples) {
      output << sample.degree << ',' << sample.numElements << ','
             << sample.numElements << ',' << row.numRanks << ','
             << sample.step << ',' << sample.time << ','
             << sample.averageConservativeResidual << '\n';
    }
  }
}

void printHelp() {
  std::cout
      << "Systems.pdf Example 7 MPI convergence\n"
      << "Options:\n"
      << "  --degrees LIST           comma-separated degrees (default 1,2,3)\n"
      << "  --meshes LIST            comma-separated Nx=Ny values "
         "(default 40,60,80,100)\n"
      << "  --cfl VALUE              CFL number (default 0.3)\n"
      << "  --progress-interval N    print every N steps; 0 disables\n"
      << "  --residual-interval N    save residual every N steps\n"
      << "  --output-dir PATH        result directory\n";
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const StudyOptions options = parseStudyOptions(
      argc, argv, kPaperMeshSizes, kDefaultOutputDirectory);
  if (options.showHelp) {
    if (mpi.isRoot()) {
      printHelp();
    }
    return 0;
  }

  if (mpi.isRoot()) {
    std::cout << "Systems.pdf Example 7: 2D Euler steady-state MPI "
                 "convergence\n"
              << "rho=1+0.2*sin(x-y), u=1, v=1, p=1\n"
              << "Domain       : [0,2] x [0,2]\n"
              << "Boundary     : exact analytic state on all four sides\n"
              << "Surface flux : Rusanov\n"
              << "Volume       : StandardVolumeIntegral2D\n"
              << "Integrator   : RK4\n"
              << "CFL          : " << options.cfl << '\n'
              << "MPI ranks    : " << mpi.size() << '\n'
              << "Error norms  : mean L1, RMS L2, Linf; domain area=4\n"
              << "Postprocess  : degree 2*N+3 LGL quadrature\n"
              << "Residual     : mean absolute conservative cell-average "
                 "time derivative\n";
  }

  std::vector<ConvergenceRow> rows;
  for (int degree : options.degrees) {
    NormalizedDensityErrors previousErrors;
    int previousMeshSize = 0;
    for (int meshSize : options.meshSizes) {
      if (mpi.isRoot()) {
        std::cout << "Starting N=" << degree << ", mesh=" << meshSize
                  << 'x' << meshSize << std::endl;
      }
      CaseResult result = runCase(degree, meshSize, options, mpi);
      ConvergenceRow row;
      row.degree = degree;
      row.numElements = meshSize;
      row.numRanks = mpi.size();
      row.meshSize = 2.0 / static_cast<double>(meshSize);
      row.result = std::move(result);
      if (previousMeshSize > 0) {
        row.l1Order = observedOrder(
            previousErrors.l1, row.result.errors.l1, previousMeshSize,
            meshSize);
        row.l2Order = observedOrder(
            previousErrors.l2, row.result.errors.l2, previousMeshSize,
            meshSize);
        row.linfOrder = observedOrder(
            previousErrors.linf, row.result.errors.linf, previousMeshSize,
            meshSize);
      }
      rows.push_back(std::move(row));
      const ConvergenceRow& storedRow = rows.back();

      if (mpi.isRoot()) {
        std::cout << std::setprecision(10)
                  << "Finished N=" << degree << ", mesh=" << meshSize
                  << 'x' << meshSize << ", L1="
                  << storedRow.result.errors.l1 << ", L2="
                  << storedRow.result.errors.l2 << ", Linf="
                  << storedRow.result.errors.linf;
        if (!std::isnan(storedRow.l2Order)) {
          std::cout << ", orders=(" << storedRow.l1Order << ','
                    << storedRow.l2Order << ',' << storedRow.linfOrder
                    << ')';
        }
        std::cout << ", residual="
                  << storedRow.result.finalAverageConservativeResidual
                  << ", steps=" << storedRow.result.numSteps
                  << ", wall=" << storedRow.result.elapsedSeconds << " s"
                  << std::endl;
      }
      previousErrors = storedRow.result.errors;
      previousMeshSize = meshSize;
    }
  }

  if (mpi.isRoot()) {
    std::filesystem::create_directories(options.outputDirectory);
    const std::string rankSuffix =
        "_ranks" + std::to_string(mpi.size()) + ".csv";
    const std::filesystem::path convergencePath =
        options.outputDirectory /
        ("systems_example7_convergence_mpi" + rankSuffix);
    const std::filesystem::path residualPath =
        options.outputDirectory /
        ("systems_example7_residual_mpi" + rankSuffix);
    writeConvergenceCsv(convergencePath, rows, options);
    writeResidualCsv(residualPath, rows);
    std::cout << "Wrote: " << convergencePath << '\n'
              << "Wrote: " << residualPath << std::endl;
  }
  return 0;
}
