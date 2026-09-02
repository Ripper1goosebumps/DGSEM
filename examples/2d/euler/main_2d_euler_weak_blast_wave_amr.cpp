#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kGamma = 1.4;
constexpr double kDomainMinimum = -1.0;
constexpr double kDomainMaximum = 1.0;
constexpr double kBlastRadius = 0.2;
constexpr double kInitialDensity = 1.1;
constexpr double kInnerPressure = 3.0;
constexpr double kOuterPressure = 1.0;

struct RunConfiguration {
  int rootElementsX = 8;
  int rootElementsY = 8;
  int degree = 4;
  int baseLevel = 0;
  int mediumLevel = 1;
  int maximumLevel = 2;
  int amrInterval = 5;
  int coarseningDelay = 1;
  double mediumThreshold = 0.05;
  double maximumThreshold = 0.1;
  std::optional<double> mediumCoarseningThreshold;
  std::optional<double> maximumCoarseningThreshold;
  double loehnerWaveFilter = 0.2;
  std::vector<std::string> amrIndicators{"density"};
  std::string indicatorCombination = "maximum";
  std::vector<double> indicatorWeights;
  double cfl = 0.5;
  double endTime = 1.2;
  double saveInterval = 0.2;
  int analysisInterval = 400;
  int restartInterval = 0;
  double densityFloor = 1.0e-12;
  double pressureFloor = 1.0e-12;
  bool useTwistedMesh = true;
  bool writeOutput = true;
  bool requireAmr = false;
  bool requireNonconforming = false;
  std::filesystem::path outputDirectory =
      "docs/results/2d/euler/weak_blast_wave_amr";
  std::filesystem::path restartFile;
};

struct SolutionSummary {
  double minimumDensity = std::numeric_limits<double>::infinity();
  double maximumDensity = -std::numeric_limits<double>::infinity();
  double minimumPressure = std::numeric_limits<double>::infinity();
  double maximumPressure = -std::numeric_limits<double>::infinity();
  double maximumMach = 0.0;
};

void printUsage(const char* executable) {
  std::cout
      << "Usage: " << executable << " [options]\n"
      << "\nTrixi-style 2D Euler weak blast wave with dynamic AMR.\n\n"
      << "  --root-nx N              Root elements in x (default: 8)\n"
      << "  --root-ny N              Root elements in y (default: 8)\n"
      << "  --degree N               DG polynomial degree (default: 4)\n"
      << "  --base-level N           Coarsest AMR level (default: 0)\n"
      << "  --medium-level N         Intermediate target level (default: 1)\n"
      << "  --max-level N            Finest AMR level (default: 2)\n"
      << "  --medium-threshold X     Medium-level refinement threshold (default: 0.05)\n"
      << "  --max-threshold X        Maximum-level refinement threshold (default: 0.1)\n"
      << "  --medium-coarsen-threshold X  Lower medium-level hysteresis threshold\n"
      << "  --max-coarsen-threshold X     Lower maximum-level hysteresis threshold\n"
      << "  --wave-filter X          Lohner wave filter (default: 0.2)\n"
      << "  --amr-indicators LIST    Comma-separated density, pressure, density-pressure,\n"
         "                           entropy, vorticity, hg (default: density)\n"
      << "  --indicator-combination MODE  maximum or weighted (default: maximum)\n"
      << "  --indicator-weights LIST      Comma-separated weights for weighted mode\n"
      << "  --amr-interval N         Accepted steps between AMR (default: 5)\n"
      << "  --coarsening-delay K     Consecutive runtime coarsen requests "
         "(default: 1)\n"
      << "  --cfl X                  Adaptive CFL number (default: 0.5)\n"
      << "  --t-end X                Final time (default: 1.2)\n"
      << "  --save-interval X        Physical time between snapshots (default: 0.2)\n"
      << "  --analysis-interval N    Accepted steps between analysis rows (default: 400)\n"
      << "  --restart-interval N     Steps between restart files, plus final; "
         "0 disables (default: 0)\n"
      << "  --restart-file PATH      Resume mesh, solution, time, and step count from PATH\n"
      << "  --density-floor X        Positivity density floor\n"
      << "  --pressure-floor X       Positivity pressure floor\n"
      << "  --output-dir PATH        CSV output directory\n"
      << "  --no-twist               Use a Cartesian rather than twisted mesh\n"
      << "  --no-output              Do not write CSV files\n"
      << "  --require-amr            Fail unless a mesh-changing AMR cycle occurs\n"
      << "  --require-nonconforming  Fail unless the final mesh has a mortar\n"
      << "  --help                   Show this message\n";
}

int parseInteger(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const int value = std::stoi(text, &consumed);
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(option) +
                                " requires an integer value.");
  }
  return value;
}

double parseDouble(const std::string& text, const char* option) {
  std::size_t consumed = 0;
  const double value = std::stod(text, &consumed);
  if (consumed != text.size() || !std::isfinite(value)) {
    throw std::invalid_argument(std::string(option) +
                                " requires a finite numeric value.");
  }
  return value;
}

std::vector<std::string> parseCommaSeparatedStrings(
    const std::string& text, const char* option) {
  std::vector<std::string> values;
  std::istringstream input(text);
  std::string value;
  while (std::getline(input, value, ',')) {
    const std::size_t first = value.find_first_not_of(" \t");
    const std::size_t last = value.find_last_not_of(" \t");
    if (first == std::string::npos) {
      throw std::invalid_argument(std::string(option) +
                                  " contains an empty entry.");
    }
    values.push_back(value.substr(first, last - first + 1));
  }
  if (values.empty() || (!text.empty() && text.back() == ',')) {
    throw std::invalid_argument(std::string(option) +
                                " requires a nonempty comma-separated list.");
  }
  return values;
}

std::vector<double> parseCommaSeparatedDoubles(
    const std::string& text, const char* option) {
  const std::vector<std::string> entries =
      parseCommaSeparatedStrings(text, option);
  std::vector<double> values;
  values.reserve(entries.size());
  for (const std::string& entry : entries) {
    values.push_back(parseDouble(entry, option));
  }
  return values;
}

bool isSupportedAMRIndicator(const std::string& name) {
  return name == "density" || name == "pressure" ||
         name == "density-pressure" || name == "entropy" ||
         name == "vorticity" || name == "hg";
}

dgsem::EulerAMRIndicatorVariable2D parseEulerAMRIndicatorVariable(
    const std::string& name) {
  if (name == "density") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensity;
  }
  if (name == "pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kPressure;
  }
  if (name == "density-pressure") {
    return dgsem::EulerAMRIndicatorVariable2D::kDensityPressure;
  }
  if (name == "entropy") {
    return dgsem::EulerAMRIndicatorVariable2D::kEntropy;
  }
  if (name == "vorticity") {
    return dgsem::EulerAMRIndicatorVariable2D::kVorticity;
  }
  throw std::invalid_argument("Indicator '" + name +
                              "' is not a Lohner Euler indicator.");
}

std::string joinStrings(const std::vector<std::string>& values) {
  std::ostringstream output;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      output << ';';
    }
    output << values[index];
  }
  return output.str();
}

std::string joinDoubles(const std::vector<double>& values) {
  std::ostringstream output;
  output << std::setprecision(16);
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) {
      output << ';';
    }
    output << values[index];
  }
  return output.str();
}

RunConfiguration parseArguments(int argc, char* argv[]) {
  RunConfiguration config;
  for (int argumentIndex = 1; argumentIndex < argc; ++argumentIndex) {
    const std::string argument = argv[argumentIndex];
    const auto requireValue = [&](const char* option) -> std::string {
      if (argumentIndex + 1 >= argc) {
        throw std::invalid_argument(std::string(option) +
                                    " requires a value.");
      }
      return argv[++argumentIndex];
    };

    if (argument == "--root-nx") {
      config.rootElementsX =
          parseInteger(requireValue("--root-nx"), "--root-nx");
    } else if (argument == "--root-ny") {
      config.rootElementsY =
          parseInteger(requireValue("--root-ny"), "--root-ny");
    } else if (argument == "--degree") {
      config.degree = parseInteger(requireValue("--degree"), "--degree");
    } else if (argument == "--base-level") {
      config.baseLevel =
          parseInteger(requireValue("--base-level"), "--base-level");
    } else if (argument == "--medium-level") {
      config.mediumLevel =
          parseInteger(requireValue("--medium-level"), "--medium-level");
    } else if (argument == "--max-level") {
      config.maximumLevel =
          parseInteger(requireValue("--max-level"), "--max-level");
    } else if (argument == "--medium-threshold") {
      config.mediumThreshold = parseDouble(
          requireValue("--medium-threshold"), "--medium-threshold");
    } else if (argument == "--max-threshold") {
      config.maximumThreshold =
          parseDouble(requireValue("--max-threshold"), "--max-threshold");
    } else if (argument == "--medium-coarsen-threshold") {
      config.mediumCoarseningThreshold = parseDouble(
          requireValue("--medium-coarsen-threshold"),
          "--medium-coarsen-threshold");
    } else if (argument == "--max-coarsen-threshold") {
      config.maximumCoarseningThreshold = parseDouble(
          requireValue("--max-coarsen-threshold"),
          "--max-coarsen-threshold");
    } else if (argument == "--wave-filter") {
      config.loehnerWaveFilter =
          parseDouble(requireValue("--wave-filter"), "--wave-filter");
    } else if (argument == "--amr-indicators") {
      config.amrIndicators = parseCommaSeparatedStrings(
          requireValue("--amr-indicators"), "--amr-indicators");
    } else if (argument == "--indicator-combination") {
      config.indicatorCombination = requireValue("--indicator-combination");
    } else if (argument == "--indicator-weights") {
      config.indicatorWeights = parseCommaSeparatedDoubles(
          requireValue("--indicator-weights"), "--indicator-weights");
    } else if (argument == "--amr-interval") {
      config.amrInterval = parseInteger(requireValue("--amr-interval"),
                                        "--amr-interval");
    } else if (argument == "--coarsening-delay") {
      config.coarseningDelay =
          parseInteger(requireValue("--coarsening-delay"),
                       "--coarsening-delay");
    } else if (argument == "--cfl") {
      config.cfl = parseDouble(requireValue("--cfl"), "--cfl");
    } else if (argument == "--t-end") {
      config.endTime = parseDouble(requireValue("--t-end"), "--t-end");
    } else if (argument == "--save-interval") {
      config.saveInterval = parseDouble(requireValue("--save-interval"),
                                        "--save-interval");
    } else if (argument == "--analysis-interval") {
      config.analysisInterval =
          parseInteger(requireValue("--analysis-interval"),
                       "--analysis-interval");
    } else if (argument == "--restart-interval") {
      config.restartInterval =
          parseInteger(requireValue("--restart-interval"),
                       "--restart-interval");
    } else if (argument == "--restart-file") {
      config.restartFile = requireValue("--restart-file");
    } else if (argument == "--density-floor") {
      config.densityFloor = parseDouble(requireValue("--density-floor"),
                                        "--density-floor");
    } else if (argument == "--pressure-floor") {
      config.pressureFloor = parseDouble(requireValue("--pressure-floor"),
                                         "--pressure-floor");
    } else if (argument == "--output-dir") {
      config.outputDirectory = requireValue("--output-dir");
    } else if (argument == "--no-twist") {
      config.useTwistedMesh = false;
    } else if (argument == "--no-output") {
      config.writeOutput = false;
    } else if (argument == "--require-amr") {
      config.requireAmr = true;
    } else if (argument == "--require-nonconforming") {
      config.requireNonconforming = true;
    } else if (argument == "--help") {
      printUsage(argv[0]);
      std::exit(0);
    } else {
      throw std::invalid_argument("Unknown command-line option: " + argument);
    }
  }

  if (config.rootElementsX < 1 || config.rootElementsY < 1) {
    throw std::invalid_argument("Root element counts must be positive.");
  }
  if (config.degree < 1) {
    throw std::invalid_argument("DG polynomial degree must be positive.");
  }
  if (config.baseLevel < 0 || config.mediumLevel < config.baseLevel ||
      config.maximumLevel < config.mediumLevel) {
    throw std::invalid_argument(
        "Require 0 <= base-level <= medium-level <= max-level.");
  }
  if (config.amrInterval < 1) {
    throw std::invalid_argument("AMR interval must be positive.");
  }
  if (config.coarseningDelay < 1) {
    throw std::invalid_argument("AMR coarsening delay must be positive.");
  }
  if (config.restartInterval < 0) {
    throw std::invalid_argument("Restart interval must be nonnegative.");
  }
  if (config.mediumThreshold < 0.0 ||
      config.maximumThreshold < config.mediumThreshold) {
    throw std::invalid_argument(
        "Require 0 <= medium-threshold <= max-threshold.");
  }
  for (std::size_t index = 0; index < config.amrIndicators.size(); ++index) {
    const std::string& name = config.amrIndicators[index];
    if (!isSupportedAMRIndicator(name)) {
      throw std::invalid_argument(
          "Unsupported AMR indicator '" + name +
          "'. Choose density, pressure, density-pressure, entropy, "
          "vorticity, or hg.");
    }
    if (std::find(config.amrIndicators.begin(),
                  config.amrIndicators.begin() +
                      static_cast<std::ptrdiff_t>(index),
                  name) != config.amrIndicators.begin() +
                               static_cast<std::ptrdiff_t>(index)) {
      throw std::invalid_argument("Duplicate AMR indicator '" + name +
                                  "'.");
    }
  }
  if (config.indicatorCombination != "maximum" &&
      config.indicatorCombination != "weighted") {
    throw std::invalid_argument(
        "--indicator-combination must be maximum or weighted.");
  }
  if (config.indicatorCombination == "maximum" &&
      !config.indicatorWeights.empty()) {
    throw std::invalid_argument(
        "--indicator-weights is valid only with weighted combination.");
  }
  if (config.indicatorCombination == "weighted") {
    if (!config.indicatorWeights.empty() &&
        config.indicatorWeights.size() != config.amrIndicators.size()) {
      throw std::invalid_argument(
          "Weighted combination requires one weight per AMR indicator.");
    }
    double weightSum = 0.0;
    for (const double weight : config.indicatorWeights) {
      if (weight < 0.0) {
        throw std::invalid_argument("AMR indicator weights must be nonnegative.");
      }
      weightSum += weight;
    }
    if (!config.indicatorWeights.empty() && !(weightSum > 0.0)) {
      throw std::invalid_argument(
          "At least one AMR indicator weight must be positive.");
    }
    if (config.indicatorWeights.empty()) {
      config.indicatorWeights.assign(config.amrIndicators.size(), 1.0);
    }
  }
  if (!(config.loehnerWaveFilter > 0.0) || !(config.cfl > 0.0) ||
      config.endTime < 0.0 || !(config.saveInterval > 0.0) ||
      config.analysisInterval < 1 || !(config.densityFloor > 0.0) ||
      !(config.pressureFloor > 0.0)) {
    throw std::invalid_argument(
        "Wave filter, CFL, save interval, analysis interval, and positivity "
        "floors must be positive; t-end must be nonnegative.");
  }
  if (config.requireAmr && config.endTime <= 0.0) {
    throw std::invalid_argument("--require-amr requires a positive t-end.");
  }
  if (config.writeOutput && config.outputDirectory.empty()) {
    throw std::invalid_argument("Output directory must not be empty.");
  }
  if (config.restartInterval > 0 && !config.writeOutput) {
    throw std::invalid_argument(
        "--restart-interval requires output to be enabled.");
  }
  return config;
}

Eigen::Vector2d twistMapping(double xi, double eta) {
  const double y = eta + 0.125 * std::cos(1.5 * kPi * xi) *
                             std::cos(0.5 * kPi * eta);
  const double x = xi + 0.125 * std::cos(0.5 * kPi * xi) *
                            std::cos(2.0 * kPi * y);
  return Eigen::Vector2d(x, y);
}

class TwistedPeriodicRootMesh2D final : public dgsem::Mesh2D {
 public:
  TwistedPeriodicRootMesh2D(
      int numElementsX, int numElementsY,
      const dgsem::OrthonormalLegendre2D& reference)
      : numNodesPerElement_(reference.numNodes()),
        numFaceNodes_(reference.numFaceNodes()) {
    const dgsem::CartesianPeriodicFaces2D periodic{true, true};
    const dgsem::CartesianQuadMesh2D logicalMesh(
        kDomainMinimum, kDomainMaximum, kDomainMinimum, kDomainMaximum,
        numElementsX, numElementsY, reference, periodic);
    topology_ = logicalMesh.topology();

    for (int node = 0; node < topology_.numGlobalNodes; ++node) {
      const Eigen::Vector2d mapped =
          twistMapping(topology_.nodeX(node), topology_.nodeY(node));
      topology_.nodeX(node) = mapped.x();
      topology_.nodeY(node) = mapped.y();
    }

    geometry_.x.setZero(reference.numNodes(), topology_.numElements);
    geometry_.y.setZero(reference.numNodes(), topology_.numElements);
    const double logicalDx =
        (kDomainMaximum - kDomainMinimum) /
        static_cast<double>(numElementsX);
    const double logicalDy =
        (kDomainMaximum - kDomainMinimum) /
        static_cast<double>(numElementsY);
    for (int j = 0; j < numElementsY; ++j) {
      const double etaBottom = kDomainMinimum + logicalDy * j;
      const double etaTop = etaBottom + logicalDy;
      for (int i = 0; i < numElementsX; ++i) {
        const double xiLeft = kDomainMinimum + logicalDx * i;
        const double xiRight = xiLeft + logicalDx;
        const int element = j * numElementsX + i;
        for (int node = 0; node < reference.numNodes(); ++node) {
          const double r = reference.rNodes()(node);
          const double s = reference.sNodes()(node);
          const double xi = 0.5 * ((1.0 - r) * xiLeft +
                                   (1.0 + r) * xiRight);
          const double eta = 0.5 * ((1.0 - s) * etaBottom +
                                    (1.0 + s) * etaTop);
          const Eigen::Vector2d mapped = twistMapping(xi, eta);
          geometry_.x(node, element) = mapped.x();
          geometry_.y(node, element) = mapped.y();
        }
      }
    }
    dgsem::rebuildDiscreteCurvilinearMetricTerms2D(geometry_, reference);
  }

  int numElements() const noexcept override { return topology_.numElements; }
  int numGlobalNodes() const noexcept override {
    return topology_.numGlobalNodes;
  }
  int numFaces() const noexcept override { return topology_.numFaces; }
  int numNodesPerElement() const noexcept override {
    return numNodesPerElement_;
  }
  int numFaceNodes() const noexcept override { return numFaceNodes_; }
  int numFacesPerElement() const noexcept override {
    return dgsem::OrthonormalLegendre2D::kNumFaces;
  }
  const dgsem::MeshTopology2D& topology() const noexcept override {
    return topology_;
  }

  const Eigen::MatrixXd& x() const noexcept override { return geometry_.x; }
  const Eigen::MatrixXd& y() const noexcept override { return geometry_.y; }
  const Eigen::MatrixXd& xr() const noexcept override {
    return geometry_.xr;
  }
  const Eigen::MatrixXd& xs() const noexcept override {
    return geometry_.xs;
  }
  const Eigen::MatrixXd& yr() const noexcept override {
    return geometry_.yr;
  }
  const Eigen::MatrixXd& ys() const noexcept override {
    return geometry_.ys;
  }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return geometry_.jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override {
    return geometry_.rx;
  }
  const Eigen::MatrixXd& sx() const noexcept override {
    return geometry_.sx;
  }
  const Eigen::MatrixXd& ry() const noexcept override {
    return geometry_.ry;
  }
  const Eigen::MatrixXd& sy() const noexcept override {
    return geometry_.sy;
  }
  const Eigen::MatrixXd& faceNodeX() const noexcept override {
    return geometry_.faceNodeX;
  }
  const Eigen::MatrixXd& faceNodeY() const noexcept override {
    return geometry_.faceNodeY;
  }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override {
    return geometry_.faceNormalsX;
  }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override {
    return geometry_.faceNormalsY;
  }
  const Eigen::MatrixXd& faceJacobians() const noexcept override {
    return geometry_.faceJacobians;
  }
  dgsem::FaceGeometry2D faceGeometry(int element,
                                     int localFace) const override {
    return dgsem::extractQuadFaceGeometry2D(
        geometry_, element, localFace, numFaceNodes_);
  }

 private:
  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  dgsem::MeshTopology2D topology_;
  dgsem::ElementGeometryCache2D geometry_;
};

std::shared_ptr<dgsem::Mesh2D> makeRootMesh(
    const RunConfiguration& config,
    const dgsem::OrthonormalLegendre2D& reference) {
  const dgsem::CartesianPeriodicFaces2D periodic{true, true};
  if (!config.useTwistedMesh) {
    return std::make_shared<dgsem::CartesianQuadMesh2D>(
        kDomainMinimum, kDomainMaximum, kDomainMinimum, kDomainMaximum,
        config.rootElementsX, config.rootElementsY, reference, periodic);
  }

  return std::make_shared<TwistedPeriodicRootMesh2D>(
      config.rootElementsX, config.rootElementsY, reference);
}

Eigen::Vector4d weakBlastInitialState(
    const dgsem::EulerEquation2D& equation, double x, double y) {
  const double radius = std::hypot(x, y);
  const double pressure =
      radius > kBlastRadius ? kOuterPressure : kInnerPressure;
  return equation.primitiveToConservative(kInitialDensity, 0.0, 0.0,
                                          pressure);
}

Eigen::Vector4d nodalState(const dgsem::AdaptiveField2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

std::array<double, 4> conservedIntegrals(
    const dgsem::AdaptiveAMRState2D& state,
    const dgsem::OrthonormalLegendre2D& reference) {
  std::array<double, 4> integrals{};
  for (int variable = 0; variable < 4; ++variable) {
    for (int element = 0; element < state.solution().numElements();
         ++element) {
      integrals[static_cast<std::size_t>(variable)] +=
          (reference.weights().array() *
           state.geometry().elements().jacobian.col(element).array() *
           state.solution().var(variable).col(element).array())
              .sum();
    }
  }
  return integrals;
}

SolutionSummary summarizeSolution(const dgsem::AdaptiveAMRState2D& state,
                                  const dgsem::EulerEquation2D& equation) {
  SolutionSummary summary;
  for (int element = 0; element < state.solution().numElements(); ++element) {
    for (int node = 0; node < state.solution().numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          nodalState(state.solution(), node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      if (!conservative.allFinite() || !std::isfinite(density) ||
          !std::isfinite(pressure) || density <= 0.0 || pressure <= 0.0) {
        std::ostringstream message;
        message << "Euler AMR solution lost admissibility at element "
                << element << ", node " << node << ".";
        throw std::runtime_error(message.str());
      }
      const double mach = equation.velocity(conservative).norm() /
                          equation.soundSpeed(conservative);
      summary.minimumDensity = std::min(summary.minimumDensity, density);
      summary.maximumDensity = std::max(summary.maximumDensity, density);
      summary.minimumPressure = std::min(summary.minimumPressure, pressure);
      summary.maximumPressure = std::max(summary.maximumPressure, pressure);
      summary.maximumMach = std::max(summary.maximumMach, mach);
    }
  }
  return summary;
}

std::vector<std::size_t> levelHistogram(
    const dgsem::AdaptiveAMRState2D& state) {
  std::vector<std::size_t> histogram(
      static_cast<std::size_t>(state.forest().maximumLeafLevel() + 1), 0);
  for (const dgsem::CellId2D& cell :
       state.solution().layout().leafCells()) {
    ++histogram[static_cast<std::size_t>(cell.level())];
  }
  return histogram;
}

double relativeConservationError(double finalValue, double initialValue) {
  return std::abs(finalValue - initialValue) /
         std::max(1.0, std::abs(initialValue));
}

std::vector<double> makeInteriorTimeStops(double startTime, double endTime,
                                          double saveInterval) {
  std::vector<double> timeStops;
  const double tolerance =
      64.0 * std::numeric_limits<double>::epsilon() *
      std::max({1.0, std::abs(startTime), std::abs(endTime)});
  for (std::size_t index = 1;; ++index) {
    const double time = static_cast<double>(index) * saveInterval;
    if (!std::isfinite(time) || time >= endTime - tolerance) {
      break;
    }
    if (time <= startTime + tolerance) {
      continue;
    }
    if (!timeStops.empty() && !(time > timeStops.back())) {
      throw std::runtime_error(
          "Snapshot interval is too small to produce distinct time stops.");
    }
    timeStops.push_back(time);
  }
  return timeStops;
}

std::filesystem::path snapshotPath(
    const std::filesystem::path& outputDirectory,
    std::size_t snapshotIndex, double time) {
  std::ostringstream filename;
  filename << "weak_blast_wave_amr_solution_" << std::setw(4)
           << std::setfill('0') << snapshotIndex << "_t" << std::fixed
           << std::setprecision(6) << time << ".csv";
  return outputDirectory / filename.str();
}

std::filesystem::path restartPath(
    const std::filesystem::path& outputDirectory,
    std::size_t acceptedSteps) {
  std::ostringstream filename;
  filename << "weak_blast_wave_amr_restart_step_" << std::setw(10)
           << std::setfill('0') << acceptedSteps << ".dgamr";
  return outputDirectory / filename.str();
}

std::string formatCellIds(const std::vector<dgsem::CellId2D>& cells) {
  std::ostringstream output;
  for (std::size_t index = 0; index < cells.size(); ++index) {
    if (index > 0) {
      output << ';';
    }
    output << cells[index].rootId() << ':' << cells[index].level() << ':'
           << cells[index].mortonPath();
  }
  return output.str();
}

void writeAmrCycleHeader(std::ostream& output) {
  output
      << "time,accepted_step,controller_evaluation,initial_condition,"
         "execution_mode,mesh_changed,mesh_revision_before,"
         "mesh_revision_after,old_leaf_count,new_leaf_count,leaf_delta,"
         "requested_refined_parents,balance_refined_parents,"
         "total_refined_parents,created_child_leaves,"
         "required_consecutive_coarsening_requests,"
         "controller_requested_coarsened_leaves,delayed_coarsened_leaves,"
         "requested_coarsened_leaves,candidate_coarsened_parents,"
         "coarsened_parents,removed_child_leaves,"
         "skipped_coarsened_parents,immediately_rerefined_parents,"
         "immediately_recoarsened_parents,requested_refined_parent_ids,"
         "balance_refined_parent_ids,requested_coarsened_leaf_ids,"
         "candidate_coarsened_parent_ids,coarsened_parent_ids,"
         "skipped_coarsened_parent_ids,"
         "controller_requested_coarsened_leaf_ids,"
         "delayed_coarsened_leaf_ids\n";
}

void writeAmrCycleRow(
    std::ostream& output,
    const dgsem::AdaptiveAMRCycleObservation2D& observation) {
  const dgsem::AMRStepResult2D& result = observation.result;
  const dgsem::AMRStepStatistics2D& statistics = result.statistics;
  const std::int64_t leafDelta =
      static_cast<std::int64_t>(statistics.newLeafCount) -
      static_cast<std::int64_t>(statistics.oldLeafCount);
  output << std::setprecision(16) << observation.time << ','
         << observation.acceptedSteps << ','
         << observation.controllerEvaluation << ','
         << static_cast<int>(observation.initialCondition) << ','
         << static_cast<int>(observation.executionMode) << ','
         << static_cast<int>(result.meshChanged()) << ','
         << result.meshRevisionBefore << ',' << result.meshRevisionAfter
         << ',' << statistics.oldLeafCount << ',' << statistics.newLeafCount
         << ',' << leafDelta << ','
         << statistics.requestedRefinedParentCount << ','
         << statistics.balanceRefinedParentCount << ','
         << statistics.refinedParentCount() << ','
         << 4 * statistics.refinedParentCount() << ','
         << observation.requiredConsecutiveCoarseningRequests << ','
         << observation.controllerRequestedCoarsenedLeaves.size() << ','
         << observation.delayedCoarsenedLeaves.size() << ','
         << statistics.requestedCoarsenedLeafCount << ','
         << statistics.candidateCoarsenedParentCount << ','
         << statistics.coarsenedParentCount << ','
         << 4 * statistics.coarsenedParentCount << ','
         << statistics.skippedCoarsenedParentCount << ','
         << observation.immediatelyRerefinedParentCount << ','
         << observation.immediatelyRecoarsenedParentCount << ','
         << formatCellIds(result.requestedRefinedParents) << ','
         << formatCellIds(result.balanceRefinedParents) << ','
         << formatCellIds(result.requestedCoarsenedLeaves) << ','
         << formatCellIds(result.candidateCoarsenedParents) << ','
         << formatCellIds(result.coarsenedParents) << ','
         << formatCellIds(result.skippedCoarsenedParents) << ','
         << formatCellIds(
                observation.controllerRequestedCoarsenedLeaves)
         << ',' << formatCellIds(observation.delayedCoarsenedLeaves) << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("Failed while writing AMR cycle CSV.");
  }
}

void writeAnalysisHeader(std::ostream& output, int maximumLevel) {
  output
      << "time,accepted_step,step_size,initial_state,final_state,"
         "scheduled_time_stop,amr_evaluated,mesh_changed,mesh_revision,"
         "leaf_elements,minimum_level,maximum_level,conforming_interfaces,"
         "mortars,minimum_density,maximum_density,minimum_pressure,"
         "maximum_pressure,maximum_mach,amr_indicator_minimum,"
         "amr_indicator_maximum,amr_indicator_mean,hg_alpha_minimum,"
         "hg_alpha_maximum,hg_alpha_mean,"
         "hg_active_elements,mass,momentum_x,momentum_y,total_energy,"
         "relative_mass_error,relative_momentum_x_error,"
         "relative_momentum_y_error,relative_total_energy_error";
  for (int level = 0; level <= maximumLevel; ++level) {
    output << ",leaf_elements_l" << level;
  }
  output << '\n';
}

void writeAnalysisRow(
    std::ostream& output,
    const dgsem::AdaptiveHyperbolicSolveObservation2D& observation,
    const dgsem::AdaptiveAMRState2D& state,
    const SolutionSummary& solutionSummary,
    const Eigen::VectorXd& amrIndicatorValues,
    const dgsem::HennemannGassnerIndicatorStats2D& hgStatistics,
    const std::array<double, 4>& initialConserved,
    const std::array<double, 4>& currentConserved,
    int maximumLevel) {
  output << std::setprecision(16)
         << observation.time << ',' << observation.acceptedSteps << ','
         << observation.stepSize << ','
         << static_cast<int>(observation.initialState) << ','
         << static_cast<int>(observation.finalState) << ','
         << static_cast<int>(observation.scheduledTimeStop) << ','
         << static_cast<int>(observation.amrEvaluated) << ','
         << static_cast<int>(observation.meshChanged) << ','
         << state.meshRevision() << ',' << state.forest().numLeaves() << ','
         << state.forest().minimumLeafLevel() << ','
         << state.forest().maximumLeafLevel() << ','
         << state.connectivity().interfaces.size() << ','
         << state.connectivity().mortars.size() << ','
         << solutionSummary.minimumDensity << ','
         << solutionSummary.maximumDensity << ','
         << solutionSummary.minimumPressure << ','
         << solutionSummary.maximumPressure << ','
         << solutionSummary.maximumMach << ','
         << amrIndicatorValues.minCoeff() << ','
         << amrIndicatorValues.maxCoeff() << ','
         << amrIndicatorValues.mean()
         << ',' << hgStatistics.minAlpha << ',' << hgStatistics.maxAlpha
         << ',' << hgStatistics.meanAlpha << ','
         << hgStatistics.activeElements;
  for (std::size_t variable = 0; variable < currentConserved.size();
       ++variable) {
    output << ',' << currentConserved[variable];
  }
  for (std::size_t variable = 0; variable < currentConserved.size();
       ++variable) {
    output << ','
           << relativeConservationError(currentConserved[variable],
                                        initialConserved[variable]);
  }
  const std::vector<std::size_t> histogram = levelHistogram(state);
  for (int level = 0; level <= maximumLevel; ++level) {
    const std::size_t count =
        static_cast<std::size_t>(level) < histogram.size()
            ? histogram[static_cast<std::size_t>(level)]
            : 0;
    output << ',' << count;
  }
  output << '\n';
  output.flush();
  if (!output) {
    throw std::runtime_error("Failed while writing AMR analysis CSV.");
  }
}

void writeSolutionCsv(
    const std::filesystem::path& path,
    const dgsem::AdaptiveAMRState2D& state,
    const dgsem::EulerEquation2D& equation,
    const Eigen::VectorXd& amrIndicatorValues,
    const Eigen::VectorXd& shockCapturingAlpha, double time) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Cannot open solution CSV: " + path.string());
  }
  output
      << "time,element,root_id,level,morton_path,node,x,y,rho,rho_u,rho_v,"
         "rho_e,u,v,p,mach,amr_indicator,hg_alpha\n";
  output << std::setprecision(16);

  for (int element = 0; element < state.solution().numElements(); ++element) {
    const dgsem::CellId2D& cell = state.solution().layout().cell(element);
    for (int node = 0; node < state.solution().numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative =
          nodalState(state.solution(), node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double mach = equation.velocity(conservative).norm() /
                          equation.soundSpeed(conservative);
      output << time << ',' << element << ',' << cell.rootId() << ','
             << cell.level() << ',' << cell.mortonPath() << ',' << node << ','
             << state.geometry().elements().x(node, element) << ','
             << state.geometry().elements().y(node, element) << ','
             << conservative(0) << ',' << conservative(1) << ','
             << conservative(2) << ',' << conservative(3) << ','
             << primitive(1) << ',' << primitive(2) << ',' << primitive(3)
             << ',' << mach << ',' << amrIndicatorValues(element) << ','
             << shockCapturingAlpha(element) << '\n';
    }
  }
}

void writeMetadataCsv(
    const std::filesystem::path& path, const RunConfiguration& config,
    const dgsem::AdaptiveAMRState2D& state,
    const dgsem::AdaptiveHyperbolicSolveStatistics2D& solveStatistics,
    const SolutionSummary& solutionSummary,
    const dgsem::HennemannGassnerIndicatorStats2D& hgStatistics,
    const Eigen::VectorXd& amrIndicatorValues,
    const std::array<double, 4>& initialConserved,
    const std::array<double, 4>& finalConserved,
    double conservationReferenceTime) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("Cannot open metadata CSV: " + path.string());
  }
  output << "key,value\n" << std::setprecision(16);
  output << "case,euler_weak_blast_wave_amr\n";
  output << "gamma," << kGamma << '\n';
  output << "root_elements_x," << config.rootElementsX << '\n';
  output << "root_elements_y," << config.rootElementsY << '\n';
  output << "degree," << config.degree << '\n';
  output << "twisted_mesh," << (config.useTwistedMesh ? 1 : 0) << '\n';
  output << "base_level," << config.baseLevel << '\n';
  output << "medium_level," << config.mediumLevel << '\n';
  output << "maximum_level," << config.maximumLevel << '\n';
  output << "medium_threshold," << config.mediumThreshold << '\n';
  output << "maximum_threshold," << config.maximumThreshold << '\n';
  output << "medium_coarsening_threshold,"
         << (config.mediumCoarseningThreshold.has_value()
                 ? std::to_string(*config.mediumCoarseningThreshold)
                 : "same_as_refinement_threshold")
         << '\n';
  output << "maximum_coarsening_threshold,"
         << (config.maximumCoarseningThreshold.has_value()
                 ? std::to_string(*config.maximumCoarseningThreshold)
                 : "same_as_refinement_threshold")
         << '\n';
  output << "loehner_wave_filter," << config.loehnerWaveFilter << '\n';
  output << "amr_indicators," << joinStrings(config.amrIndicators) << '\n';
  output << "amr_indicator_combination," << config.indicatorCombination
         << '\n';
  output << "amr_indicator_weights," << joinDoubles(config.indicatorWeights)
         << '\n';
  output << "amr_interval," << config.amrInterval << '\n';
  output << "coarsening_delay," << config.coarseningDelay << '\n';
  output << "cfl," << config.cfl << '\n';
  output << "save_interval," << config.saveInterval << '\n';
  output << "analysis_interval," << config.analysisInterval << '\n';
  output << "restart_interval," << config.restartInterval << '\n';
  output << "restart_input_file," << config.restartFile.string() << '\n';
  output << "conservation_reference_time," << conservationReferenceTime
         << '\n';
  output << "final_time," << solveStatistics.finalTime << '\n';
  output << "accepted_steps," << solveStatistics.acceptedStepsAtEnd << '\n';
  output << "accepted_steps_this_run," << solveStatistics.acceptedSteps
         << '\n';
  output << "accepted_steps_at_start,"
         << solveStatistics.acceptedStepsAtStart << '\n';
  output << "accepted_steps_at_end," << solveStatistics.acceptedStepsAtEnd
         << '\n';
  output << "controller_evaluations,"
         << solveStatistics.controllerEvaluations << '\n';
  output << "initial_adaptation_cycles,"
         << solveStatistics.initialAdaptationCycles << '\n';
  output << "runtime_adaptation_cycles,"
         << solveStatistics.runtimeAdaptationCycles << '\n';
  output << "mesh_changing_adaptation_cycles,"
         << solveStatistics.meshChangingAdaptationCycles << '\n';
  output << "scheduled_time_stops_reached,"
         << solveStatistics.scheduledTimeStopsReached << '\n';
  output << "observer_evaluations,"
         << solveStatistics.observerEvaluations << '\n';
  output << "amr_cycle_observer_evaluations,"
         << solveStatistics.amrObserverEvaluations << '\n';
  output << "total_requested_refined_parent_operations,"
         << solveStatistics.totalRequestedRefinedParentOperations << '\n';
  output << "total_balance_refined_parent_operations,"
         << solveStatistics.totalBalanceRefinedParentOperations << '\n';
  output << "total_controller_requested_coarsened_leaf_operations,"
         << solveStatistics.totalControllerRequestedCoarsenedLeafOperations
         << '\n';
  output << "total_delayed_coarsened_leaf_operations,"
         << solveStatistics.totalDelayedCoarsenedLeafOperations << '\n';
  output << "total_requested_coarsened_leaf_operations,"
         << solveStatistics.totalRequestedCoarsenedLeafOperations << '\n';
  output << "total_candidate_coarsened_parent_operations,"
         << solveStatistics.totalCandidateCoarsenedParentOperations << '\n';
  output << "total_coarsened_parent_operations,"
         << solveStatistics.totalCoarsenedParentOperations << '\n';
  output << "total_skipped_coarsened_parent_operations,"
         << solveStatistics.totalSkippedCoarsenedParentOperations << '\n';
  output << "immediately_rerefined_parent_operations,"
         << solveStatistics.immediatelyRerefinedParentOperations << '\n';
  output << "immediately_recoarsened_parent_operations,"
         << solveStatistics.immediatelyRecoarsenedParentOperations << '\n';
  output << "mesh_revision," << state.meshRevision() << '\n';
  output << "leaf_elements," << state.forest().numLeaves() << '\n';
  output << "conforming_interfaces," << state.connectivity().interfaces.size()
         << '\n';
  output << "mortars," << state.connectivity().mortars.size() << '\n';
  output << "minimum_density," << solutionSummary.minimumDensity << '\n';
  output << "maximum_density," << solutionSummary.maximumDensity << '\n';
  output << "minimum_pressure," << solutionSummary.minimumPressure << '\n';
  output << "maximum_pressure," << solutionSummary.maximumPressure << '\n';
  output << "maximum_mach," << solutionSummary.maximumMach << '\n';
  output << "amr_indicator_minimum," << amrIndicatorValues.minCoeff()
         << '\n';
  output << "amr_indicator_maximum," << amrIndicatorValues.maxCoeff()
         << '\n';
  output << "amr_indicator_mean," << amrIndicatorValues.mean() << '\n';
  output << "hg_alpha_minimum," << hgStatistics.minAlpha << '\n';
  output << "hg_alpha_maximum," << hgStatistics.maxAlpha << '\n';
  output << "hg_alpha_mean," << hgStatistics.meanAlpha << '\n';
  output << "hg_active_elements," << hgStatistics.activeElements << '\n';

  constexpr std::array<const char*, 4> conservedNames{
      "mass", "momentum_x", "momentum_y", "total_energy"};
  for (std::size_t variable = 0; variable < conservedNames.size();
       ++variable) {
    output << "initial_" << conservedNames[variable] << ','
           << initialConserved[variable] << '\n';
    output << "final_" << conservedNames[variable] << ','
           << finalConserved[variable] << '\n';
    output << "relative_conservation_error_" << conservedNames[variable]
           << ','
           << relativeConservationError(finalConserved[variable],
                                        initialConserved[variable])
           << '\n';
  }

  const std::vector<std::size_t> levels = levelHistogram(state);
  for (std::size_t level = 0; level < levels.size(); ++level) {
    output << "leaf_elements_level_" << level << ',' << levels[level] << '\n';
  }
}

void printSummary(
    const RunConfiguration& config,
    const dgsem::AdaptiveAMRState2D& state,
    const dgsem::AdaptiveHyperbolicSolveStatistics2D& solveStatistics,
    const SolutionSummary& solutionSummary,
    const dgsem::HennemannGassnerIndicatorStats2D& hgStatistics,
    const Eigen::VectorXd& amrIndicatorValues,
    const std::array<double, 4>& initialConserved,
    const std::array<double, 4>& finalConserved) {
  std::cout << std::setprecision(10)
            << "DGSEM 2D Euler weak blast wave with AMR\n"
            << "Root mesh          : " << config.rootElementsX << " x "
            << config.rootElementsY
            << (config.useTwistedMesh ? " (Trixi twist)\n"
                                      : " (Cartesian)\n")
            << "Polynomial degree  : " << config.degree << '\n'
            << "AMR levels         : " << config.baseLevel << " / "
            << config.mediumLevel << " / " << config.maximumLevel << '\n'
            << "Refine thresholds  : " << config.mediumThreshold << " / "
            << config.maximumThreshold << '\n'
            << "Coarsen thresholds : "
            << config.mediumCoarseningThreshold.value_or(
                   config.mediumThreshold)
            << " / "
            << config.maximumCoarseningThreshold.value_or(
                   config.maximumThreshold)
            << '\n'
            << "AMR indicators     : " << joinStrings(config.amrIndicators)
            << " (" << config.indicatorCombination << ")\n"
            << "Coarsening delay   : K=" << config.coarseningDelay << '\n'
            << "Restart input      : "
            << (config.restartFile.empty() ? "none"
                                           : config.restartFile.string())
            << '\n'
            << "Accepted RK steps  : " << solveStatistics.acceptedSteps
            << " this run (global "
            << solveStatistics.acceptedStepsAtStart << " -> "
            << solveStatistics.acceptedStepsAtEnd << ")\n"
            << "AMR evaluations    : "
            << solveStatistics.controllerEvaluations << " ("
            << solveStatistics.meshChangingAdaptationCycles
            << " mesh-changing)\n"
            << "AMR operations     : refine="
            << solveStatistics.totalRequestedRefinedParentOperations
            << "+" << solveStatistics.totalBalanceRefinedParentOperations
            << " balance, coarsen="
            << solveStatistics.totalCoarsenedParentOperations << '\n'
            << "Delayed requests   : "
            << solveStatistics.totalDelayedCoarsenedLeafOperations << " / "
            << solveStatistics.totalControllerRequestedCoarsenedLeafOperations
            << " leaf requests\n"
            << "Immediate churn    : re-refine="
            << solveStatistics.immediatelyRerefinedParentOperations
            << ", re-coarsen="
            << solveStatistics.immediatelyRecoarsenedParentOperations
            << '\n'
            << "Final mesh         : " << state.forest().numLeaves()
            << " leaves, " << state.connectivity().mortars.size()
            << " mortars, revision " << state.meshRevision() << '\n'
            << "Density range      : [" << solutionSummary.minimumDensity
            << ", " << solutionSummary.maximumDensity << "]\n"
            << "Pressure range     : [" << solutionSummary.minimumPressure
            << ", " << solutionSummary.maximumPressure << "]\n"
            << "Maximum Mach       : " << solutionSummary.maximumMach << '\n'
            << "AMR indicator range: [" << amrIndicatorValues.minCoeff()
            << ", " << amrIndicatorValues.maxCoeff() << "]\n"
            << "HG alpha range     : [" << hgStatistics.minAlpha << ", "
            << hgStatistics.maxAlpha << "]\n"
            << "Conservation error : mass="
            << relativeConservationError(finalConserved[0],
                                         initialConserved[0])
            << ", energy="
            << relativeConservationError(finalConserved[3],
                                         initialConserved[3])
            << '\n';

  const std::vector<std::size_t> levels = levelHistogram(state);
  std::cout << "Leaf histogram     :";
  for (std::size_t level = 0; level < levels.size(); ++level) {
    std::cout << " L" << level << '=' << levels[level];
  }
  std::cout << '\n';
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    const RunConfiguration config = parseArguments(argc, argv);
    const dgsem::OrthonormalLegendre2D reference(config.degree);
    const std::shared_ptr<dgsem::Mesh2D> rootMesh =
        makeRootMesh(config, reference);

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto boundary =
        std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    auto highOrderVolume =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    const dgsem::HennemannGassnerShockIndicator2D shockIndicator(
        0.5, 0.001, true,
        dgsem::HennemannGassnerVariable2D::kDensityPressure);
    auto volumeIntegral =
        std::make_shared<dgsem::VolumeIntegralShockCapturingHG2D>(
            shockIndicator, highOrderVolume, surfaceFlux);
    const dgsem::AdaptiveDGSpatialOperator2D spatial(
        reference, equation, surfaceFlux, boundary, volumeIntegral);

    dgsem::AMRConfig2D amrConfig;
    amrConfig.minLevel = config.baseLevel;
    amrConfig.maxLevel = config.maximumLevel;
    amrConfig.interval = config.amrInterval;
    amrConfig.coarseningDelay = config.coarseningDelay;
    amrConfig.adaptInitialCondition = true;
    amrConfig.adaptInitialConditionOnlyRefine = true;
    amrConfig.dynamicLoadBalancing = false;
    const dgsem::AMRTransaction2D amrTransaction(*rootMesh, reference,
                                                  amrConfig);

    const bool restarting = !config.restartFile.empty();
    double startTime = 0.0;
    double lastAcceptedStepSize = 0.0;
    std::size_t acceptedStepsAtStart = 0;
    dgsem::AdaptiveAMRState2D state = [&]() {
      if (restarting) {
        dgsem::LoadedAMRRestart2D loaded = dgsem::loadAMRRestart2D(
            config.restartFile, amrTransaction, equation->numVars());
        startTime = loaded.metadata.time;
        lastAcceptedStepSize = loaded.metadata.stepSize;
        acceptedStepsAtStart = loaded.metadata.acceptedSteps;
        return std::move(loaded.state);
      }

      dgsem::QuadForest2D forest(
          static_cast<std::size_t>(rootMesh->numElements()));
      if (config.baseLevel > 0) {
        forest.refineUniformly(config.baseLevel);
      }
      dgsem::AdaptiveField2D emptySolution(
          equation->numVars(), reference.numNodes(), forest);
      dgsem::AdaptiveAMRState2D initialState =
          amrTransaction.createInitialState(
              std::move(forest), std::move(emptySolution));
      initialState.solution() = spatial.sample(
          initialState, [&](double x, double y) {
            return weakBlastInitialState(*equation, x, y);
          });
      return initialState;
    }();
    if (startTime < 0.0 || startTime > config.endTime) {
      throw std::invalid_argument(
          "Restart time must lie in [0, t-end].");
    }
    if (lastAcceptedStepSize < 0.0) {
      throw std::invalid_argument(
          "Restart file contains a negative last step size.");
    }
    if (restarting && config.coarseningDelay > 1) {
      std::cerr
          << "Warning: restart restores mesh, solution, time, and accepted "
             "steps, but the pending K-step coarsening-delay history is "
             "reset.\n";
    }
    (void)summarizeSolution(state, *equation);
    const std::array<double, 4> initialConserved =
        conservedIntegrals(state, reference);

    dgsem::ThreeLevelAMRControllerConfig2D controllerConfig;
    controllerConfig.baseLevel = config.baseLevel;
    controllerConfig.mediumLevel = config.mediumLevel;
    controllerConfig.maximumLevel = config.maximumLevel;
    controllerConfig.mediumThreshold = config.mediumThreshold;
    controllerConfig.maximumThreshold = config.maximumThreshold;
    controllerConfig.mediumCoarseningThreshold =
        config.mediumCoarseningThreshold;
    controllerConfig.maximumCoarseningThreshold =
        config.maximumCoarseningThreshold;

    std::vector<dgsem::AdaptiveAMRIndicatorTerm2D> indicatorTerms;
    indicatorTerms.reserve(config.amrIndicators.size());
    for (std::size_t index = 0; index < config.amrIndicators.size(); ++index) {
      const std::string& name = config.amrIndicators[index];
      const double weight = config.indicatorWeights.empty()
                                ? 1.0
                                : config.indicatorWeights[index];
      if (name == "hg") {
        indicatorTerms.push_back(
            {name,
             dgsem::HennemannGassnerAMRIndicator2D(
                 reference, *equation, shockIndicator),
             weight});
      } else {
        indicatorTerms.push_back(
            {name,
             dgsem::LoehnerEulerAMRIndicator2D(
                 reference, *equation,
                 parseEulerAMRIndicatorVariable(name),
                 config.loehnerWaveFilter),
             weight});
      }
    }
    const dgsem::AdaptiveAMRIndicatorCombination2D combination =
        config.indicatorCombination == "maximum"
            ? dgsem::AdaptiveAMRIndicatorCombination2D::kMaximum
            : dgsem::AdaptiveAMRIndicatorCombination2D::kWeightedAverage;
    const dgsem::CompositeAMRIndicator2D compositeIndicator(
        std::move(indicatorTerms), combination);
    const dgsem::IndicatorAMRController2D amrController(
        compositeIndicator, controllerConfig);

    auto timeIntegrator = std::make_shared<
        dgsem::AdaptiveCarpenterKennedy2N54Integrator2D>();
    auto positivityHook =
        std::make_shared<dgsem::AdaptiveEulerPositivityPreservingHook2D>(
            config.densityFloor, config.pressureFloor);
    const dgsem::AdaptiveDGSolver2D solver(spatial, timeIntegrator,
                                            positivityHook);

    dgsem::AdaptiveHyperbolicSolveCallbacks2D solveCallbacks;
    std::ofstream analysisOutput;
    std::ofstream amrCycleOutput;
    std::filesystem::path analysisPath;
    std::filesystem::path amrCyclePath;
    std::vector<std::filesystem::path> snapshotPaths;
    std::vector<std::filesystem::path> restartPaths;
    std::size_t analysisRows = 0;
    std::size_t amrCycleRows = 0;
    if (config.writeOutput) {
      std::filesystem::create_directories(config.outputDirectory);
      analysisPath =
          config.outputDirectory / "weak_blast_wave_amr_analysis.csv";
      amrCyclePath =
          config.outputDirectory / "weak_blast_wave_amr_cycles.csv";
      analysisOutput.open(analysisPath);
      if (!analysisOutput) {
        throw std::runtime_error("Cannot open analysis CSV: " +
                                 analysisPath.string());
      }
      amrCycleOutput.open(amrCyclePath);
      if (!amrCycleOutput) {
        throw std::runtime_error("Cannot open AMR cycle CSV: " +
                                 amrCyclePath.string());
      }
      writeAnalysisHeader(analysisOutput, config.maximumLevel);
      writeAmrCycleHeader(amrCycleOutput);
      solveCallbacks.timeStops =
          makeInteriorTimeStops(startTime, config.endTime,
                                config.saveInterval);
      solveCallbacks.amrObserver =
          [&](const dgsem::AdaptiveAMRState2D& observedState,
              const dgsem::AdaptiveAMRCycleObservation2D& observation) {
            if (observedState.meshRevision() !=
                    observation.result.meshRevisionAfter ||
                observedState.forest().numLeaves() !=
                    observation.result.statistics.newLeafCount) {
              throw std::runtime_error(
                  "AMR cycle observer received an unpublished mesh state.");
            }
            writeAmrCycleRow(amrCycleOutput, observation);
            ++amrCycleRows;
          };
      solveCallbacks.observer =
          [&](const dgsem::AdaptiveAMRState2D& observedState,
              const dgsem::AdaptiveHyperbolicSolveObservation2D&
                  observation) {
            if (observation.stepSize > 0.0) {
              lastAcceptedStepSize = observation.stepSize;
            }
            const bool saveRestart =
                config.restartInterval > 0 &&
                (observation.finalState ||
                 (!observation.initialState &&
                  observation.acceptedSteps > acceptedStepsAtStart &&
                  observation.acceptedSteps %
                          static_cast<std::size_t>(
                              config.restartInterval) ==
                      0));
            if (saveRestart) {
              const std::filesystem::path path = restartPath(
                  config.outputDirectory, observation.acceptedSteps);
              dgsem::writeAMRRestart2D(
                  path, observedState,
                  dgsem::AMRRestartMetadata2D{
                      observation.time, lastAcceptedStepSize,
                      observation.acceptedSteps});
              restartPaths.push_back(path);
            }

            const bool saveSnapshot =
                observation.initialState || observation.finalState ||
                observation.scheduledTimeStop;
            const bool analyzeState =
                saveSnapshot || observation.meshChanged ||
                (observation.acceptedSteps > 0 &&
                 observation.acceptedSteps %
                         static_cast<std::size_t>(config.analysisInterval) ==
                     0);
            if (!saveSnapshot && !analyzeState) {
              return;
            }

            const SolutionSummary observedSummary =
                summarizeSolution(observedState, *equation);
            const Eigen::VectorXd observedAMRIndicator =
                amrController.indicatorValues(
                    observedState, observation.time,
                    observation.acceptedSteps);
            const Eigen::VectorXd observedHgAlpha =
                shockIndicator.computeAlphaAdaptive(
                    reference, observedState.solution().layout(),
                    observedState.connectivity(), *equation,
                    observedState.solution().values());
            const dgsem::HennemannGassnerIndicatorStats2D observedHgStats =
                shockIndicator.summarize(observedHgAlpha);
            const std::array<double, 4> observedConserved =
                conservedIntegrals(observedState, reference);

            if (saveSnapshot) {
              const std::filesystem::path path = snapshotPath(
                  config.outputDirectory, snapshotPaths.size(),
                  observation.time);
              writeSolutionCsv(path, observedState, *equation,
                               observedAMRIndicator, observedHgAlpha,
                               observation.time);
              snapshotPaths.push_back(path);
            }
            if (analyzeState) {
              writeAnalysisRow(
                  analysisOutput, observation, observedState,
                  observedSummary, observedAMRIndicator, observedHgStats,
                  initialConserved, observedConserved, config.maximumLevel);
              ++analysisRows;
            }
          };
    }

    const dgsem::AdaptiveHyperbolicSolveStart2D solveStart{
        acceptedStepsAtStart, !restarting};
    const dgsem::AdaptiveHyperbolicSolveStatistics2D solveStatistics =
        solver.solveHyperbolicWithCfl(
            state, startTime, config.endTime, config.cfl, &amrTransaction,
            amrController, solveCallbacks, solveStart);

    if (!solveStatistics.initialAdaptationConverged) {
      throw std::runtime_error(
          "Initial-condition AMR did not converge to a stable mesh.");
    }
    if (config.requireAmr &&
        solveStatistics.meshChangingAdaptationCycles == 0) {
      throw std::runtime_error(
          "No mesh-changing AMR cycle occurred although --require-amr was "
          "requested.");
    }
    if (config.requireNonconforming &&
        state.connectivity().mortars.empty()) {
      throw std::runtime_error(
          "The final mesh has no nonconforming mortar although "
          "--require-nonconforming was requested.");
    }

    const SolutionSummary solutionSummary = summarizeSolution(state, *equation);
    const std::array<double, 4> finalConserved =
        conservedIntegrals(state, reference);
    const Eigen::VectorXd amrIndicatorValues =
        amrController.indicatorValues(
            state, solveStatistics.finalTime,
            solveStatistics.acceptedStepsAtEnd);
    const Eigen::VectorXd shockCapturingAlpha =
        shockIndicator.computeAlphaAdaptive(
            reference, state.solution().layout(), state.connectivity(),
            *equation, state.solution().values());
    const dgsem::HennemannGassnerIndicatorStats2D hgStatistics =
        shockIndicator.summarize(shockCapturingAlpha);

    printSummary(config, state, solveStatistics, solutionSummary,
                 hgStatistics, amrIndicatorValues, initialConserved,
                 finalConserved);

    if (config.writeOutput) {
      const std::filesystem::path solutionPath =
          config.outputDirectory / "weak_blast_wave_amr_solution.csv";
      const std::filesystem::path metadataPath =
          config.outputDirectory / "weak_blast_wave_amr_metadata.csv";
      writeSolutionCsv(solutionPath, state, *equation, amrIndicatorValues,
                       shockCapturingAlpha, solveStatistics.finalTime);
      writeMetadataCsv(metadataPath, config, state, solveStatistics,
                       solutionSummary, hgStatistics, amrIndicatorValues,
                       initialConserved, finalConserved, startTime);
      std::cout << "Solution CSV       : " << solutionPath << '\n'
                << "Metadata CSV       : " << metadataPath << '\n'
                << "Analysis CSV       : " << analysisPath << " ("
                << analysisRows << " rows)\n"
                << "AMR cycle CSV      : " << amrCyclePath << " ("
                << amrCycleRows << " rows)\n"
                << "Time snapshots     : " << snapshotPaths.size() << '\n'
                << "Restart files      : " << restartPaths.size() << '\n';
      if (!restartPaths.empty()) {
        std::cout << "Latest restart     : " << restartPaths.back() << '\n';
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Euler weak blast wave AMR example failed: " << error.what()
              << '\n';
    return 1;
  }
}
