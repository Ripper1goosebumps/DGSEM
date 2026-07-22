#include "dgsem2d.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kInnerRadius = 1.0;
constexpr double kOuterRadius = 1.384;
constexpr double kInnerDensity = 1.0;
constexpr double kInnerMach = 2.25;
constexpr double kInnerPressure = 1.0 / kGamma;
constexpr double kInnerSoundSpeed = 1.0;

constexpr std::array<int, 4> kPaperRadialElements = {6, 12, 24, 48};
constexpr std::array<int, 4> kPaperAngularElements = {24, 48, 96, 192};

constexpr const char* kOutputBaseName =
    "dgsem2d_euler_supersonic_vortex_annulus_mpi";

struct RunOptions {
  int degree = 3;
  int gridLevel = 0;
  int radialElements = kPaperRadialElements[0];
  int angularElements = kPaperAngularElements[0];
  double cfl = 0.2;
  double finalTime = 1000.0;
  double residualDropTolerance = 1.0e-10;
  double absoluteResidualTolerance = 1.0e-12;
  int residualCheckInterval = 500;
  int residualStagnationChecks = 8;
  double residualStagnationMinimumImprovement = 0.01;
  int maximumSteps = 5000000;
  int progressInterval = 500;
  std::string initialCondition = "paper";
  std::string volumeForm = "standard";
  std::string solverMode = "explicit";
  std::string timeIntegrator = "ck2n54";
  double lusgsInitialCfl = 1.0;
  double lusgsMaximumCfl = 2.0;
  int lusgsRampSteps = 200;
  double lusgsRelaxation = 1.0;
  bool skipSolutionOutput = false;
  std::filesystem::path outputDir;
};

struct AnalyticMappingPoint {
  double x = 0.0;
  double y = 0.0;
  double xXi = 0.0;
  double xEta = 0.0;
  double yXi = 0.0;
  double yEta = 0.0;
  double jacobian = 0.0;
};

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct DensityErrors {
  int analysisDegree = 0;
  double meanL1 = 0.0;
  double rmsL2 = 0.0;
  double linf = 0.0;
};

struct Diagnostics {
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct ResidualHistoryRow {
  int step = 0;
  double time = 0.0;
  double densityResidualL2 = 0.0;
  double densityResidualRatio = 0.0;
};

struct RunSummary {
  int steps = 0;
  double time = 0.0;
  double minDt = 0.0;
  double maxDt = 0.0;
  double elapsedSeconds = 0.0;
  double initialResidual = 0.0;
  double finalResidual = 0.0;
  double residualRatio = 1.0;
  bool reachedTolerance = false;
  bool residualStagnated = false;
  double stagnationRelativeImprovement = 0.0;
  std::string stopReason;
};

class ResidualStagnationMonitor {
 public:
  ResidualStagnationMonitor(int intervals, double minimumImprovement)
      : intervals_(intervals), minimumImprovement_(minimumImprovement) {
    if (intervals_ < 0) {
      throw std::invalid_argument(
          "Residual stagnation intervals must be non-negative.");
    }
    if (!(minimumImprovement_ > 0.0) ||
        !(minimumImprovement_ < 1.0) ||
        !std::isfinite(minimumImprovement_)) {
      throw std::invalid_argument(
          "Residual stagnation improvement must lie in (0, 1).");
    }
  }

  bool observe(double residual) {
    if (!(residual >= 0.0) || !std::isfinite(residual)) {
      throw std::invalid_argument(
          "Residual stagnation monitor requires a finite non-negative residual.");
    }
    if (intervals_ == 0) {
      return false;
    }

    samples_.push_back(residual);
    const std::size_t maximumSamples =
        static_cast<std::size_t>(intervals_ + 1);
    if (samples_.size() > maximumSamples) {
      samples_.erase(samples_.begin());
    }
    if (samples_.size() < maximumSamples) {
      return false;
    }

    const double reference = samples_.front();
    if (!(reference > 0.0)) {
      lastRelativeImprovement_ = 0.0;
      return true;
    }
    const double bestLater = *std::min_element(
        samples_.begin() + 1, samples_.end());
    lastRelativeImprovement_ =
        (reference - bestLater) / reference;
    return lastRelativeImprovement_ < minimumImprovement_;
  }

  double lastRelativeImprovement() const noexcept {
    return lastRelativeImprovement_;
  }

 private:
  int intervals_ = 0;
  double minimumImprovement_ = 0.0;
  double lastRelativeImprovement_ = 0.0;
  std::vector<double> samples_;
};

int pointIndex(int radialIndex, int angularIndex, int angularElements) {
  return radialIndex * (angularElements + 1) + angularIndex;
}

dgsem::MeshPoint2D polarPoint(double radius, double theta) {
  return {radius * std::cos(theta), radius * std::sin(theta)};
}

AnalyticMappingPoint analyticMapping(int globalElement, double xi, double eta,
                                     int radialElements,
                                     int angularElements) {
  if (globalElement < 0 ||
      globalElement >= radialElements * angularElements) {
    throw std::out_of_range("Supersonic vortex element id is out of range.");
  }

  const int radial = globalElement / angularElements;
  const int angular = globalElement % angularElements;
  const double radialStep =
      (kOuterRadius - kInnerRadius) / static_cast<double>(radialElements);
  const double angularStep =
      0.5 * kPi / static_cast<double>(angularElements);
  const double radius =
      kInnerRadius +
      (static_cast<double>(radial) + 0.5 * (xi + 1.0)) * radialStep;
  const double theta =
      (static_cast<double>(angular) + 0.5 * (eta + 1.0)) * angularStep;
  const double radiusXi = 0.5 * radialStep;
  const double thetaEta = 0.5 * angularStep;
  const double cosTheta = std::cos(theta);
  const double sinTheta = std::sin(theta);

  AnalyticMappingPoint point;
  point.x = radius * cosTheta;
  point.y = radius * sinTheta;
  point.xXi = radiusXi * cosTheta;
  point.yXi = radiusXi * sinTheta;
  point.xEta = -radius * sinTheta * thetaEta;
  point.yEta = radius * cosTheta * thetaEta;
  point.jacobian =
      point.xXi * point.yEta - point.xEta * point.yXi;
  if (!(point.jacobian > 0.0) || !std::isfinite(point.jacobian)) {
    throw std::runtime_error(
        "Supersonic vortex analytic mapping has an invalid Jacobian.");
  }
  return point;
}

dgsem::CurvilinearQuadMeshData2D makeQuarterAnnulusMeshData(
    int radialElements, int angularElements) {
  if (radialElements < 1 || angularElements < 1) {
    throw std::invalid_argument(
        "Quarter-annulus mesh requires positive element counts.");
  }

  dgsem::CurvilinearQuadMeshData2D data;
  // Geometry is supplied analytically by AnalyticQuarterAnnulusMesh2D.
  data.geometryDegree = 0;
  data.cornerPoints.reserve((radialElements + 1) * (angularElements + 1));
  data.elements.reserve(radialElements * angularElements);

  for (int radial = 0; radial <= radialElements; ++radial) {
    const double radius =
        kInnerRadius +
        (kOuterRadius - kInnerRadius) * static_cast<double>(radial) /
            static_cast<double>(radialElements);
    for (int angular = 0; angular <= angularElements; ++angular) {
      const double theta =
          0.5 * kPi * static_cast<double>(angular) /
          static_cast<double>(angularElements);
      data.cornerPoints.push_back(polarPoint(radius, theta));
    }
  }

  for (int radial = 0; radial < radialElements; ++radial) {
    for (int angular = 0; angular < angularElements; ++angular) {
      dgsem::QuadElementNodes2D element{
          pointIndex(radial, angular, angularElements),
          pointIndex(radial + 1, angular, angularElements),
          pointIndex(radial + 1, angular + 1, angularElements),
          pointIndex(radial, angular + 1, angularElements)};
      data.elements.push_back(element);

      if (radial == 0) {
        data.boundaryEdges.push_back(
            {element[0], element[3], "inner_wall"});
      }
      if (radial == radialElements - 1) {
        data.boundaryEdges.push_back(
            {element[1], element[2], "outer_exact"});
      }
      if (angular == 0) {
        data.boundaryEdges.push_back(
            {element[0], element[1], "inflow_exact"});
      }
      if (angular == angularElements - 1) {
        data.boundaryEdges.push_back(
            {element[3], element[2], "outflow"});
      }
    }
  }
  return data;
}

std::vector<int> sequentialElementIds(int numElements) {
  std::vector<int> ids(numElements);
  std::iota(ids.begin(), ids.end(), 0);
  return ids;
}

void assignFaceNormal(int localFace, double tangentX, double tangentY,
                      double& normalX, double& normalY,
                      double& surfaceJacobian) {
  surfaceJacobian = std::hypot(tangentX, tangentY);
  if (!(surfaceJacobian > 0.0) || !std::isfinite(surfaceJacobian)) {
    throw std::runtime_error(
        "Supersonic vortex analytic mesh has a degenerate face.");
  }

  switch (localFace) {
    case dgsem::OrthonormalLegendre2D::kLeftFace:
      normalX = -tangentY / surfaceJacobian;
      normalY = tangentX / surfaceJacobian;
      return;
    case dgsem::OrthonormalLegendre2D::kRightFace:
      normalX = tangentY / surfaceJacobian;
      normalY = -tangentX / surfaceJacobian;
      return;
    case dgsem::OrthonormalLegendre2D::kBottomFace:
      normalX = tangentY / surfaceJacobian;
      normalY = -tangentX / surfaceJacobian;
      return;
    case dgsem::OrthonormalLegendre2D::kTopFace:
      normalX = -tangentY / surfaceJacobian;
      normalY = tangentX / surfaceJacobian;
      return;
    default:
      throw std::out_of_range("Unknown quadrilateral local face.");
  }
}

class AnalyticQuarterAnnulusMesh2D final : public dgsem::Mesh2D {
 public:
  AnalyticQuarterAnnulusMesh2D(
      dgsem::MeshTopology2D topology,
      const dgsem::OrthonormalLegendre2D& reference,
      std::vector<int> elementGlobalIds, int radialElements,
      int angularElements)
      : numNodesPerElement_(reference.numNodes()),
        numFaceNodes_(reference.numFaceNodes()),
        topology_(std::move(topology)),
        elementGlobalIds_(std::move(elementGlobalIds)),
        radialElements_(radialElements),
        angularElements_(angularElements) {
    validate();
    buildGeometry(reference);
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
  const Eigen::MatrixXd& xr() const noexcept override { return geometry_.xr; }
  const Eigen::MatrixXd& xs() const noexcept override { return geometry_.xs; }
  const Eigen::MatrixXd& yr() const noexcept override { return geometry_.yr; }
  const Eigen::MatrixXd& ys() const noexcept override { return geometry_.ys; }
  const Eigen::MatrixXd& jacobians() const noexcept override {
    return geometry_.jacobian;
  }
  const Eigen::MatrixXd& rx() const noexcept override { return geometry_.rx; }
  const Eigen::MatrixXd& sx() const noexcept override { return geometry_.sx; }
  const Eigen::MatrixXd& ry() const noexcept override { return geometry_.ry; }
  const Eigen::MatrixXd& sy() const noexcept override { return geometry_.sy; }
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
    if (element < 0 || element >= numElements() || localFace < 0 ||
        localFace >= dgsem::OrthonormalLegendre2D::kNumFaces) {
      throw std::out_of_range(
          "Supersonic vortex face geometry index is out of range.");
    }
    dgsem::FaceGeometry2D face;
    face.x.resize(numFaceNodes_);
    face.y.resize(numFaceNodes_);
    face.nx.resize(numFaceNodes_);
    face.ny.resize(numFaceNodes_);
    face.sJ.resize(numFaceNodes_);
    for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
      const int row = localFace * numFaceNodes_ + localNode;
      face.x(localNode) = geometry_.faceNodeX(row, element);
      face.y(localNode) = geometry_.faceNodeY(row, element);
      face.nx(localNode) = geometry_.faceNormalsX(row, element);
      face.ny(localNode) = geometry_.faceNormalsY(row, element);
      face.sJ(localNode) = geometry_.faceJacobians(row, element);
    }
    return face;
  }

 private:
  void validate() const {
    if (topology_.numElements < 1 ||
        topology_.numFacesPerElement !=
            dgsem::OrthonormalLegendre2D::kNumFaces ||
        topology_.numFaceNodes != numFaceNodes_) {
      throw std::invalid_argument(
          "AnalyticQuarterAnnulusMesh2D received an incompatible topology.");
    }
    if (static_cast<int>(elementGlobalIds_.size()) !=
        topology_.numElements) {
      throw std::invalid_argument(
          "AnalyticQuarterAnnulusMesh2D element id count mismatch.");
    }
  }

  void buildGeometry(const dgsem::OrthonormalLegendre2D& reference) {
    const int numFaceRows =
        dgsem::OrthonormalLegendre2D::kNumFaces * numFaceNodes_;
    geometry_.x.setZero(numNodesPerElement_, numElements());
    geometry_.y.setZero(numNodesPerElement_, numElements());
    geometry_.xr.setZero(numNodesPerElement_, numElements());
    geometry_.xs.setZero(numNodesPerElement_, numElements());
    geometry_.yr.setZero(numNodesPerElement_, numElements());
    geometry_.ys.setZero(numNodesPerElement_, numElements());
    geometry_.jacobian.setZero(numNodesPerElement_, numElements());
    geometry_.rx.setZero(numNodesPerElement_, numElements());
    geometry_.sx.setZero(numNodesPerElement_, numElements());
    geometry_.ry.setZero(numNodesPerElement_, numElements());
    geometry_.sy.setZero(numNodesPerElement_, numElements());
    geometry_.faceNodeX.setZero(numFaceRows, numElements());
    geometry_.faceNodeY.setZero(numFaceRows, numElements());
    geometry_.faceNormalsX.setZero(numFaceRows, numElements());
    geometry_.faceNormalsY.setZero(numFaceRows, numElements());
    geometry_.faceJacobians.setZero(numFaceRows, numElements());

    for (int element = 0; element < numElements(); ++element) {
      const int globalElement = elementGlobalIds_.at(element);
      for (int node = 0; node < numNodesPerElement_; ++node) {
        const AnalyticMappingPoint mapped = analyticMapping(
            globalElement, reference.rNodes()(node), reference.sNodes()(node),
            radialElements_, angularElements_);
        geometry_.x(node, element) = mapped.x;
        geometry_.y(node, element) = mapped.y;
        geometry_.xr(node, element) = mapped.xXi;
        geometry_.xs(node, element) = mapped.xEta;
        geometry_.yr(node, element) = mapped.yXi;
        geometry_.ys(node, element) = mapped.yEta;
        geometry_.jacobian(node, element) = mapped.jacobian;
        geometry_.rx(node, element) = mapped.yEta / mapped.jacobian;
        geometry_.sx(node, element) = -mapped.yXi / mapped.jacobian;
        geometry_.ry(node, element) = -mapped.xEta / mapped.jacobian;
        geometry_.sy(node, element) = mapped.xXi / mapped.jacobian;
      }

      for (int localNode = 0; localNode < numFaceNodes_; ++localNode) {
        for (int localFace = 0;
             localFace < dgsem::OrthonormalLegendre2D::kNumFaces;
             ++localFace) {
          const int faceRow = localFace * numFaceNodes_ + localNode;
          const int volumeNode =
              reference.faceNodeIndices()(localFace, localNode);
          geometry_.faceNodeX(faceRow, element) =
              geometry_.x(volumeNode, element);
          geometry_.faceNodeY(faceRow, element) =
              geometry_.y(volumeNode, element);
          const bool radialFace =
              localFace == dgsem::OrthonormalLegendre2D::kLeftFace ||
              localFace == dgsem::OrthonormalLegendre2D::kRightFace;
          const double tangentX =
              radialFace ? geometry_.xs(volumeNode, element)
                         : geometry_.xr(volumeNode, element);
          const double tangentY =
              radialFace ? geometry_.ys(volumeNode, element)
                         : geometry_.yr(volumeNode, element);
          assignFaceNormal(
              localFace, tangentX, tangentY,
              geometry_.faceNormalsX(faceRow, element),
              geometry_.faceNormalsY(faceRow, element),
              geometry_.faceJacobians(faceRow, element));
        }
      }
    }
  }

  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  dgsem::MeshTopology2D topology_;
  std::vector<int> elementGlobalIds_;
  int radialElements_ = 0;
  int angularElements_ = 0;
  dgsem::ElementGeometryCache2D geometry_;
};

dgsem::StaticLocalMesh2D buildStaticLocalAnalyticQuarterAnnulusMesh(
    const dgsem::Mesh2D& globalMesh,
    const dgsem::StaticElementPartition2D& partition,
    const dgsem::OrthonormalLegendre2D& reference, int radialElements,
    int angularElements) {
  const dgsem::StaticLocalMesh2D topologyLocalMesh =
      dgsem::buildStaticLocalMesh2D(globalMesh, partition, reference);
  if (!topologyLocalMesh.hasMesh()) {
    return topologyLocalMesh;
  }
  auto localMesh = std::make_shared<AnalyticQuarterAnnulusMesh2D>(
      topologyLocalMesh.mesh().topology(), reference,
      topologyLocalMesh.localToGlobalElement(), radialElements,
      angularElements);
  return dgsem::StaticLocalMesh2D(
      partition, std::move(localMesh),
      topologyLocalMesh.localToGlobalElement(),
      topologyLocalMesh.localToGlobalNode(),
      topologyLocalMesh.localToGlobalFace(),
      topologyLocalMesh.mpiInterfaceFaces());
}

PrimitiveState exactPrimitiveState(double x, double y) {
  const double radius = std::hypot(x, y);
  if (!(radius >= kInnerRadius * (1.0 - 1.0e-12)) ||
      radius > kOuterRadius * (1.0 + 1.0e-12)) {
    throw std::out_of_range(
        "Supersonic vortex exact state lies outside the annulus.");
  }
  const double bracket =
      1.0 + 0.5 * (kGamma - 1.0) * kInnerMach * kInnerMach *
                (1.0 - (kInnerRadius * kInnerRadius) /
                           (radius * radius));
  if (!(bracket > 0.0)) {
    throw std::runtime_error(
        "Supersonic vortex exact density bracket is non-positive.");
  }
  PrimitiveState primitive;
  primitive.density =
      kInnerDensity * std::pow(bracket, 1.0 / (kGamma - 1.0));
  primitive.pressure =
      kInnerPressure *
      std::pow(primitive.density / kInnerDensity, kGamma);
  const double tangentialVelocity =
      kInnerSoundSpeed * kInnerMach * kInnerRadius / radius;
  primitive.velocityX = -tangentialVelocity * y / radius;
  primitive.velocityY = tangentialVelocity * x / radius;
  return primitive;
}

Eigen::Vector4d conservativeState(const dgsem::EulerEquation2D& equation,
                                  const PrimitiveState& primitive) {
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

Eigen::Vector4d exactConservativeState(
    const dgsem::EulerEquation2D& equation, double x, double y) {
  return conservativeState(equation, exactPrimitiveState(x, y));
}

Eigen::Vector4d paperInitialState(const dgsem::EulerEquation2D& equation,
                                  double x, double y) {
  PrimitiveState primitive = exactPrimitiveState(x, y);
  primitive.density = kInnerDensity;
  primitive.pressure = kInnerPressure;
  return conservativeState(equation, primitive);
}

class ExactSupersonicVortexBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  std::string name() const override {
    return "ExactSupersonicVortexBoundary2D";
  }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "ExactSupersonicVortexBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)interiorState;
    (void)time;
    const auto* euler = dynamic_cast<const dgsem::EulerEquation2D*>(&equation);
    if (euler == nullptr) {
      throw std::invalid_argument(
          "ExactSupersonicVortexBoundary2D requires EulerEquation2D.");
    }
    return exactConservativeState(
        *euler, faceGeometry.coordinate(0), faceGeometry.coordinate(1));
  }
};

bool hasFlag(int argc, char** argv, const std::string& flag) {
  for (int argument = 1; argument < argc; ++argument) {
    if (argv[argument] == flag) {
      return true;
    }
  }
  return false;
}

bool hasOption(int argc, char** argv, const std::string& option) {
  for (int argument = 1; argument + 1 < argc; ++argument) {
    if (argv[argument] == option) {
      return true;
    }
  }
  return false;
}

std::string optionString(int argc, char** argv, const std::string& option,
                         const std::string& defaultValue) {
  for (int argument = 1; argument + 1 < argc; ++argument) {
    if (argv[argument] == option) {
      return argv[argument + 1];
    }
  }
  return defaultValue;
}

int optionPositiveInt(int argc, char** argv, const std::string& option,
                      int defaultValue) {
  const int parsed =
      std::stoi(optionString(argc, argv, option, std::to_string(defaultValue)));
  if (parsed <= 0) {
    throw std::invalid_argument(option + " requires a positive integer.");
  }
  return parsed;
}

int optionNonnegativeInt(int argc, char** argv, const std::string& option,
                         int defaultValue) {
  const int parsed =
      std::stoi(optionString(argc, argv, option, std::to_string(defaultValue)));
  if (parsed < 0) {
    throw std::invalid_argument(option + " requires a non-negative integer.");
  }
  return parsed;
}

double optionPositiveDouble(int argc, char** argv, const std::string& option,
                            double defaultValue) {
  std::ostringstream defaultText;
  defaultText << std::setprecision(17) << defaultValue;
  const double parsed =
      std::stod(optionString(argc, argv, option, defaultText.str()));
  if (!(parsed > 0.0) || !std::isfinite(parsed)) {
    throw std::invalid_argument(option + " requires a positive finite value.");
  }
  return parsed;
}

RunOptions parseOptions(int argc, char** argv) {
  if (hasFlag(argc, argv, "--help")) {
    std::cout
        << "Usage: dgsem2d_euler_supersonic_vortex_annulus_mpi_example "
           "[options]\n"
        << "  --grid-level L     mentor mesh level 0..3 (default 0)\n"
        << "                     points: 25x7, 49x13, 97x25, 193x49\n"
        << "  --nr N --ntheta N  override radial/angular element counts\n"
        << "  --degree P         DG polynomial degree (default 3)\n"
        << "  --cfl C            global explicit CFL (default 0.2)\n"
        << "  --final-time T     maximum pseudo-time (default 1000)\n"
        << "  --residual-drop R  target density residual ratio (default 1e-10)\n"
        << "  --residual-absolute R  target absolute density residual (default 1e-12)\n"
        << "  --residual-check-interval N (default 500)\n"
        << "  --stagnation-checks N  intervals in stagnation window; zero disables (default 8)\n"
        << "  --stagnation-improvement R  minimum window improvement (default 0.01)\n"
        << "  --max-steps N      maximum iterations (default 5000000)\n"
        << "  --progress-interval N, zero disables progress (default 500)\n"
        << "  --initial MODEL    paper or exact (default paper)\n"
        << "  --volume-form FORM standard or split (default standard)\n"
        << "  --solver MODE       lusgs or explicit (default explicit)\n"
        << "  --integrator NAME  ck2n54, ssprk54, or rk4 (default ck2n54)\n"
        << "  --lusgs-initial-cfl C  initial LU-SGS CFL (default 1)\n"
        << "  --lusgs-max-cfl C      maximum LU-SGS CFL (default 2)\n"
        << "  --lusgs-ramp-steps N   logarithmic CFL ramp length (default 200)\n"
        << "  --lusgs-relaxation W   update relaxation in (0,1] (default 1)\n"
        << "  --output-dir PATH  output directory\n"
        << "  --skip-solution    do not write per-rank solution CSV files\n";
  }

  RunOptions options;
  options.gridLevel =
      optionNonnegativeInt(argc, argv, "--grid-level", options.gridLevel);
  if (options.gridLevel >= static_cast<int>(kPaperRadialElements.size())) {
    throw std::invalid_argument("--grid-level must lie in [0, 3].");
  }
  options.radialElements = kPaperRadialElements[options.gridLevel];
  options.angularElements = kPaperAngularElements[options.gridLevel];
  const bool overridesNr = hasOption(argc, argv, "--nr");
  const bool overridesNtheta = hasOption(argc, argv, "--ntheta");
  if (overridesNr != overridesNtheta) {
    throw std::invalid_argument(
        "Custom mesh dimensions require both --nr and --ntheta.");
  }
  if (overridesNr) {
    options.radialElements =
        optionPositiveInt(argc, argv, "--nr", options.radialElements);
    options.angularElements =
        optionPositiveInt(argc, argv, "--ntheta", options.angularElements);
  }
  options.degree =
      optionPositiveInt(argc, argv, "--degree", options.degree);
  options.cfl = optionPositiveDouble(argc, argv, "--cfl", options.cfl);
  options.finalTime = optionPositiveDouble(
      argc, argv, "--final-time", options.finalTime);
  options.residualDropTolerance = optionPositiveDouble(
      argc, argv, "--residual-drop", options.residualDropTolerance);
  options.absoluteResidualTolerance = optionPositiveDouble(
      argc, argv, "--residual-absolute",
      options.absoluteResidualTolerance);
  options.residualCheckInterval = optionPositiveInt(
      argc, argv, "--residual-check-interval",
      options.residualCheckInterval);
  options.residualStagnationChecks = optionNonnegativeInt(
      argc, argv, "--stagnation-checks",
      options.residualStagnationChecks);
  options.residualStagnationMinimumImprovement = optionPositiveDouble(
      argc, argv, "--stagnation-improvement",
      options.residualStagnationMinimumImprovement);
  if (!(options.residualStagnationMinimumImprovement < 1.0)) {
    throw std::invalid_argument(
        "--stagnation-improvement must lie in (0, 1).");
  }
  options.maximumSteps = optionPositiveInt(
      argc, argv, "--max-steps", options.maximumSteps);
  options.progressInterval = optionNonnegativeInt(
      argc, argv, "--progress-interval", options.progressInterval);
  options.initialCondition = optionString(
      argc, argv, "--initial", options.initialCondition);
  if (options.initialCondition != "paper" &&
      options.initialCondition != "exact") {
    throw std::invalid_argument("--initial must be paper or exact.");
  }
  options.volumeForm =
      optionString(argc, argv, "--volume-form", options.volumeForm);
  if (options.volumeForm != "standard" && options.volumeForm != "split") {
    throw std::invalid_argument(
        "--volume-form must be standard or split.");
  }
  options.solverMode = optionString(
      argc, argv, "--solver", options.solverMode);
  if (options.solverMode != "lusgs" && options.solverMode != "explicit") {
    throw std::invalid_argument("--solver must be lusgs or explicit.");
  }
  options.timeIntegrator = optionString(
      argc, argv, "--integrator", options.timeIntegrator);
  if (options.timeIntegrator != "ck2n54" &&
      options.timeIntegrator != "ssprk54" &&
      options.timeIntegrator != "rk4") {
    throw std::invalid_argument(
        "--integrator must be ck2n54, ssprk54, or rk4.");
  }
  options.lusgsInitialCfl = optionPositiveDouble(
      argc, argv, "--lusgs-initial-cfl", options.lusgsInitialCfl);
  options.lusgsMaximumCfl = optionPositiveDouble(
      argc, argv, "--lusgs-max-cfl", options.lusgsMaximumCfl);
  if (options.lusgsMaximumCfl < options.lusgsInitialCfl) {
    throw std::invalid_argument(
        "--lusgs-max-cfl must be at least --lusgs-initial-cfl.");
  }
  options.lusgsRampSteps = optionPositiveInt(
      argc, argv, "--lusgs-ramp-steps", options.lusgsRampSteps);
  options.lusgsRelaxation = optionPositiveDouble(
      argc, argv, "--lusgs-relaxation", options.lusgsRelaxation);
  if (options.lusgsRelaxation > 1.0) {
    throw std::invalid_argument(
        "--lusgs-relaxation must lie in (0, 1].");
  }
  options.skipSolutionOutput = hasFlag(argc, argv, "--skip-solution");

  const std::string defaultOutput =
      "docs/results/2d/euler/supersonic_vortex_annulus_mpi/level" +
      std::to_string(options.gridLevel) + "_p" +
      std::to_string(options.degree);
  options.outputDir = optionString(
      argc, argv, "--output-dir", defaultOutput);
  return options;
}

std::shared_ptr<dgsem::VolumeIntegral2D> makeVolumeIntegral(
    const std::string& volumeForm) {
  if (volumeForm == "standard") {
    return std::make_shared<dgsem::StandardVolumeIntegral2D>();
  }
  return std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
      std::make_shared<dgsem::EulerRanochaFlux2D>());
}

std::shared_ptr<dgsem::HyperbolicTimeIntegrator2D> makeTimeIntegrator(
    const std::string& name) {
  if (name == "ck2n54") {
    return std::make_shared<dgsem::CarpenterKennedy2N54Integrator2D>();
  }
  if (name == "ssprk54") {
    return std::make_shared<dgsem::SSPRK54Integrator2D>();
  }
  return std::make_shared<dgsem::RK4Integrator2D>();
}

Eigen::MatrixXd interpolationMatrix(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::OrthonormalLegendre2D& analysisReference) {
  const Eigen::MatrixXd nodalToModal =
      solutionReference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(solutionReference.numNodes(),
                                    solutionReference.numNodes()));
  Eigen::MatrixXd interpolation(analysisReference.numNodes(),
                                solutionReference.numNodes());
  for (int node = 0; node < analysisReference.numNodes(); ++node) {
    interpolation.row(node) =
        solutionReference
            .evalBasis(analysisReference.rNodes()(node),
                       analysisReference.sNodes()(node))
            .transpose() *
        nodalToModal;
  }
  return interpolation;
}

DensityErrors computeDensityErrors(
    const dgsem::OrthonormalLegendre2D& solutionReference,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& numerical, int radialElements,
    int angularElements, MPI_Comm communicator) {
  DensityErrors errors;
  errors.analysisDegree = 2 * solutionReference.degree() + 3;
  const dgsem::OrthonormalLegendre2D analysisReference(
      errors.analysisDegree);
  const Eigen::MatrixXd interpolation =
      interpolationMatrix(solutionReference, analysisReference);
  const double domainArea =
      0.25 * kPi *
      (kOuterRadius * kOuterRadius - kInnerRadius * kInnerRadius);

  double localL1 = 0.0;
  double localL2Squared = 0.0;
  double localLinf = 0.0;
  for (int localElement = 0;
       localElement < localMesh.numLocalElements(); ++localElement) {
    const int globalElement = localMesh.globalElement(localElement);
    const Eigen::VectorXd analysisDensity =
        interpolation *
        numerical.var(dgsem::EulerEquation2D::kDensityIndex)
            .col(localElement);
    for (int node = 0; node < analysisReference.numNodes(); ++node) {
      const AnalyticMappingPoint mapped = analyticMapping(
          globalElement, analysisReference.rNodes()(node),
          analysisReference.sNodes()(node), radialElements,
          angularElements);
      const double exactDensity =
          exactPrimitiveState(mapped.x, mapped.y).density;
      const double error = analysisDensity(node) - exactDensity;
      const double weight =
          analysisReference.weights()(node) * mapped.jacobian;
      localL1 += weight * std::abs(error);
      localL2Squared += weight * error * error;
      localLinf = std::max(localLinf, std::abs(error));
    }
  }

  errors.meanL1 =
      dgsem::mpiAllReduceSum(localL1, communicator) / domainArea;
  errors.rmsL2 = std::sqrt(
      dgsem::mpiAllReduceSum(localL2Squared, communicator) / domainArea);
  errors.linf = dgsem::mpiAllReduceMax(localLinf, communicator);
  return errors;
}

Diagnostics computeGlobalDiagnostics(
    const dgsem::EulerEquation2D& equation, const dgsem::Field2D& state,
    MPI_Comm communicator) {
  Diagnostics local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      Eigen::Vector4d conservative;
      for (int variable = 0; variable < 4; ++variable) {
        conservative(variable) = state.var(variable)(node, element);
      }
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !std::isfinite(density) || !std::isfinite(pressure)) {
        throw std::runtime_error(
            "Supersonic vortex solution contains a non-physical state.");
      }
      local.minDensity = std::min(local.minDensity, density);
      local.maxDensity = std::max(local.maxDensity, density);
      local.minPressure = std::min(local.minPressure, pressure);
      local.maxPressure = std::max(local.maxPressure, pressure);
      local.maxMach = std::max(
          local.maxMach,
          equation.velocity(conservative).norm() /
              equation.soundSpeed(conservative));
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

double globalDensityResidualL2(
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::Field2D& state, double time,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    MPI_Comm communicator) {
  const dgsem::Field2D rhs =
      spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          state, time, localMesh, exchangeCache);
  return spatial.globalVariableL2Norm(
      rhs, dgsem::EulerEquation2D::kDensityIndex, communicator);
}

void writeResidualHistory(
    const std::filesystem::path& path,
    const std::vector<ResidualHistoryRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open residual history CSV: " +
                             path.string());
  }
  out << "step,time,density_residual_l2,density_residual_ratio\n";
  out << std::setprecision(16);
  for (const ResidualHistoryRow& row : rows) {
    out << row.step << ',' << row.time << ',' << row.densityResidualL2 << ','
        << row.densityResidualRatio << '\n';
  }
}

void writeSummary(const std::filesystem::path& path, const RunOptions& options,
                  int ranks, int globalElements, int partitionedElements,
                  const dgsem::OrthonormalLegendre2D& reference,
                  const dgsem::HyperbolicNumericalFlux2D& surfaceFlux,
                  const dgsem::VolumeIntegral2D& volumeIntegral,
                  const std::string& solverName,
                  const std::string& timeIntegratorName,
                  const RunSummary& run, const DensityErrors& errors,
                  const Diagnostics& diagnostics) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open summary CSV: " + path.string());
  }
  out << "grid_level,angular_points,radial_points,angular_elements,"
         "radial_elements,global_elements,partitioned_elements,ranks,degree,"
         "expected_order,geometry,gamma,inner_radius,outer_radius,inner_mach,"
         "inner_density,inner_pressure,inner_sound_speed,initial_condition,"
         "surface_flux,volume_integral,solver,time_integrator,cfl,"
         "lusgs_initial_cfl,lusgs_maximum_cfl,lusgs_ramp_steps,"
         "lusgs_relaxation,max_time,max_steps,"
         "steps,final_time,min_dt,max_dt,elapsed_seconds,initial_residual_l2,"
         "final_residual_l2,residual_ratio,residual_target,"
         "residual_absolute_target,stagnation_checks,"
         "stagnation_minimum_improvement,reached_tolerance,"
         "residual_stagnated,stagnation_relative_improvement,stop_reason,"
         "analysis_degree,density_mean_l1_error,"
         "density_rms_l2_error,density_linf_error,min_density,max_density,"
         "min_pressure,max_pressure,max_mach,vandermonde_condition,"
         "solution_pattern\n";
  out << std::setprecision(16)
      << options.gridLevel << ',' << options.angularElements + 1 << ','
      << options.radialElements + 1 << ',' << options.angularElements << ','
      << options.radialElements << ',' << globalElements << ','
      << partitionedElements << ',' << ranks << ',' << options.degree << ','
      << options.degree + 1 << ",analytic_polar," << kGamma << ','
      << kInnerRadius << ',' << kOuterRadius << ',' << kInnerMach << ','
      << kInnerDensity << ',' << kInnerPressure << ',' << kInnerSoundSpeed
      << ',' << options.initialCondition << ',' << surfaceFlux.name() << ','
      << volumeIntegral.name() << ',' << solverName << ','
      << timeIntegratorName << ','
      << (options.solverMode == "lusgs" ? options.lusgsMaximumCfl
                                         : options.cfl)
      << ',' << options.lusgsInitialCfl << ',' << options.lusgsMaximumCfl
      << ',' << options.lusgsRampSteps << ',' << options.lusgsRelaxation
      << ','
      << options.finalTime << ',' << options.maximumSteps << ',' << run.steps
      << ',' << run.time << ',' << run.minDt << ',' << run.maxDt << ','
      << run.elapsedSeconds << ',' << run.initialResidual << ','
      << run.finalResidual << ',' << run.residualRatio << ','
      << options.residualDropTolerance << ','
      << options.absoluteResidualTolerance << ','
      << options.residualStagnationChecks << ','
      << options.residualStagnationMinimumImprovement << ','
      << (run.reachedTolerance ? 1 : 0) << ','
      << (run.residualStagnated ? 1 : 0) << ','
      << run.stagnationRelativeImprovement << ',' << run.stopReason << ','
      << errors.analysisDegree << ',' << errors.meanL1 << ',' << errors.rmsL2
      << ',' << errors.linf << ',' << diagnostics.minDensity << ','
      << diagnostics.maxDensity << ',' << diagnostics.minPressure << ','
      << diagnostics.maxPressure << ',' << diagnostics.maxMach << ','
      << reference.vandermondeConditionNumber() << ','
      << (options.skipSolutionOutput
              ? "disabled"
              : dgsem::mpiRankFilePattern(kOutputBaseName, "solution"))
      << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    dgsem::MPIEnvironment mpi(argc, argv);
    dgsem::RankAwareLogger logger(mpi);
    const RunOptions options = parseOptions(argc, argv);
    if (hasFlag(argc, argv, "--help")) {
      return 0;
    }

    const dgsem::OrthonormalLegendre2D reference(options.degree);
    dgsem::CurvilinearQuadMeshData2D meshData = makeQuarterAnnulusMeshData(
        options.radialElements, options.angularElements);
    dgsem::MeshTopology2D globalTopology =
        dgsem::UnstructuredQuadTopologyBuilder2D::build(
            meshData.cornerPoints, meshData.elements, meshData.boundaryEdges,
            reference.numFaceNodes());
    auto globalMesh = std::make_shared<AnalyticQuarterAnnulusMesh2D>(
        std::move(globalTopology), reference,
        sequentialElementIds(options.radialElements * options.angularElements),
        options.radialElements, options.angularElements);
    if (mpi.size() > globalMesh->numElements()) {
      throw std::invalid_argument(
          "Supersonic vortex requires no more MPI ranks than elements.");
    }

    const dgsem::StaticElementPartition2D partition(
        globalMesh->numElements(), mpi.rank(), mpi.size());
    const dgsem::StaticLocalMesh2D localMesh =
        buildStaticLocalAnalyticQuarterAnnulusMesh(
            *globalMesh, partition, reference, options.radialElements,
            options.angularElements);
    if (!localMesh.hasMesh()) {
      throw std::runtime_error(
          "Supersonic vortex produced an empty local mesh.");
    }

    if (mpi.isRoot()) {
      std::filesystem::create_directories(options.outputDir);
      if (!options.skipSolutionOutput) {
        dgsem::removeMPIRankCsvFiles(options.outputDir, kOutputBaseName,
                                     "solution");
      }
      std::filesystem::remove(
          options.outputDir /
          "dgsem2d_euler_supersonic_vortex_annulus_mpi_residual_history.csv");
      std::filesystem::remove(
          options.outputDir /
          "dgsem2d_euler_supersonic_vortex_annulus_mpi_summary.csv");
    }
#if DGSEM_USE_MPI
    MPI_Barrier(mpi.communicator());
#endif

    auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto volumeIntegral = makeVolumeIntegral(options.volumeForm);
    auto timeIntegrator = makeTimeIntegrator(options.timeIntegrator);
    auto exactBoundary =
        std::make_shared<ExactSupersonicVortexBoundary2D>();
    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    boundary
        ->registerBoundary("inner_wall",
                           std::make_shared<dgsem::SlipWallEulerBoundary2D>())
        .registerBoundary("outer_exact", exactBoundary)
        .registerBoundary("inflow_exact", exactBoundary)
        .registerBoundary(
            "outflow",
            std::make_shared<dgsem::SupersonicOutflowEulerBoundary2D>());

    dgsem::DGSpatialOperator2D spatial(
        reference, localMesh.meshPtr(), equation, surfaceFlux, boundary,
        volumeIntegral);
    dgsem::DGSolver2D solver(spatial, timeIntegrator);
    const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
        localMesh, reference, mpi.communicator());
    dgsem::LUSGSOptions2D lusgsOptions;
    lusgsOptions.cfl = options.lusgsInitialCfl;
    lusgsOptions.relaxation = options.lusgsRelaxation;
    lusgsOptions.stateIsAdmissible = [equation](
                                          const Eigen::VectorXd& value) {
      try {
        return equation->density(value) > 1.0e-12 &&
               equation->pressure(value) > 1.0e-12;
      } catch (const std::exception&) {
        return false;
      }
    };
    dgsem::LUSGSSteadySolver2D lusgsSolver(spatial, lusgsOptions);
    dgsem::Field2D state = spatial.sample([&](double x, double y) {
      if (options.initialCondition == "exact") {
        return exactConservativeState(*equation, x, y);
      }
      return paperInitialState(*equation, x, y);
    });

    RunSummary run;
    run.minDt = std::numeric_limits<double>::infinity();
    run.initialResidual = globalDensityResidualL2(
        spatial, state, 0.0, localMesh, exchangeCache,
        mpi.communicator());
    run.finalResidual = run.initialResidual;
    if (!(run.initialResidual >= 0.0) ||
        !std::isfinite(run.initialResidual)) {
      throw std::runtime_error(
          "Supersonic vortex initial residual is invalid.");
    }
    run.residualRatio = run.initialResidual == 0.0 ? 0.0 : 1.0;
    bool relativeResidualReached =
        run.residualRatio <= options.residualDropTolerance;
    bool absoluteResidualReached =
        run.finalResidual <= options.absoluteResidualTolerance;
    ResidualStagnationMonitor stagnationMonitor(
        options.residualStagnationChecks,
        options.residualStagnationMinimumImprovement);
    stagnationMonitor.observe(run.initialResidual);
    std::vector<ResidualHistoryRow> residualHistory;
    if (mpi.isRoot()) {
      residualHistory.push_back(
          {0, 0.0, run.initialResidual, run.residualRatio});
    }

    logger.root()
        << std::setprecision(16)
        << "2D Euler Liang-Jameson-Wang supersonic vortex MPI run\n"
        << "  ranks                 : " << mpi.size() << '\n'
        << "  grid level            : " << options.gridLevel << '\n'
        << "  mentor grid points    : " << options.angularElements + 1
        << " x " << options.radialElements + 1 << '\n'
        << "  elements ntheta/nr    : " << options.angularElements << "/"
        << options.radialElements << '\n'
        << "  global elements       : " << globalMesh->numElements() << '\n'
        << "  degree/order          : " << options.degree << "/"
        << options.degree + 1 << '\n'
        << "  geometry              : analytic polar quarter annulus\n"
        << "  radii inner/outer     : " << kInnerRadius << "/"
        << kOuterRadius << '\n'
        << "  inner Mach/rho/p/c    : " << kInnerMach << "/"
        << kInnerDensity << "/" << kInnerPressure << "/"
        << kInnerSoundSpeed << '\n'
        << "  boundaries            : inner slip; outer+bottom exact; "
           "top extrapolation\n"
        << "  initial condition     : " << options.initialCondition << '\n'
        << "  surface flux          : " << surfaceFlux->name() << '\n'
        << "  volume integral       : " << volumeIntegral->name() << '\n'
        << "  solver                : "
        << (options.solverMode == "lusgs" ? lusgsSolver.name()
                                           : "ExplicitPseudoTime2D")
        << '\n'
        << "  integrator            : "
        << (options.solverMode == "explicit" ? solver.integrator().name()
                                               : "not used")
        << '\n';
    if (options.solverMode == "lusgs") {
      logger.root()
          << "  LU-SGS CFL ramp       : " << options.lusgsInitialCfl
          << " -> " << options.lusgsMaximumCfl << " over "
          << options.lusgsRampSteps << " iterations\n"
          << "  LU-SGS relaxation     : " << options.lusgsRelaxation
          << '\n';
    } else {
      logger.root() << "  explicit CFL          : " << options.cfl << '\n';
    }
    logger.root()
        << "  max accumulated pseudo-time: " << options.finalTime << '\n'
        << "  relative residual target: "
        << options.residualDropTolerance << '\n'
        << "  absolute residual target: "
        << options.absoluteResidualTolerance << '\n'
        << "  stagnation window     : "
        << options.residualStagnationChecks << " intervals, minimum "
        << options.residualStagnationMinimumImprovement
        << " relative improvement\n"
        << "  initial rho RHS L2    : " << run.initialResidual << std::endl;

    const auto start = std::chrono::steady_clock::now();
    while (run.time < options.finalTime &&
           run.steps < options.maximumSteps &&
           !relativeResidualReached && !absoluteResidualReached &&
           !run.residualStagnated) {
      double dt = 0.0;
      double activeCfl = options.cfl;
      double appliedRelaxation = 1.0;
      if (options.solverMode == "lusgs") {
        const double rampFraction = std::min(
            1.0, static_cast<double>(run.steps) /
                     static_cast<double>(options.lusgsRampSteps));
        activeCfl = options.lusgsInitialCfl * std::pow(
            options.lusgsMaximumCfl / options.lusgsInitialCfl,
            rampFraction);
        lusgsSolver.setCfl(activeCfl);
        const dgsem::LUSGSIterationResult2D iteration =
            lusgsSolver.iterateWithMPIInterfaceFaces(
                state, run.time, localMesh, exchangeCache);
        dt = iteration.minimumLocalPseudoTimeStep;
        appliedRelaxation = iteration.appliedRelaxation;
      } else {
        const double estimatedDt = solver.estimateGlobalHyperbolicDt(
            state, options.cfl, mpi.communicator());
        if (!(estimatedDt > 0.0) || !std::isfinite(estimatedDt)) {
          throw std::runtime_error(
              "Supersonic vortex produced an invalid time step.");
        }
        dt = std::min(estimatedDt, options.finalTime - run.time);
        solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
            state, run.time, dt, localMesh, exchangeCache);
      }
      dt = std::min(dt, options.finalTime - run.time);
      if (!(dt > 0.0) || !std::isfinite(dt)) {
        throw std::runtime_error(
            "Supersonic vortex produced an invalid pseudo-time step.");
      }
      run.time += dt;
      ++run.steps;
      run.minDt = std::min(run.minDt, dt);
      run.maxDt = std::max(run.maxDt, dt);

      const bool reportProgress =
          options.progressInterval > 0 &&
          run.steps % options.progressInterval == 0;
      const bool scheduledResidualCheck =
          run.steps % options.residualCheckInterval == 0;
      const bool checkResidual =
          scheduledResidualCheck ||
          reportProgress ||
          run.time >= options.finalTime ||
          run.steps >= options.maximumSteps;
      if (checkResidual) {
        run.finalResidual = globalDensityResidualL2(
            spatial, state, run.time, localMesh, exchangeCache,
            mpi.communicator());
        if (!(run.finalResidual >= 0.0) ||
            !std::isfinite(run.finalResidual)) {
          throw std::runtime_error(
              "Supersonic vortex density residual is invalid.");
        }
        run.residualRatio =
            run.initialResidual == 0.0
                ? 0.0
                : run.finalResidual / run.initialResidual;
        relativeResidualReached =
            run.residualRatio <= options.residualDropTolerance;
        absoluteResidualReached =
            run.finalResidual <= options.absoluteResidualTolerance;
        if (scheduledResidualCheck && !relativeResidualReached &&
            !absoluteResidualReached) {
          run.residualStagnated =
              stagnationMonitor.observe(run.finalResidual);
          run.stagnationRelativeImprovement =
              stagnationMonitor.lastRelativeImprovement();
        }
        if (mpi.isRoot()) {
          residualHistory.push_back(
              {run.steps, run.time, run.finalResidual, run.residualRatio});
        }
      }

      if (reportProgress) {
        const Diagnostics diagnostics = computeGlobalDiagnostics(
            *equation, state, mpi.communicator());
        logger.root() << "  step " << run.steps << ", t=" << run.time
                      << ", dt=" << dt << ", CFL=" << activeCfl;
        if (options.solverMode == "lusgs") {
          logger.root() << ", omega=" << appliedRelaxation;
        }
        logger.root() << ", rho/p min="
                      << diagnostics.minDensity << "/"
                      << diagnostics.minPressure << ", Mmax="
                      << diagnostics.maxMach << ", residual ratio="
                      << run.residualRatio << ", rho RHS L2="
                      << run.finalResidual << std::endl;
      }
    }
    if (run.steps == 0) {
      run.minDt = 0.0;
    }
    const double localElapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    run.elapsedSeconds =
        dgsem::mpiAllReduceMax(localElapsed, mpi.communicator());
    run.reachedTolerance =
        relativeResidualReached || absoluteResidualReached;
    if (absoluteResidualReached) {
      run.stopReason = "density_absolute_residual";
    } else if (relativeResidualReached) {
      run.stopReason = "density_relative_residual_drop";
    } else if (run.residualStagnated) {
      run.stopReason = "density_residual_stagnation";
    } else if (run.steps >= options.maximumSteps) {
      run.stopReason = "max_steps";
    } else {
      run.stopReason = "max_time";
    }

    const DensityErrors errors = computeDensityErrors(
        reference, localMesh, state, options.radialElements,
        options.angularElements, mpi.communicator());
    const Diagnostics diagnostics = computeGlobalDiagnostics(
        *equation, state, mpi.communicator());
    const int partitionedElements = static_cast<int>(
        dgsem::mpiAllReduceSum(
            static_cast<double>(localMesh.numLocalElements()),
            mpi.communicator()));
    if (partitionedElements != globalMesh->numElements()) {
      throw std::runtime_error(
          "Supersonic vortex MPI partition lost elements.");
    }

    if (!options.skipSolutionOutput) {
      dgsem::writeMPIEulerStateSolutionCsv2D(
          dgsem::mpiRankCsvPath(options.outputDir, kOutputBaseName,
                                "solution", mpi.rank()),
          *equation, spatial.mesh(), localMesh, state, run.time, mpi.rank());
    }

    if (mpi.isRoot()) {
      writeResidualHistory(
          options.outputDir /
              "dgsem2d_euler_supersonic_vortex_annulus_mpi_residual_history.csv",
          residualHistory);
      writeSummary(
          options.outputDir /
              "dgsem2d_euler_supersonic_vortex_annulus_mpi_summary.csv",
          options, mpi.size(), globalMesh->numElements(),
          partitionedElements, reference, *surfaceFlux, *volumeIntegral,
          options.solverMode == "lusgs" ? lusgsSolver.name()
                                         : "ExplicitPseudoTime2D",
          options.solverMode == "explicit" ? solver.integrator().name()
                                            : "none",
          run, errors, diagnostics);
    }

    logger.root()
        << "  stop reason           : " << run.stopReason << '\n'
        << "  steps/final time      : " << run.steps << "/" << run.time
        << '\n'
        << "  rho residual L2       : " << run.initialResidual << " -> "
        << run.finalResidual << '\n'
        << "  rho residual ratio    : " << run.residualRatio << '\n'
        << "  reached tolerance     : "
        << (run.reachedTolerance ? "yes" : "no") << '\n'
        << "  residual stagnated    : "
        << (run.residualStagnated ? "yes" : "no") << '\n'
        << "  stagnation improvement: "
        << run.stagnationRelativeImprovement << '\n'
        << "  density L1/L2/Linf    : " << errors.meanL1 << "/"
        << errors.rmsL2 << "/" << errors.linf << '\n'
        << "  final rho range       : " << diagnostics.minDensity << " .. "
        << diagnostics.maxDensity << '\n'
        << "  final p range         : " << diagnostics.minPressure << " .. "
        << diagnostics.maxPressure << '\n'
        << "  final max Mach        : " << diagnostics.maxMach << '\n'
        << "  elapsed seconds       : " << run.elapsedSeconds << '\n'
        << "  output directory      : " << options.outputDir << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Supersonic vortex annulus MPI run failed: " << error.what()
              << '\n';
    return 1;
  }
}
