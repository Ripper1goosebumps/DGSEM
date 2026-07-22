#include "subsonic_cylinder_mpi_solver.hpp"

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
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace dgsem_examples {
namespace {

constexpr double kPi = 3.14159265358979323846;

constexpr double kTable37RadialAlpha = 1.03803945;
constexpr int kTable37FinestAngularPoints = 256;
constexpr int kTable37FinestRadialIntervals = 128;

struct RunOptions {
  explicit RunOptions(const SubsonicCylinderMpiConfig& config)
      : degree(config.defaultDegree),
        radialElements(config.defaultRadialElements),
        angularElements(config.defaultAngularElements),
        finalTime(config.defaultFinalTime),
        cfl(config.defaultCfl),
        residualDropTolerance(config.defaultResidualDropTolerance),
        residualCheckInterval(config.defaultResidualCheckInterval),
        maximumSteps(config.defaultMaximumSteps),
        progressInterval(config.defaultProgressInterval),
        solverMode(config.defaultSolverMode),
        lusgsInitialCfl(config.defaultLusgsInitialCfl),
        lusgsMaximumCfl(config.defaultLusgsMaximumCfl),
        lusgsMinimumCfl(config.defaultLusgsMinimumCfl),
        lusgsRampSteps(config.defaultLusgsRampSteps),
        lusgsRelaxation(config.defaultLusgsRelaxation),
        lusgsStagnationChecks(config.defaultLusgsStagnationChecks),
        lusgsStagnationMinimumImprovement(
            config.defaultLusgsStagnationMinimumImprovement),
        outputDir(config.defaultOutputDir) {}

  int degree;
  int radialElements;
  int angularElements;
  double finalTime;
  double cfl;
  double residualDropTolerance;
  int residualCheckInterval;
  int maximumSteps;
  int progressInterval;
  std::string solverMode;
  double lusgsInitialCfl;
  double lusgsMaximumCfl;
  double lusgsMinimumCfl;
  int lusgsRampSteps;
  double lusgsRelaxation;
  int lusgsStagnationChecks;
  double lusgsStagnationMinimumImprovement;
  bool lusgsAdaptiveCfl = true;
  bool fixedTime = false;
  std::string farfieldBoundary = "characteristic";
  std::filesystem::path outputDir;
};

struct Diagnostics {
  double mass = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
  double maxDensity = -std::numeric_limits<double>::infinity();
  double maxPressure = -std::numeric_limits<double>::infinity();
  double maxMach = 0.0;
};

struct EntropyNorms {
  int postprocessingDegree = 0;
  long long numElements = 0;
  double entropyInf = 0.0;
  double domainArea = 0.0;
  double cellMeanL1 = 0.0;
  double cellRmsL2 = 0.0;
  double cellLinf = 0.0;
  double areaMeanL1 = 0.0;
  double areaRmsL2 = 0.0;
  double areaLinf = 0.0;
};

struct ResidualHistoryRow {
  int step = 0;
  double time = 0.0;
  double densityResidualL2 = 0.0;
  double densityResidualRatio = 0.0;
  double activeCfl = 0.0;
  double appliedRelaxation = 1.0;
  double maximumAbsoluteCorrection = 0.0;
};

struct ResidualSummary {
  double initialDensityResidualL2 = 0.0;
  double finalDensityResidualL2 = 0.0;
  double densityResidualRatio = 1.0;
  bool reachedTolerance = false;
  std::string stopReason;
};

double degreesToRadians(double degrees) {
  return degrees * kPi / 180.0;
}

double freestreamSoundSpeed(const SubsonicCylinderMpiConfig& config) {
  return std::sqrt(config.gamma * config.pressureInf / config.densityInf);
}

double freestreamSpeed(const SubsonicCylinderMpiConfig& config) {
  return config.machInf * freestreamSoundSpeed(config);
}

dgsem::EulerPrimitiveState2D freestreamPrimitive(
    const SubsonicCylinderMpiConfig& config) {
  const double angle = degreesToRadians(config.angleOfAttackDegrees);
  const double speed = freestreamSpeed(config);
  dgsem::EulerPrimitiveState2D primitive;
  primitive.density = config.densityInf;
  primitive.velocityX = speed * std::cos(angle);
  primitive.velocityY = speed * std::sin(angle);
  primitive.pressure = config.pressureInf;
  return primitive;
}

Eigen::Vector4d freestreamState(
    const dgsem::EulerEquation2D& equation,
    const SubsonicCylinderMpiConfig& config) {
  const dgsem::EulerPrimitiveState2D primitive =
      freestreamPrimitive(config);
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

double logarithmicRadius(int radialIndex, int radialElements,
                         const SubsonicCylinderMpiConfig& config) {
  const double fraction =
      static_cast<double>(radialIndex) / static_cast<double>(radialElements);
  return config.cylinderRadius *
         std::exp(fraction *
                  std::log(config.outerRadius / config.cylinderRadius));
}

double table37Radius(double finestRadialCoordinate,
                     const SubsonicCylinderMpiConfig& config) {
  const double geometricSum =
      kTable37RadialAlpha *
      (std::pow(kTable37RadialAlpha, finestRadialCoordinate) - 1.0) /
      (kTable37RadialAlpha - 1.0);
  return config.cylinderRadius *
         (1.0 + 2.0 * kPi /
                    static_cast<double>(kTable37FinestAngularPoints) *
                    geometricSum);
}

double table37RadiusDerivative(
    double finestRadialCoordinate,
    const SubsonicCylinderMpiConfig& config) {
  return config.cylinderRadius * 2.0 * kPi /
         static_cast<double>(kTable37FinestAngularPoints) *
         kTable37RadialAlpha *
         std::pow(kTable37RadialAlpha, finestRadialCoordinate) *
         std::log(kTable37RadialAlpha) /
         (kTable37RadialAlpha - 1.0);
}

void validateTable37Grid(int radialElements, int angularElements) {
  if (angularElements < 16 || angularElements > 256 ||
      (angularElements & (angularElements - 1)) != 0 ||
      radialElements * 2 != angularElements ||
      kTable37FinestAngularPoints % angularElements != 0 ||
      kTable37FinestRadialIntervals % radialElements != 0) {
    throw std::invalid_argument(
        "Table 3.7 grid requires (ntheta,nr) equal to (16,8), "
        "(32,16), (64,32), (128,64), or (256,128).");
  }
}

double radialGridPoint(int radialIndex, int radialElements,
                       const SubsonicCylinderMpiConfig& config) {
  if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
    const double finestStride =
        static_cast<double>(kTable37FinestRadialIntervals) /
        static_cast<double>(radialElements);
    return table37Radius(static_cast<double>(radialIndex) * finestStride,
                         config);
  }
  return logarithmicRadius(radialIndex, radialElements, config);
}

int pointIndex(int radialIndex, int angularIndex, int angularElements) {
  int wrappedAngularIndex = angularIndex % angularElements;
  if (wrappedAngularIndex < 0) {
    wrappedAngularIndex += angularElements;
  }
  return radialIndex * angularElements + wrappedAngularIndex;
}

dgsem::MeshPoint2D polarPoint(double radius, double theta) {
  return {radius * std::cos(theta), radius * std::sin(theta)};
}

dgsem::CurvilinearQuadMeshData2D makeAnnularCylinderMeshData(
    int radialElements, int angularElements,
    const SubsonicCylinderMpiConfig& config) {
  if (radialElements < 1) {
    throw std::invalid_argument("Annular cylinder mesh requires nr >= 1.");
  }
  if (angularElements < 3) {
    throw std::invalid_argument("Annular cylinder mesh requires ntheta >= 3.");
  }
  if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
    validateTable37Grid(radialElements, angularElements);
  }

  dgsem::CurvilinearQuadMeshData2D data;
  data.geometryDegree = 0;
  data.cornerPoints.reserve((radialElements + 1) * angularElements);
  data.elements.reserve(radialElements * angularElements);
  data.boundaryEdges.reserve(2 * angularElements);

  for (int radial = 0; radial <= radialElements; ++radial) {
    const double radius = radialGridPoint(radial, radialElements, config);
    for (int angular = 0; angular < angularElements; ++angular) {
      const double theta =
          2.0 * kPi * static_cast<double>(angular) /
          static_cast<double>(angularElements);
      data.cornerPoints.push_back(polarPoint(radius, theta));
    }
  }

  for (int radial = 0; radial < radialElements; ++radial) {
    for (int angular = 0; angular < angularElements; ++angular) {
      const int angularNext = angular + 1;

      dgsem::QuadElementNodes2D element{
          pointIndex(radial, angular, angularElements),
          pointIndex(radial + 1, angular, angularElements),
          pointIndex(radial + 1, angularNext, angularElements),
          pointIndex(radial, angularNext, angularElements)};
      data.elements.push_back(element);

      const bool cylinderBoundary = radial == 0;
      const bool farfieldBoundary = radial == radialElements - 1;
      if (cylinderBoundary) {
        data.boundaryEdges.push_back({element[0], element[3], "cylinder"});
      }
      if (farfieldBoundary) {
        data.boundaryEdges.push_back({element[1], element[2], "farfield"});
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

class AnalyticAnnularCylinderMesh2D final : public dgsem::Mesh2D {
 public:
  AnalyticAnnularCylinderMesh2D(
      dgsem::MeshTopology2D topology,
      const dgsem::OrthonormalLegendre2D& reference,
      std::vector<int> elementGlobalIds, int radialElements,
      int angularElements, const SubsonicCylinderMpiConfig& config)
      : numNodesPerElement_(reference.numNodes()),
        numFaceNodes_(reference.numFaceNodes()),
        topology_(std::move(topology)),
        elementGlobalIds_(std::move(elementGlobalIds)),
        radialElements_(radialElements),
        angularElements_(angularElements),
        config_(config),
        logRadiusRatio_(
            std::log(config.outerRadius / config.cylinderRadius)) {
    validateTopology();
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
    if (element < 0 || element >= numElements()) {
      throw std::out_of_range("Analytic annular mesh element out of range.");
    }
    if (localFace < 0 ||
        localFace >= dgsem::OrthonormalLegendre2D::kNumFaces) {
      throw std::out_of_range("Analytic annular mesh face out of range.");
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
  void validateTopology() const {
    if (topology_.numElements < 1 || topology_.numGlobalNodes < 4 ||
        topology_.numFaces < 1) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D requires a non-empty topology.");
    }
    if (topology_.numFacesPerElement !=
        dgsem::OrthonormalLegendre2D::kNumFaces) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D requires quadrilateral topology.");
    }
    if (topology_.numFaceNodes != numFaceNodes_) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D topology/reference face-node "
          "mismatch.");
    }
    if (topology_.elementToNode.rows() != 4 ||
        topology_.elementToNode.cols() != topology_.numElements) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D elementToNode shape mismatch.");
    }
    if (static_cast<int>(elementGlobalIds_.size()) !=
        topology_.numElements) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D element id count mismatch.");
    }
    if (radialElements_ < 1 || angularElements_ < 3) {
      throw std::invalid_argument(
          "AnalyticAnnularCylinderMesh2D received invalid annulus dimensions.");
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

    const Eigen::VectorXd& rNodes = reference.rNodes();
    const Eigen::VectorXd& sNodes = reference.sNodes();

    for (int element = 0; element < numElements(); ++element) {
      const int globalElement = elementGlobalIds_.at(element);
      if (globalElement < 0 ||
          globalElement >= radialElements_ * angularElements_) {
        throw std::out_of_range(
            "Analytic annular mesh global element id is out of range.");
      }
      const int radial = globalElement / angularElements_;
      const int angular = globalElement % angularElements_;

      for (int node = 0; node < numNodesPerElement_; ++node) {
        const double xi = rNodes(node);
        const double eta = sNodes(node);
        assignAnalyticNodeCoordinates(element, node, radial, angular, xi,
                                      eta);
      }
    }

    dgsem::rebuildDiscreteCurvilinearMetricTerms2D(geometry_, reference);
  }

  void assignAnalyticNodeCoordinates(int element, int node, int radial,
                                     int angular, double xi, double eta) {
    const double radialCoordinate =
        static_cast<double>(radial) + 0.5 * (xi + 1.0);
    double radius = 0.0;
    if (config_.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
      const double finestStride =
          static_cast<double>(kTable37FinestRadialIntervals) /
          static_cast<double>(radialElements_);
      const double finestRadialCoordinate = radialCoordinate * finestStride;
      radius = table37Radius(finestRadialCoordinate, config_);
    } else {
      radius = config_.cylinderRadius *
               std::exp((radialCoordinate /
                         static_cast<double>(radialElements_)) *
                        logRadiusRatio_);
    }
    const double theta =
        (static_cast<double>(angular) + 0.5 * (eta + 1.0)) *
        2.0 * kPi / static_cast<double>(angularElements_);
    const double cosTheta = std::cos(theta);
    const double sinTheta = std::sin(theta);

    geometry_.x(node, element) = radius * cosTheta;
    geometry_.y(node, element) = radius * sinTheta;
  }

  int numNodesPerElement_ = 0;
  int numFaceNodes_ = 0;
  dgsem::MeshTopology2D topology_;
  std::vector<int> elementGlobalIds_;
  int radialElements_ = 0;
  int angularElements_ = 0;
  SubsonicCylinderMpiConfig config_;
  double logRadiusRatio_ = 0.0;
  dgsem::ElementGeometryCache2D geometry_;
};

dgsem::StaticLocalMesh2D buildStaticLocalAnalyticAnnularCylinderMesh2D(
    const dgsem::Mesh2D& globalMesh,
    const dgsem::StaticElementPartition2D& partition,
    const dgsem::OrthonormalLegendre2D& reference,
    int radialElements, int angularElements,
    const SubsonicCylinderMpiConfig& config) {
  const dgsem::StaticLocalMesh2D topologyLocalMesh =
      dgsem::buildStaticLocalMesh2D(globalMesh, partition, reference);
  if (!topologyLocalMesh.hasMesh()) {
    return topologyLocalMesh;
  }

  auto localMesh = std::make_shared<AnalyticAnnularCylinderMesh2D>(
      topologyLocalMesh.mesh().topology(), reference,
      topologyLocalMesh.localToGlobalElement(), radialElements,
      angularElements, config);
  return dgsem::StaticLocalMesh2D(
      partition, std::move(localMesh),
      topologyLocalMesh.localToGlobalElement(),
      topologyLocalMesh.localToGlobalNode(),
      topologyLocalMesh.localToGlobalFace(),
      topologyLocalMesh.mpiInterfaceFaces());
}

class SubsonicFarfieldEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  explicit SubsonicFarfieldEulerBoundary2D(
      dgsem::EulerPrimitiveState2D freestream)
      : freestream_(freestream),
        inflow_(freestream),
        outflow_(freestream.pressure) {}

  std::string name() const override { return "EulerSubsonicFarfield2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    inflow_.validateForEquation(equation);
    outflow_.validateForEquation(equation);
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    const double normalNorm = faceGeometry.outwardNormal.norm();
    if (normalNorm <= 0.0) {
      throw std::invalid_argument(
          "SubsonicFarfieldEulerBoundary2D requires non-zero face normal.");
    }
    const Eigen::Vector2d unitNormal =
        faceGeometry.outwardNormal / normalNorm;
    const Eigen::Vector2d freeVelocity(freestream_.velocityX,
                                       freestream_.velocityY);

    if (freeVelocity.dot(unitNormal) < 0.0) {
      return inflow_.exteriorState(equation, faceGeometry, interiorState,
                                   time);
    }
    return outflow_.exteriorState(equation, faceGeometry, interiorState, time);
  }

 private:
  dgsem::EulerPrimitiveState2D freestream_;
  dgsem::SubsonicInflowEulerBoundary2D inflow_;
  dgsem::SubsonicOutflowEulerBoundary2D outflow_;
};

bool hasFlag(int argc, char** argv, const std::string& flag) {
  for (int argument = 1; argument < argc; ++argument) {
    if (argv[argument] == flag) {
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

int optionInt(int argc, char** argv, const std::string& option,
              int defaultValue) {
  const std::string value =
      optionString(argc, argv, option, std::to_string(defaultValue));
  const int parsed = std::stoi(value);
  if (parsed <= 0) {
    throw std::invalid_argument(option + " requires a positive integer.");
  }
  return parsed;
}

double optionDouble(int argc, char** argv, const std::string& option,
                    double defaultValue) {
  for (int argument = 1; argument + 1 < argc; ++argument) {
    if (argv[argument] == option) {
      const double parsed = std::stod(argv[argument + 1]);
      if (!std::isfinite(parsed) || parsed <= 0.0) {
        throw std::invalid_argument(option + " requires a positive value.");
      }
      return parsed;
    }
  }
  return defaultValue;
}

void validateConfiguration(const SubsonicCylinderMpiConfig& config) {
  const bool physicalParametersValid =
      std::isfinite(config.gamma) && config.gamma > 1.0 &&
      std::isfinite(config.densityInf) && config.densityInf > 0.0 &&
      std::isfinite(config.pressureInf) && config.pressureInf > 0.0 &&
      std::isfinite(config.machInf) && config.machInf > 0.0 &&
      std::isfinite(config.angleOfAttackDegrees) &&
      std::isfinite(config.cylinderRadius) && config.cylinderRadius > 0.0 &&
      std::isfinite(config.outerRadius) &&
      config.outerRadius > config.cylinderRadius;
  const bool numericalParametersValid =
      config.defaultDegree > 0 && config.defaultRadialElements > 0 &&
      config.defaultAngularElements > 2 &&
      std::isfinite(config.defaultFinalTime) &&
      config.defaultFinalTime > 0.0 && std::isfinite(config.defaultCfl) &&
      config.defaultCfl > 0.0 &&
      std::isfinite(config.defaultResidualDropTolerance) &&
      config.defaultResidualDropTolerance > 0.0 &&
      config.defaultResidualCheckInterval > 0 &&
      config.defaultMaximumSteps > 0 && config.defaultProgressInterval > 0 &&
      (config.defaultSolverMode == "explicit" ||
       config.defaultSolverMode == "lusgs") &&
      std::isfinite(config.defaultLusgsInitialCfl) &&
      config.defaultLusgsInitialCfl > 0.0 &&
      std::isfinite(config.defaultLusgsMaximumCfl) &&
      config.defaultLusgsMaximumCfl >= config.defaultLusgsInitialCfl &&
      std::isfinite(config.defaultLusgsMinimumCfl) &&
      config.defaultLusgsMinimumCfl > 0.0 &&
      config.defaultLusgsMinimumCfl <= config.defaultLusgsInitialCfl &&
      config.defaultLusgsRampSteps > 0 &&
      std::isfinite(config.defaultLusgsRelaxation) &&
      config.defaultLusgsRelaxation > 0.0 &&
      config.defaultLusgsRelaxation <= 1.0 &&
      config.defaultLusgsStagnationChecks > 0 &&
      std::isfinite(config.defaultLusgsStagnationMinimumImprovement) &&
      config.defaultLusgsStagnationMinimumImprovement > 0.0 &&
      config.defaultLusgsStagnationMinimumImprovement < 1.0;
  const bool namesValid =
      !config.defaultOutputDir.empty() && !config.outputBaseName.empty() &&
      !config.residualHistoryFileName.empty() &&
      !config.metadataFileName.empty() && !config.programName.empty() &&
      !config.geometryType.empty() && !config.runDescription.empty() &&
      (!config.writeEntropyNorms || !config.entropyNormsFileName.empty());
  if (!physicalParametersValid || !numericalParametersValid || !namesValid) {
    throw std::invalid_argument(
        "Subsonic cylinder MPI configuration is incomplete or invalid.");
  }

  if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
    const double generatedOuterRadius =
        table37Radius(kTable37FinestRadialIntervals, config);
    const double tolerance = 1.0e-6 * config.outerRadius;
    if (std::abs(generatedOuterRadius - config.outerRadius) > tolerance) {
      throw std::invalid_argument(
          "Table 3.7 radial formula does not match the configured outer "
          "radius.");
    }
  }
}

RunOptions parseOptions(int argc, char** argv,
                        const SubsonicCylinderMpiConfig& config) {
  if (hasFlag(argc, argv, "--help")) {
    std::cout
        << "Usage: " << config.programName << " [options]\n"
        << "  --degree N          DG degree ("
        << (config.requireDefaultDegree ? "required " : "default ")
        << config.defaultDegree << ")\n"
        << "  --nr N              radial elements (default "
        << config.defaultRadialElements << ")\n"
        << "  --ntheta N          angular elements (default "
        << config.defaultAngularElements << ")\n"
        << "  --final-time T      maximum pseudo-time (default "
        << config.defaultFinalTime << ")\n"
        << "  --solver MODE       explicit or lusgs (default "
        << config.defaultSolverMode << ")\n"
        << "  --cfl C             explicit global CFL (default "
        << config.defaultCfl
        << ")\n"
        << "  --lusgs-initial-cfl C  initial LU-SGS CFL (default "
        << config.defaultLusgsInitialCfl << ")\n"
        << "  --lusgs-max-cfl C      maximum LU-SGS CFL (default "
        << config.defaultLusgsMaximumCfl << ")\n"
        << "  --lusgs-min-cfl C      adaptive CFL floor (default "
        << config.defaultLusgsMinimumCfl << ")\n"
        << "  --lusgs-ramp-steps N   logarithmic CFL ramp length (default "
        << config.defaultLusgsRampSteps << ")\n"
        << "  --lusgs-relaxation W   update relaxation in (0,1] (default "
        << config.defaultLusgsRelaxation << ")\n"
        << "  --lusgs-stagnation-checks N  checks per adaptive-CFL window "
           "(default "
        << config.defaultLusgsStagnationChecks << ")\n"
        << "  --lusgs-stagnation-improvement F  required fractional residual "
           "improvement (default "
        << config.defaultLusgsStagnationMinimumImprovement << ")\n"
        << "  --lusgs-fixed-cfl       disable adaptive CFL reductions\n"
        << "  --residual-drop R   target rho residual ratio (default "
        << config.defaultResidualDropTolerance << ")\n"
        << "  --residual-check-interval N  residual check interval "
           "(default "
        << config.defaultResidualCheckInterval << ")\n"
        << "  --max-steps N       maximum time steps (default "
        << config.defaultMaximumSteps << ")\n"
        << "  --fixed-time        ignore residual target and run to final-time\n"
        << "  --progress-interval N  root progress print interval "
           "(default "
        << config.defaultProgressInterval << ")\n"
        << "  --farfield MODEL    "
        << (config.characteristicFarfieldOnly
                ? "characteristic (required)\n"
                : "legacy or characteristic (default characteristic)\n")
        << "  entropy norms       "
        << (config.writeEntropyNorms ? "enabled\n" : "disabled\n")
        << "  --output-dir PATH   output directory\n";
  }

  RunOptions options(config);
  options.degree = optionInt(argc, argv, "--degree", options.degree);
  options.radialElements =
      optionInt(argc, argv, "--nr", options.radialElements);
  options.angularElements =
      optionInt(argc, argv, "--ntheta", options.angularElements);
  options.finalTime =
      optionDouble(argc, argv, "--final-time", options.finalTime);
  options.solverMode =
      optionString(argc, argv, "--solver", options.solverMode);
  if (options.solverMode != "explicit" && options.solverMode != "lusgs") {
    throw std::invalid_argument("--solver must be explicit or lusgs.");
  }
  options.cfl = optionDouble(argc, argv, "--cfl", options.cfl);
  options.lusgsInitialCfl = optionDouble(
      argc, argv, "--lusgs-initial-cfl", options.lusgsInitialCfl);
  options.lusgsMaximumCfl = optionDouble(
      argc, argv, "--lusgs-max-cfl", options.lusgsMaximumCfl);
  if (options.lusgsMaximumCfl < options.lusgsInitialCfl) {
    throw std::invalid_argument(
        "--lusgs-max-cfl must be at least --lusgs-initial-cfl.");
  }
  options.lusgsMinimumCfl = optionDouble(
      argc, argv, "--lusgs-min-cfl", options.lusgsMinimumCfl);
  if (options.lusgsMinimumCfl > options.lusgsInitialCfl) {
    throw std::invalid_argument(
        "--lusgs-min-cfl must not exceed --lusgs-initial-cfl.");
  }
  options.lusgsRampSteps = optionInt(
      argc, argv, "--lusgs-ramp-steps", options.lusgsRampSteps);
  options.lusgsRelaxation = optionDouble(
      argc, argv, "--lusgs-relaxation", options.lusgsRelaxation);
  if (options.lusgsRelaxation > 1.0) {
    throw std::invalid_argument(
        "--lusgs-relaxation must lie in (0, 1].");
  }
  options.lusgsStagnationChecks = optionInt(
      argc, argv, "--lusgs-stagnation-checks",
      options.lusgsStagnationChecks);
  options.lusgsStagnationMinimumImprovement = optionDouble(
      argc, argv, "--lusgs-stagnation-improvement",
      options.lusgsStagnationMinimumImprovement);
  if (options.lusgsStagnationMinimumImprovement >= 1.0) {
    throw std::invalid_argument(
        "--lusgs-stagnation-improvement must lie in (0, 1).");
  }
  options.lusgsAdaptiveCfl = !hasFlag(argc, argv, "--lusgs-fixed-cfl");
  options.residualDropTolerance = optionDouble(
      argc, argv, "--residual-drop", options.residualDropTolerance);
  options.residualCheckInterval = optionInt(
      argc, argv, "--residual-check-interval",
      options.residualCheckInterval);
  options.maximumSteps =
      optionInt(argc, argv, "--max-steps", options.maximumSteps);
  options.progressInterval =
      optionInt(argc, argv, "--progress-interval", options.progressInterval);
  options.fixedTime = hasFlag(argc, argv, "--fixed-time");
  if (options.fixedTime && options.solverMode == "lusgs") {
    throw std::invalid_argument(
        "--fixed-time is only supported by --solver explicit; LU-SGS "
        "pseudo-time is not a physical-time integrator.");
  }
  options.farfieldBoundary = optionString(
      argc, argv, "--farfield", options.farfieldBoundary);
  if (options.farfieldBoundary != "legacy" &&
      options.farfieldBoundary != "characteristic") {
    throw std::invalid_argument(
        "--farfield must be legacy or characteristic.");
  }
  if (config.requireDefaultDegree &&
      options.degree != config.defaultDegree) {
    throw std::invalid_argument(
        config.programName + " requires --degree " +
        std::to_string(config.defaultDegree) + ".");
  }
  if (config.characteristicFarfieldOnly &&
      options.farfieldBoundary != "characteristic") {
    throw std::invalid_argument(
        config.programName + " requires --farfield characteristic.");
  }
  options.outputDir =
      optionString(argc, argv, "--output-dir", options.outputDir.string());
  return options;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

Diagnostics computeDiagnostics(const dgsem::EulerEquation2D& equation,
                               const dgsem::DGSpatialOperator2D& spatial,
                               const dgsem::Field2D& state) {
  Diagnostics diagnostics;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      const Eigen::Vector2d velocity = equation.velocity(conservative);
      const double soundSpeed = equation.soundSpeed(conservative);
      const double mach = velocity.norm() / soundSpeed;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);

      diagnostics.mass += weight * density;
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }
  return diagnostics;
}

Diagnostics globalDiagnostics(const Diagnostics& local,
                              MPI_Comm communicator) {
  Diagnostics global;
  global.mass = dgsem::mpiAllReduceSum(local.mass, communicator);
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
    const dgsem::StaticLocalMesh2D& localMesh, MPI_Comm communicator) {
  const dgsem::Field2D rhs =
      spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
          state, time, localMesh, communicator);
  return spatial.globalVariableL2Norm(
      rhs, dgsem::EulerEquation2D::kDensityIndex, communicator);
}

EntropyNorms computeEntropyNorms(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGSpatialOperator2D& spatial,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::Field2D& state, int radialElements, int angularElements,
    const SubsonicCylinderMpiConfig& config, MPI_Comm communicator) {
  const dgsem::OrthonormalLegendre2D& solutionReference =
      spatial.reference();
  if (state.numVars() != 4 ||
      state.numNodesPerElement() != solutionReference.numNodes() ||
      state.numElements() != spatial.numElements()) {
    throw std::invalid_argument(
        "Entropy norm calculation received an incompatible field.");
  }

  // Entropy is nonlinear in the conservative variables.  Interpolate the
  // conservative solution and geometry to a denser GLL rule before taking
  // p/rho^gamma so that the reported norm is not underintegrated.
  const int postprocessingDegree = 2 * solutionReference.degree() + 3;
  const dgsem::OrthonormalLegendre2D postReference(postprocessingDegree);
  const Eigen::MatrixXd nodalToModal =
      solutionReference.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(solutionReference.numNodes(),
                                    solutionReference.numNodes()));
  Eigen::MatrixXd interpolation(postReference.numNodes(),
                                solutionReference.numNodes());
  Eigen::MatrixXd derivativeR(postReference.numNodes(),
                              solutionReference.numNodes());
  Eigen::MatrixXd derivativeS(postReference.numNodes(),
                              solutionReference.numNodes());
  for (int node = 0; node < postReference.numNodes(); ++node) {
    const double r = postReference.rNodes()(node);
    const double s = postReference.sNodes()(node);
    interpolation.row(node) =
        solutionReference.evalBasis(r, s).transpose() * nodalToModal;
    derivativeR.row(node) =
        solutionReference.evalBasisDerivativeR(r, s).transpose() *
        nodalToModal;
    derivativeS.row(node) =
        solutionReference.evalBasisDerivativeS(r, s).transpose() *
        nodalToModal;
  }

  const double entropyInf =
      config.pressureInf / std::pow(config.densityInf, config.gamma);
  double localArea = 0.0;
  double localCellL1 = 0.0;
  double localCellL2Squared = 0.0;
  double localCellLinf = 0.0;
  double localAreaL1Integral = 0.0;
  double localAreaL2SquaredIntegral = 0.0;
  double localAreaLinf = 0.0;

  const dgsem::Mesh2D& mesh = spatial.mesh();
  for (int element = 0; element < spatial.numElements(); ++element) {
    const int globalElement = localMesh.globalElement(element);
    const int radial = globalElement / angularElements;
    const double finestStride =
        static_cast<double>(kTable37FinestRadialIntervals) /
        static_cast<double>(radialElements);
    const double thetaEta = kPi / static_cast<double>(angularElements);
    const Eigen::VectorXd postXr = derivativeR * mesh.x().col(element);
    const Eigen::VectorXd postXs = derivativeS * mesh.x().col(element);
    const Eigen::VectorXd postYr = derivativeR * mesh.y().col(element);
    const Eigen::VectorXd postYs = derivativeS * mesh.y().col(element);
    Eigen::MatrixXd postConservative(postReference.numNodes(), 4);
    for (int variable = 0; variable < 4; ++variable) {
      postConservative.col(variable) =
          interpolation * state.var(variable).col(element);
    }

    double elementArea = 0.0;
    double elementEntropyErrorIntegral = 0.0;
    for (int node = 0; node < postReference.numNodes(); ++node) {
      double jacobian = 0.0;
      if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
        const double radialCoordinate =
            static_cast<double>(radial) +
            0.5 * (postReference.rNodes()(node) + 1.0);
        const double finestRadialCoordinate =
            radialCoordinate * finestStride;
        const double radius = table37Radius(finestRadialCoordinate, config);
        const double radiusXi =
            0.5 * finestStride *
            table37RadiusDerivative(finestRadialCoordinate, config);
        jacobian = radiusXi * radius * thetaEta;
      } else {
        jacobian =
            postXr(node) * postYs(node) - postXs(node) * postYr(node);
      }
      if (!(jacobian > 0.0) || !std::isfinite(jacobian)) {
        throw std::runtime_error(
            "Entropy norm calculation found a non-positive Jacobian.");
      }

      const Eigen::Vector4d conservative = postConservative.row(node);
      const double density = equation.density(conservative);
      const double pressure = equation.pressure(conservative);
      if (!(density > 0.0) || !(pressure > 0.0) ||
          !std::isfinite(density) || !std::isfinite(pressure)) {
        throw std::runtime_error(
            "Entropy norm calculation requires positive finite rho and p.");
      }

      // Paper Eq. (3-76): epsilon_ent =
      // (p/p_inf)/(rho/rho_inf)^gamma - 1.
      const double entropyError =
          (pressure / config.pressureInf) /
              std::pow(density / config.densityInf, config.gamma) -
          1.0;
      const double weight = postReference.weights()(node) * jacobian;
      elementArea += weight;
      elementEntropyErrorIntegral += weight * entropyError;
      localAreaL1Integral += weight * std::abs(entropyError);
      localAreaL2SquaredIntegral +=
          weight * entropyError * entropyError;
      localAreaLinf =
          std::max(localAreaLinf, std::abs(entropyError));
    }

    if (!(elementArea > 0.0) || !std::isfinite(elementArea)) {
      throw std::runtime_error(
          "Entropy norm calculation found a non-positive element area.");
    }
    const double cellMeanEntropyError =
        elementEntropyErrorIntegral / elementArea;
    localArea += elementArea;
    localCellL1 += std::abs(cellMeanEntropyError);
    localCellL2Squared +=
        cellMeanEntropyError * cellMeanEntropyError;
    localCellLinf =
        std::max(localCellLinf, std::abs(cellMeanEntropyError));
  }

  const double globalArea =
      dgsem::mpiAllReduceSum(localArea, communicator);
  const double globalElementCountAsDouble = dgsem::mpiAllReduceSum(
      static_cast<double>(spatial.numElements()), communicator);
  const long long globalElementCount =
      static_cast<long long>(std::llround(globalElementCountAsDouble));
  if (!(globalArea > 0.0) || globalElementCount <= 0) {
    throw std::runtime_error(
        "Entropy norm calculation produced an empty global domain.");
  }

  EntropyNorms norms;
  norms.postprocessingDegree = postprocessingDegree;
  norms.numElements = globalElementCount;
  norms.entropyInf = entropyInf;
  norms.domainArea = globalArea;
  norms.cellMeanL1 =
      dgsem::mpiAllReduceSum(localCellL1, communicator) /
      globalElementCountAsDouble;
  norms.cellRmsL2 = std::sqrt(
      dgsem::mpiAllReduceSum(localCellL2Squared, communicator) /
      globalElementCountAsDouble);
  norms.cellLinf =
      dgsem::mpiAllReduceMax(localCellLinf, communicator);
  norms.areaMeanL1 =
      dgsem::mpiAllReduceSum(localAreaL1Integral, communicator) /
      globalArea;
  norms.areaRmsL2 = std::sqrt(
      dgsem::mpiAllReduceSum(localAreaL2SquaredIntegral, communicator) /
      globalArea);
  norms.areaLinf =
      dgsem::mpiAllReduceMax(localAreaLinf, communicator);
  return norms;
}

void writeCylinderCpCsv(const std::filesystem::path& path,
                        const dgsem::EulerEquation2D& equation,
                        const dgsem::DGSpatialOperator2D& spatial,
                        const dgsem::StaticLocalMesh2D& localMesh,
                        const dgsem::Field2D& state, double time, int rank,
                        const SubsonicCylinderMpiConfig& config) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open cylinder Cp CSV: " +
                             path.string());
  }

  const double dynamicPressure =
      0.5 * config.densityInf * freestreamSpeed(config) *
      freestreamSpeed(config);
  if (dynamicPressure <= 0.0) {
    throw std::runtime_error("Cylinder Cp output requires positive q_inf.");
  }

  out << "time,rank,local_element,global_element,local_face,node,x,y,theta,"
         "pressure,cp,normal_x,normal_y\n";
  out << std::setprecision(16);

  const dgsem::Mesh2D& mesh = spatial.mesh();
  const Eigen::MatrixXi& faceNodeIndices =
      spatial.reference().faceNodeIndices();
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int localFace = 0;
         localFace < dgsem::OrthonormalLegendre2D::kNumFaces; ++localFace) {
      const int face = mesh.elementToFace()(localFace, element);
      if (mesh.faceBoundaryNames().at(face) != "cylinder") {
        continue;
      }

      for (int localNode = 0; localNode < spatial.numFaceNodes();
           ++localNode) {
        const int faceRow = localFace * spatial.numFaceNodes() + localNode;
        const int volumeNode = faceNodeIndices(localFace, localNode);
        const Eigen::Vector4d conservative =
            nodalState(state, volumeNode, element);
        const double pressure = equation.pressure(conservative);
        const double cp =
            (pressure - config.pressureInf) / dynamicPressure;
        double theta = std::atan2(mesh.faceNodeY()(faceRow, element),
                                  mesh.faceNodeX()(faceRow, element));
        if (theta < 0.0) {
          theta += 2.0 * kPi;
        }

        out << time << ',' << rank << ',' << element << ','
            << localMesh.globalElement(element) << ',' << localFace << ','
            << localNode << ',' << mesh.faceNodeX()(faceRow, element) << ','
            << mesh.faceNodeY()(faceRow, element) << ',' << theta << ','
            << pressure << ',' << cp << ','
            << mesh.faceNormalsX()(faceRow, element) << ','
            << mesh.faceNormalsY()(faceRow, element) << '\n';
      }
    }
  }
}

void writeMetadata(const std::filesystem::path& path, int ranks,
                   int globalElements, int partitionedElements,
                   const RunOptions& options, const Diagnostics& initial,
                   const Diagnostics& final, double finalTime, int steps,
                   double minDt, double maxDt, double wallSeconds,
                   double metricIdentityResidual,
                   const ResidualSummary& residual,
                   const SubsonicCylinderMpiConfig& config) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV: " + path.string());
  }

  out << "ranks,degree,geometry_type,radial_elements,angular_elements,";
  if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
    out << "radial_points,angular_points,grid_label,table3_7_alpha,"
           "mesh_outer_radius,";
  }
  out << "global_elements,partitioned_elements,gamma,mach_inf,aoa_deg,"
         "rho_inf,p_inf,u_inf,cylinder_radius,outer_radius,cfl,max_time,"
         "max_steps,mode,steady_solver,lusgs_initial_cfl,lusgs_maximum_cfl,"
         "lusgs_minimum_cfl,lusgs_ramp_steps,lusgs_relaxation,"
         "lusgs_adaptive_cfl,lusgs_stagnation_checks,"
         "lusgs_stagnation_minimum_improvement,residual_drop_tolerance,"
         "residual_check_interval,final_time,steps,min_dt,max_dt,wall_seconds,"
         "initial_mass,final_mass,mass_change,"
         "min_density,max_density,min_pressure,max_pressure,max_mach,"
         "surface_flux,volume_flux,integrator,metric_scheme,"
         "metric_identity_residual,entropy_norms_written,"
         "farfield_boundary,stop_reason,"
         "reached_residual_tolerance,initial_density_residual_l2,"
         "final_density_residual_l2,density_residual_ratio\n";
  out << std::setprecision(16) << ranks << ',' << options.degree << ','
      << config.geometryType << ',' << options.radialElements << ','
      << options.angularElements << ',';
  if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
    out << options.radialElements + 1 << ',' << options.angularElements << ','
        << options.angularElements << 'x' << options.radialElements + 1 << ','
        << kTable37RadialAlpha << ','
        << radialGridPoint(options.radialElements, options.radialElements,
                           config)
        << ',';
  }
  out << globalElements << ','
      << partitionedElements << ',' << config.gamma << ',' << config.machInf
      << ',' << config.angleOfAttackDegrees << ',' << config.densityInf << ','
      << config.pressureInf << ',' << freestreamSpeed(config) << ','
      << config.cylinderRadius << ',' << config.outerRadius << ','
      << options.cfl << ','
      << options.finalTime << ',' << options.maximumSteps << ','
      << (options.fixedTime ? "fixed_time" : "steady") << ','
      << options.solverMode << ',' << options.lusgsInitialCfl << ','
      << options.lusgsMaximumCfl << ',' << options.lusgsMinimumCfl << ','
      << options.lusgsRampSteps << ',' << options.lusgsRelaxation << ','
      << (options.lusgsAdaptiveCfl ? 1 : 0) << ','
      << options.lusgsStagnationChecks << ','
      << options.lusgsStagnationMinimumImprovement << ','
      << options.residualDropTolerance << ','
      << options.residualCheckInterval << ',' << finalTime << ',' << steps
      << ',' << minDt << ',' << maxDt << ',' << wallSeconds << ','
      << initial.mass << ',' << final.mass << ','
      << (final.mass - initial.mass) << ',' << final.minDensity << ','
      << final.maxDensity << ',' << final.minPressure << ','
      << final.maxPressure << ',' << final.maxMach
      << ",Rusanov,EulerRanochaFlux2D,"
      << (options.solverMode == "lusgs" ? "not_used" : "RK4")
      << ",discrete_curl_form,"
      << metricIdentityResidual << ','
      << (config.writeEntropyNorms ? 1 : 0) << ','
      << options.farfieldBoundary << ',' << residual.stopReason << ','
      << (residual.reachedTolerance ? 1 : 0) << ','
      << residual.initialDensityResidualL2 << ','
      << residual.finalDensityResidualL2 << ','
      << residual.densityResidualRatio << '\n';
}

void writeResidualHistoryCsv(
    const std::filesystem::path& path,
    const std::vector<ResidualHistoryRow>& history) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open residual history CSV: " +
                             path.string());
  }
  out << "step,time,density_residual_l2,density_residual_ratio,active_cfl,"
         "applied_relaxation,maximum_absolute_correction\n";
  out << std::setprecision(16);
  for (const ResidualHistoryRow& row : history) {
    out << row.step << ',' << row.time << ',' << row.densityResidualL2 << ','
        << row.densityResidualRatio << ',' << row.activeCfl << ','
        << row.appliedRelaxation << ',' << row.maximumAbsoluteCorrection
        << '\n';
  }
}

void writeEntropyNormsCsv(const std::filesystem::path& path,
                          const EntropyNorms& norms,
                          const RunOptions& options, int ranks,
                          double time) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open entropy norm CSV: " +
                             path.string());
  }

  out << "time,ranks,degree,postprocessing_degree,radial_elements,"
         "angular_elements,global_elements,entropy_inf,domain_area,"
         "cell_mean_l1_error,cell_rms_l2_error,cell_linf_error,"
         "area_mean_l1_error,area_rms_l2_error,area_linf_error,"
         "raw_cell_mean_l1_error,raw_cell_rms_l2_error,"
         "raw_cell_linf_error\n";
  out << std::setprecision(16) << time << ',' << ranks << ','
      << options.degree << ',' << norms.postprocessingDegree << ','
      << options.radialElements << ',' << options.angularElements << ','
      << norms.numElements << ',' << norms.entropyInf << ','
      << norms.domainArea << ',' << norms.cellMeanL1 << ','
      << norms.cellRmsL2 << ',' << norms.cellLinf << ','
      << norms.areaMeanL1 << ',' << norms.areaRmsL2 << ','
      << norms.areaLinf << ','
      << norms.entropyInf * norms.cellMeanL1 << ','
      << norms.entropyInf * norms.cellRmsL2 << ','
      << norms.entropyInf * norms.cellLinf << '\n';
}

}  // namespace

int runSubsonicCylinderMpi(int argc, char** argv,
                           const SubsonicCylinderMpiConfig& config) {
  try {
    dgsem::MPIEnvironment mpi(argc, argv);
    dgsem::RankAwareLogger logger(mpi);
    validateConfiguration(config);
    const RunOptions options = parseOptions(argc, argv, config);
    if (hasFlag(argc, argv, "--help")) {
      return 0;
    }

    const dgsem::OrthonormalLegendre2D reference(options.degree);
    dgsem::CurvilinearQuadMeshData2D meshData =
        makeAnnularCylinderMeshData(options.radialElements,
                                    options.angularElements, config);
    dgsem::MeshTopology2D globalTopology =
        dgsem::UnstructuredQuadTopologyBuilder2D::build(
            meshData.cornerPoints, meshData.elements, meshData.boundaryEdges,
            reference.numFaceNodes());
    auto globalMesh = std::make_shared<AnalyticAnnularCylinderMesh2D>(
        std::move(globalTopology), reference,
        sequentialElementIds(
            options.radialElements * options.angularElements),
        options.radialElements, options.angularElements, config);
    const double metricIdentityResidual =
        dgsem::maxDiscreteMetricIdentityResidual2D(reference, *globalMesh);
    if (!std::isfinite(metricIdentityResidual) ||
        metricIdentityResidual > 1.0e-10) {
      throw std::runtime_error(
          "Subsonic cylinder annulus failed the discrete metric identity "
          "check.");
    }

    auto equation =
        std::make_shared<dgsem::EulerEquation2D>(config.gamma);
    auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
    auto volumeIntegral =
        std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(
            std::make_shared<dgsem::EulerRanochaFlux2D>());
    const Eigen::Vector4d freeStream = freestreamState(*equation, config);

    const dgsem::StaticElementPartition2D partition(
        globalMesh->numElements(), mpi.rank(), mpi.size());
    const dgsem::StaticLocalMesh2D localMesh =
        buildStaticLocalAnalyticAnnularCylinderMesh2D(
            *globalMesh, partition, reference, options.radialElements,
            options.angularElements, config);
    if (!localMesh.hasMesh()) {
      throw std::runtime_error(
          "Subsonic cylinder annulus MPI run requires at least one element "
          "per rank.");
    }

    if (mpi.isRoot()) {
      std::filesystem::create_directories(options.outputDir);
      dgsem::removeMPIRankCsvFiles(options.outputDir, config.outputBaseName,
                                   "solution");
      dgsem::removeMPIRankCsvFiles(options.outputDir, config.outputBaseName,
                                   "cylinder_cp");
      std::filesystem::remove(options.outputDir /
                              config.entropyNormsFileName);
      std::filesystem::remove(options.outputDir /
                              config.residualHistoryFileName);
    }
#if DGSEM_USE_MPI
    MPI_Barrier(mpi.communicator());
#endif

    std::shared_ptr<dgsem::HyperbolicBoundaryCondition2D> farfieldBoundary;
    if (options.farfieldBoundary == "legacy") {
      farfieldBoundary = std::make_shared<SubsonicFarfieldEulerBoundary2D>(
          freestreamPrimitive(config));
    } else {
      farfieldBoundary = std::make_shared<
          dgsem::SubsonicCharacteristicFarfieldEulerBoundary2D>(
          freestreamPrimitive(config));
    }

    auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
    boundary
        ->registerBoundary("cylinder",
                           std::make_shared<dgsem::SlipWallEulerBoundary2D>())
        .registerBoundary("farfield", farfieldBoundary);

    auto localMeshPtr = localMesh.meshPtr();
    dgsem::DGSpatialOperator2D spatial(reference, localMeshPtr, equation,
                                       surfaceFlux, boundary,
                                       volumeIntegral);
    dgsem::DGSolver2D solver(spatial,
                             std::make_shared<dgsem::RK4Integrator2D>());
    const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
        localMesh, reference, mpi.communicator());
    dgsem::LUSGSOptions2D lusgsOptions;
    lusgsOptions.cfl = options.lusgsInitialCfl;
    lusgsOptions.relaxation = options.lusgsRelaxation;
    lusgsOptions.stateIsAdmissible = [equation](const Eigen::VectorXd& value) {
      try {
        return equation->density(value) > 1.0e-12 &&
               equation->pressure(value) > 1.0e-12;
      } catch (const std::exception&) {
        return false;
      }
    };
    dgsem::LUSGSSteadySolver2D lusgsSolver(spatial, lusgsOptions);
    dgsem::Field2D state =
        spatial.sample([&](double, double) { return freeStream; });

    const Diagnostics initialDiagnostics =
        globalDiagnostics(computeDiagnostics(*equation, spatial, state),
                          mpi.communicator());

    double time = 0.0;
    int steps = 0;
    double minDt = std::numeric_limits<double>::infinity();
    double maxDt = 0.0;
    ResidualSummary residual;
    residual.initialDensityResidualL2 = globalDensityResidualL2(
        spatial, state, time, localMesh, mpi.communicator());
    residual.finalDensityResidualL2 = residual.initialDensityResidualL2;
    if (!std::isfinite(residual.initialDensityResidualL2) ||
        residual.initialDensityResidualL2 < 0.0) {
      throw std::runtime_error(
          "Subsonic cylinder annulus produced an invalid initial density "
          "residual.");
    }
    residual.densityResidualRatio =
        residual.initialDensityResidualL2 == 0.0 ? 0.0 : 1.0;
    std::vector<ResidualHistoryRow> residualHistory;
    if (mpi.isRoot()) {
      residualHistory.push_back(
          {steps, time, residual.finalDensityResidualL2,
           residual.densityResidualRatio,
           options.solverMode == "lusgs" ? options.lusgsInitialCfl
                                         : options.cfl,
           1.0, 0.0});
    }

    logger.root() << std::setprecision(16)
                  << config.runDescription << '\n'
                  << "  ranks              : " << mpi.size() << '\n'
                  << "  degree/geometry    : " << options.degree
                  << '/' << config.geometryType << '\n'
                  << "  elements nr/ntheta : " << options.radialElements
                  << "/" << options.angularElements << '\n';
    if (config.radialGrid == SubsonicCylinderRadialGrid::kTable37) {
      logger.root() << "  grid points        : " << options.angularElements
                    << 'x' << options.radialElements + 1 << '\n'
                    << "  Table 3.7 alpha    : " << kTable37RadialAlpha
                    << '\n'
                    << "  mesh outer radius  : "
                    << radialGridPoint(options.radialElements,
                                       options.radialElements, config)
                    << '\n';
    }
    logger.root() << "  global elements    : " << globalMesh->numElements()
                  << '\n'
                  << "  Mach/rho/p         : " << config.machInf << "/"
                  << config.densityInf << "/" << config.pressureInf << '\n'
                  << "  radii inner/outer  : " << config.cylinderRadius
                  << "/" << config.outerRadius << '\n'
                  << "  farfield boundary  : "
                  << options.farfieldBoundary << '\n'
                  << "  entropy norms      : "
                  << (config.writeEntropyNorms ? "enabled" : "disabled")
                  << '\n'
                  << "  surface flux       : " << surfaceFlux->name()
                  << '\n'
                  << "  volume integral    : " << volumeIntegral->name()
                  << '\n'
                  << "  metric scheme      : discrete_curl_form\n"
                  << "  metric identity max: " << metricIdentityResidual
                  << '\n'
                  << "  steady solver      : "
                  << (options.solverMode == "lusgs" ? lusgsSolver.name()
                                                    : "ExplicitPseudoTime2D")
                  << '\n'
                  << "  integrator         : "
                  << (options.solverMode == "lusgs"
                          ? "not used"
                          : solver.integrator().name())
                  << '\n';
    if (options.solverMode == "lusgs") {
      logger.root() << "  LU-SGS CFL ramp    : "
                    << options.lusgsInitialCfl << " -> "
                    << options.lusgsMaximumCfl << " over "
                    << options.lusgsRampSteps << " iterations\n"
                    << "  LU-SGS relaxation  : "
                    << options.lusgsRelaxation << '\n'
                    << "  LU-SGS adaptive CFL: "
                    << (options.lusgsAdaptiveCfl ? "enabled" : "disabled")
                    << '\n';
      if (options.lusgsAdaptiveCfl) {
        logger.root() << "  LU-SGS CFL floor   : "
                      << options.lusgsMinimumCfl << '\n'
                      << "  stagnation window  : "
                      << options.lusgsStagnationChecks
                      << " residual checks, required improvement "
                      << options.lusgsStagnationMinimumImprovement << '\n';
      }
    } else {
      logger.root() << "  explicit CFL       : " << options.cfl << '\n';
    }
    logger.root() << "  maximum pseudo-time: " << options.finalTime << '\n'
                  << "  max steps          : " << options.maximumSteps
                  << '\n'
                  << "  mode               : "
                  << (options.fixedTime ? "fixed_time" : "steady") << '\n'
                  << "  residual target    : "
                  << options.residualDropTolerance << '\n'
                  << "  residual interval  : "
                  << options.residualCheckInterval << '\n'
                  << "  initial rho res L2 : "
                  << residual.initialDensityResidualL2 << '\n';

    double activeCfl = options.solverMode == "lusgs"
                           ? options.lusgsInitialCfl
                           : options.cfl;
    double appliedRelaxation = 1.0;
    double maximumAbsoluteCorrection = 0.0;
    double lusgsCflCeiling = options.lusgsMaximumCfl;
    double lusgsWindowStartResidual = residual.initialDensityResidualL2;
    int lusgsChecksInWindow = 0;
    const auto start = std::chrono::steady_clock::now();
    while (time < options.finalTime && steps < options.maximumSteps &&
           (options.fixedTime ||
            residual.densityResidualRatio >
                options.residualDropTolerance)) {
      double dt = 0.0;
      appliedRelaxation = 1.0;
      maximumAbsoluteCorrection = 0.0;
      if (options.solverMode == "lusgs") {
        const double rampFraction = std::min(
            1.0, static_cast<double>(steps) /
                     static_cast<double>(options.lusgsRampSteps));
        const double scheduledCfl = options.lusgsInitialCfl * std::pow(
            options.lusgsMaximumCfl / options.lusgsInitialCfl,
            rampFraction);
        activeCfl = std::min(scheduledCfl, lusgsCflCeiling);
        lusgsSolver.setCfl(activeCfl);
        const dgsem::LUSGSIterationResult2D iteration =
            lusgsSolver.iterateWithMPIInterfaceFaces(
                state, time, localMesh, exchangeCache);
        dt = iteration.minimumLocalPseudoTimeStep;
        appliedRelaxation = iteration.appliedRelaxation;
        maximumAbsoluteCorrection = iteration.maximumAbsoluteCorrection;
      } else {
        activeCfl = options.cfl;
        const double estimatedDt =
            solver.estimateGlobalHyperbolicDt(state, options.cfl,
                                              mpi.communicator());
        if (!std::isfinite(estimatedDt) || estimatedDt <= 0.0) {
          throw std::runtime_error(
              "Subsonic cylinder annulus produced an invalid time step.");
        }
        dt = std::min(estimatedDt, options.finalTime - time);
        solver.advanceOneStepHyperbolicWithMPIInterfaceFaces(
            state, time, dt, localMesh, exchangeCache);
      }
      if (!std::isfinite(dt) || dt <= 0.0) {
        throw std::runtime_error(
            "Subsonic cylinder annulus produced an invalid pseudo-time "
            "step.");
      }
      time += std::min(dt, options.finalTime - time);
      ++steps;
      minDt = std::min(minDt, dt);
      maxDt = std::max(maxDt, dt);

      const bool checkResidual =
          steps % options.residualCheckInterval == 0 ||
          time >= options.finalTime || steps >= options.maximumSteps;
      if (checkResidual) {
        residual.finalDensityResidualL2 = globalDensityResidualL2(
            spatial, state, time, localMesh, mpi.communicator());
        if (!std::isfinite(residual.finalDensityResidualL2) ||
            residual.finalDensityResidualL2 < 0.0) {
          throw std::runtime_error(
              "Subsonic cylinder annulus produced an invalid density "
              "residual.");
        }
        residual.densityResidualRatio =
            residual.initialDensityResidualL2 == 0.0
                ? 0.0
                : residual.finalDensityResidualL2 /
                      residual.initialDensityResidualL2;
        if (mpi.isRoot()) {
          residualHistory.push_back(
              {steps, time, residual.finalDensityResidualL2,
               residual.densityResidualRatio, activeCfl,
               appliedRelaxation, maximumAbsoluteCorrection});
        }
        if (options.solverMode == "lusgs" && options.lusgsAdaptiveCfl) {
          if (steps < options.lusgsRampSteps) {
            lusgsWindowStartResidual = residual.finalDensityResidualL2;
            lusgsChecksInWindow = 0;
          } else {
            ++lusgsChecksInWindow;
          }
          if (steps >= options.lusgsRampSteps &&
              lusgsChecksInWindow >= options.lusgsStagnationChecks) {
            const double fractionalImprovement =
                (lusgsWindowStartResidual -
                 residual.finalDensityResidualL2) /
                lusgsWindowStartResidual;
            if (fractionalImprovement <
                    options.lusgsStagnationMinimumImprovement &&
                lusgsCflCeiling > options.lusgsMinimumCfl) {
              const double oldCflCeiling = lusgsCflCeiling;
              lusgsCflCeiling = std::max(
                  options.lusgsMinimumCfl,
                  0.5 * lusgsCflCeiling);
              logger.root() << "  LU-SGS adaptive CFL: residual improvement "
                            << fractionalImprovement << " over "
                            << lusgsChecksInWindow
                            << " checks; CFL ceiling " << oldCflCeiling
                            << " -> " << lusgsCflCeiling << '\n';
            }
            lusgsWindowStartResidual = residual.finalDensityResidualL2;
            lusgsChecksInWindow = 0;
          }
        }
      }

      if (options.progressInterval > 0 &&
          steps % options.progressInterval == 0) {
        const Diagnostics current =
            globalDiagnostics(computeDiagnostics(*equation, spatial, state),
                              mpi.communicator());
        logger.root() << "  step " << steps << ", t = " << time
                      << ", dt = " << dt
                      << ", CFL = " << activeCfl
                      << ", min rho/p = " << current.minDensity << "/"
                      << current.minPressure
                      << ", max Mach = " << current.maxMach
                      << ", rho residual ratio = "
                      << residual.densityResidualRatio;
        if (options.solverMode == "lusgs") {
          logger.root() << ", relaxation = " << appliedRelaxation
                        << ", max correction = "
                        << maximumAbsoluteCorrection;
        }
        logger.root() << '\n';
      }
    }
    const double wallSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    if (steps == 0) {
      minDt = 0.0;
    }
    residual.reachedTolerance =
        residual.densityResidualRatio <= options.residualDropTolerance;
    if (options.fixedTime && time >= options.finalTime) {
      residual.stopReason = "fixed_time";
    } else if (residual.reachedTolerance) {
      residual.stopReason = "density_residual_drop";
    } else if (steps >= options.maximumSteps) {
      residual.stopReason = "max_steps";
    } else {
      residual.stopReason = "max_time";
    }

    const Diagnostics finalDiagnostics =
        globalDiagnostics(computeDiagnostics(*equation, spatial, state),
                          mpi.communicator());
    EntropyNorms entropyNorms;
    if (config.writeEntropyNorms) {
      entropyNorms =
          computeEntropyNorms(*equation, spatial, localMesh, state,
                              options.radialElements,
                              options.angularElements, config,
                              mpi.communicator());
    }
    const int partitionedElements = static_cast<int>(dgsem::mpiAllReduceSum(
        static_cast<double>(localMesh.numLocalElements()),
        mpi.communicator()));

    dgsem::writeMPIEulerStateSolutionCsv2D(
        dgsem::mpiRankCsvPath(options.outputDir, config.outputBaseName,
                              "solution", mpi.rank()),
        *equation, spatial.mesh(), localMesh, state, time, mpi.rank());
    writeCylinderCpCsv(
        dgsem::mpiRankCsvPath(options.outputDir, config.outputBaseName,
                              "cylinder_cp", mpi.rank()),
        *equation, spatial, localMesh, state, time, mpi.rank(), config);

    if (mpi.isRoot()) {
      writeMetadata(
          options.outputDir / config.metadataFileName,
          mpi.size(), globalMesh->numElements(), partitionedElements, options,
          initialDiagnostics, finalDiagnostics, time, steps, minDt, maxDt,
          wallSeconds, metricIdentityResidual, residual, config);
      if (config.writeEntropyNorms) {
        writeEntropyNormsCsv(
            options.outputDir / config.entropyNormsFileName,
            entropyNorms, options, mpi.size(), time);
      }
      writeResidualHistoryCsv(
          options.outputDir / config.residualHistoryFileName,
          residualHistory);
    }

    logger.root() << std::setprecision(16)
                  << "  steps/final time   : " << steps << "/" << time
                  << '\n'
                  << "  dt range           : [" << minDt << ", " << maxDt
                  << "]\n"
                  << "  wall time (s)      : " << wallSeconds << '\n'
                  << "  mass change        : "
                  << (finalDiagnostics.mass - initialDiagnostics.mass)
                  << '\n'
                  << "  rho range          : ["
                  << finalDiagnostics.minDensity << ", "
                  << finalDiagnostics.maxDensity << "]\n"
                  << "  pressure range     : ["
                  << finalDiagnostics.minPressure << ", "
                  << finalDiagnostics.maxPressure << "]\n"
                  << "  max Mach           : " << finalDiagnostics.maxMach
                  << '\n'
                  << "  rho residual L2    : "
                  << residual.initialDensityResidualL2 << " -> "
                  << residual.finalDensityResidualL2 << '\n'
                  << "  residual ratio     : "
                  << residual.densityResidualRatio << '\n'
                  << "  stop reason        : " << residual.stopReason << '\n';
    if (config.writeEntropyNorms) {
      logger.root() << "  entropy cell L1/L2 : "
                    << entropyNorms.cellMeanL1 << "/"
                    << entropyNorms.cellRmsL2 << '\n'
                    << "  entropy area L1/L2 : "
                    << entropyNorms.areaMeanL1 << "/"
                    << entropyNorms.areaRmsL2 << '\n';
    }
    logger.root()
                  << "  output directory   : " << options.outputDir << '\n';

    const bool incompleteRun =
        options.fixedTime ? time < options.finalTime
                          : !residual.reachedTolerance;
    if (partitionedElements != globalMesh->numElements() ||
        finalDiagnostics.minDensity <= 0.0 ||
        finalDiagnostics.minPressure <= 0.0 ||
        incompleteRun) {
      logger.rootError()
          << "Subsonic cylinder annulus MPI run failed diagnostics.\n";
      return 1;
    }

    logger.root() << "  status             : passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Subsonic cylinder annulus MPI run failed: "
              << error.what() << '\n';
    return 1;
  }
}

}  // namespace dgsem_examples
