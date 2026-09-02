#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kPrandtl = 1.0;
constexpr double kDynamicViscosity = 0.01;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kDefaultEndTime = 1.0;
constexpr double kDefaultCfl = 0.5;
constexpr double kDefaultCflParabolic = 1.0;
constexpr int kDefaultDegree = 3;
const std::vector<int> kDefaultMeshSizes = {10, 20, 40, 80, 160, 320, 640, 1280};

constexpr double kDensityAmplitude = 0.25;
constexpr double kVelocityAmplitude = 0.25;
constexpr double kTemperatureAmplitude = 0.1;
constexpr double kOmega = 2.0 * kPi;
constexpr double kWaveNumberX = 2.0 * kPi;
constexpr double kWaveNumberY = 2.0 * kPi;

struct ScalarDerivatives {
  double value = 0.0;
  double t = 0.0;
  double x = 0.0;
  double y = 0.0;
  double xx = 0.0;
  double xy = 0.0;
  double yy = 0.0;
};

struct ManufacturedDerivatives {
  ScalarDerivatives density;
  ScalarDerivatives velocityX;
  ScalarDerivatives velocityY;
  ScalarDerivatives temperature;
  double pressure = 0.0;
  double pressureT = 0.0;
  double pressureX = 0.0;
  double pressureY = 0.0;
  double totalEnergy = 0.0;
  double totalEnergyT = 0.0;
  double totalEnergyX = 0.0;
  double totalEnergyY = 0.0;
};

struct ErrorSummary {
  double densityL2 = 0.0;
  double velocityXL2 = 0.0;
  double velocityYL2 = 0.0;
  double temperatureL2 = 0.0;
  double densityLinf = 0.0;
  double velocityXLinf = 0.0;
  double velocityYLinf = 0.0;
  double temperatureLinf = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  int numRanks = 0;
  double meshSize = 0.0;
  ErrorSummary errors;
  ErrorSummary observedOrders;
  double expectedOrder = 0.0;
  int numSteps = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
};

struct StateHealth {
  double minDensity = std::numeric_limits<double>::infinity();
  double minPressure = std::numeric_limits<double>::infinity();
};

struct RunConfig {
  int degree = kDefaultDegree;
  double tEnd = kDefaultEndTime;
  double cfl = kDefaultCfl;
  double cflParabolic = kDefaultCflParabolic;
  std::vector<int> meshSizes = kDefaultMeshSizes;
};

struct EdgeKey {
  int first = -1;
  int second = -1;

  bool operator==(const EdgeKey& other) const noexcept {
    return first == other.first && second == other.second;
  }
};

struct EdgeKeyHash {
  std::size_t operator()(const EdgeKey& key) const noexcept {
    const std::size_t h1 = std::hash<int>{}(key.first);
    const std::size_t h2 = std::hash<int>{}(key.second);
    return h1 ^ (h2 + 0x9e3779b9u + (h1 << 6) + (h1 >> 2));
  }
};

struct LocalNodeMap {
  std::unordered_map<int, int> globalToLocal;
  std::vector<dgsem::MeshPoint2D> points;
  std::vector<int> localToGlobalNode;
};

struct LocalFaceDescriptor {
  int globalFace = -1;
  int localElement = -1;
  int localFaceInElement = -1;
  int neighborGlobalElement = -1;
  int neighborLocalFaceInElement = -1;
  int neighborRank = -1;
  bool periodic = false;
  Eigen::Vector2d ownedToNeighborTranslation = Eigen::Vector2d::Zero();
  std::string boundaryName;
  int startLocalNode = -1;
  int endLocalNode = -1;
};

bool startsWith(const std::string& value, const std::string& prefix) {
  return value.rfind(prefix, 0) == 0;
}

std::vector<int> parseMeshSizes(const std::string& value) {
  std::vector<int> meshSizes;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      continue;
    }
    const int meshSize = std::stoi(token);
    if (meshSize <= 0) {
      throw std::invalid_argument("Mesh sizes must be positive.");
    }
    meshSizes.push_back(meshSize);
  }
  if (meshSizes.empty()) {
    throw std::invalid_argument("At least one mesh size is required.");
  }
  return meshSizes;
}

RunConfig parseRunConfig(int argc, char** argv) {
  RunConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (startsWith(argument, "--degree=")) {
      config.degree = std::stoi(argument.substr(std::string("--degree=").size()));
    } else if (startsWith(argument, "--t-end=")) {
      config.tEnd = std::stod(argument.substr(std::string("--t-end=").size()));
    } else if (startsWith(argument, "--cfl=")) {
      config.cfl = std::stod(argument.substr(std::string("--cfl=").size()));
    } else if (startsWith(argument, "--cfl-parabolic=")) {
      config.cflParabolic =
          std::stod(argument.substr(std::string("--cfl-parabolic=").size()));
    } else if (startsWith(argument, "--meshes=")) {
      config.meshSizes =
          parseMeshSizes(argument.substr(std::string("--meshes=").size()));
    } else {
      throw std::invalid_argument("Unknown argument: " + argument);
    }
  }

  if (config.degree < 0) {
    throw std::invalid_argument("Degree must be non-negative.");
  }
  if (config.tEnd < 0.0) {
    throw std::invalid_argument("Final time must be non-negative.");
  }
  if (config.cfl <= 0.0 || config.cflParabolic <= 0.0) {
    throw std::invalid_argument("CFL values must be positive.");
  }
  return config;
}

StateHealth globalStateHealth(const dgsem::Field2D& state,
                              double gamma, MPI_Comm communicator) {
  StateHealth local;
  for (int element = 0; element < state.numElements(); ++element) {
    for (int node = 0; node < state.numNodesPerElement(); ++node) {
      const double density =
          state.var(dgsem::EulerEquation2D::kDensityIndex)(node, element);
      const double momentumX =
          state.var(dgsem::EulerEquation2D::kMomentumXIndex)(node, element);
      const double momentumY =
          state.var(dgsem::EulerEquation2D::kMomentumYIndex)(node, element);
      const double totalEnergy =
          state.var(dgsem::EulerEquation2D::kEnergyIndex)(node, element);

      local.minDensity = std::min(local.minDensity, density);
      double pressure = -std::numeric_limits<double>::infinity();
      if (density > 0.0) {
        const double kineticEnergy =
            0.5 * (momentumX * momentumX + momentumY * momentumY) / density;
        pressure = (gamma - 1.0) * (totalEnergy - kineticEnergy);
      }
      local.minPressure = std::min(local.minPressure, pressure);
    }
  }

  StateHealth global;
  global.minDensity = dgsem::mpiAllReduceMin(local.minDensity, communicator);
  global.minPressure = dgsem::mpiAllReduceMin(local.minPressure, communicator);
  return global;
}

bool isGloballyPositive(const dgsem::Field2D& state, double gamma,
                        MPI_Comm communicator) {
  const StateHealth health = globalStateHealth(state, gamma, communicator);
  return health.minDensity > 0.0 && health.minPressure > 0.0;
}

int globalElementIndex(int i, int j, int numElementsX) {
  return j * numElementsX + i;
}

int globalNodeIndex(int i, int j, int numElementsX) {
  return j * (numElementsX + 1) + i;
}

int verticalFaceIndex(int i, int j, int numElementsX) {
  return j * (numElementsX + 1) + i;
}

int horizontalFaceIndex(int i, int j, int numElementsX,
                        int numElementsY) {
  const int numVerticalFaces = (numElementsX + 1) * numElementsY;
  return numVerticalFaces + j * numElementsX + i;
}

EdgeKey makeEdgeKey(int a, int b) {
  return {std::min(a, b), std::max(a, b)};
}

std::string mpiBoundaryName(int rank, bool periodic) {
  return std::string(periodic ? "mpi_periodic_rank_" : "mpi_rank_") +
         std::to_string(rank);
}

int localNodeForGlobal(int globalNode, int numElementsX, int numElementsY,
                       LocalNodeMap& nodeMap) {
  const auto existing = nodeMap.globalToLocal.find(globalNode);
  if (existing != nodeMap.globalToLocal.end()) {
    return existing->second;
  }

  const int numNodesX = numElementsX + 1;
  const int i = globalNode % numNodesX;
  const int j = globalNode / numNodesX;
  if (i < 0 || i > numElementsX || j < 0 || j > numElementsY) {
    throw std::out_of_range("Local Cartesian MMS mesh found an invalid node.");
  }

  const double x = kXLeft + (kXRight - kXLeft) *
                              static_cast<double>(i) /
                              static_cast<double>(numElementsX);
  const double y = kYBottom + (kYTop - kYBottom) *
                                 static_cast<double>(j) /
                                 static_cast<double>(numElementsY);
  const int localNode = static_cast<int>(nodeMap.points.size());
  nodeMap.points.push_back({x, y});
  nodeMap.localToGlobalNode.push_back(globalNode);
  nodeMap.globalToLocal.emplace(globalNode, localNode);
  return localNode;
}

bool hasBoundaryName(const dgsem::MeshTopology2D& topology,
                     const std::string& name) {
  return std::find(topology.faceBoundaryNames.begin(),
                   topology.faceBoundaryNames.end(),
                   name) != topology.faceBoundaryNames.end();
}

void addLocalPeriodicPairsByName(dgsem::MeshTopology2D& topology,
                                 const std::string& primaryBoundary,
                                 const std::string& secondaryBoundary,
                                 const Eigen::Vector2d& translation) {
  if (hasBoundaryName(topology, primaryBoundary) &&
      hasBoundaryName(topology, secondaryBoundary)) {
    dgsem::UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
        topology, primaryBoundary, secondaryBoundary, translation);
  }
}

void mapLocalFaceToGlobal(
    const std::array<int, 4>& localNodes, int localFace, int globalFace,
    std::unordered_map<EdgeKey, int, EdgeKeyHash>& globalFaceByLocalEdge) {
  int first = -1;
  int second = -1;
  switch (localFace) {
    case dgsem::OrthonormalLegendre2D::kLeftFace:
      first = localNodes[0];
      second = localNodes[3];
      break;
    case dgsem::OrthonormalLegendre2D::kRightFace:
      first = localNodes[1];
      second = localNodes[2];
      break;
    case dgsem::OrthonormalLegendre2D::kBottomFace:
      first = localNodes[0];
      second = localNodes[1];
      break;
    case dgsem::OrthonormalLegendre2D::kTopFace:
      first = localNodes[3];
      second = localNodes[2];
      break;
    default:
      throw std::out_of_range("Unknown local face in local Cartesian MMS mesh.");
  }
  globalFaceByLocalEdge.emplace(makeEdgeKey(first, second), globalFace);
}

void addBoundaryOrMPIInterface(
    const dgsem::StaticElementPartition2D& partition,
    const std::array<int, 4>& localNodes, int localElement,
    int localFace, int globalFace, int neighborElement,
    int neighborLocalFace, bool periodic,
    const Eigen::Vector2d& translation, const std::string& localPeriodicName,
    std::vector<dgsem::QuadBoundaryEdge2D>& boundaryEdges,
    std::vector<LocalFaceDescriptor>& mpiFaces) {
  int first = -1;
  int second = -1;
  switch (localFace) {
    case dgsem::OrthonormalLegendre2D::kLeftFace:
      first = localNodes[0];
      second = localNodes[3];
      break;
    case dgsem::OrthonormalLegendre2D::kRightFace:
      first = localNodes[1];
      second = localNodes[2];
      break;
    case dgsem::OrthonormalLegendre2D::kBottomFace:
      first = localNodes[0];
      second = localNodes[1];
      break;
    case dgsem::OrthonormalLegendre2D::kTopFace:
      first = localNodes[3];
      second = localNodes[2];
      break;
    default:
      throw std::out_of_range("Unknown local face in local Cartesian MMS mesh.");
  }

  if (partition.ownsGlobalElement(neighborElement)) {
    if (periodic) {
      boundaryEdges.push_back({first, second, localPeriodicName});
    }
    return;
  }

  const int neighborRank = partition.ownerOf(neighborElement);
  const std::string boundaryName = mpiBoundaryName(neighborRank, periodic);
  boundaryEdges.push_back({first, second, boundaryName});

  LocalFaceDescriptor descriptor;
  descriptor.globalFace = globalFace;
  descriptor.localElement = localElement;
  descriptor.localFaceInElement = localFace;
  descriptor.neighborGlobalElement = neighborElement;
  descriptor.neighborLocalFaceInElement = neighborLocalFace;
  descriptor.neighborRank = neighborRank;
  descriptor.periodic = periodic;
  descriptor.ownedToNeighborTranslation = translation;
  descriptor.boundaryName = boundaryName;
  descriptor.startLocalNode = first;
  descriptor.endLocalNode = second;
  mpiFaces.push_back(std::move(descriptor));
}

std::vector<int> localToGlobalFaces(
    const dgsem::MeshTopology2D& localTopology,
    const std::unordered_map<EdgeKey, int, EdgeKeyHash>& globalFaceByLocalEdge) {
  std::vector<int> result(localTopology.numFaces, -1);
  for (int localFace = 0; localFace < localTopology.numFaces; ++localFace) {
    const int first = localTopology.faceToNode(0, localFace);
    const int second = localTopology.faceToNode(1, localFace);
    const auto mapped =
        globalFaceByLocalEdge.find(makeEdgeKey(first, second));
    if (mapped == globalFaceByLocalEdge.end()) {
      throw std::runtime_error("Local Cartesian MMS face mapping is incomplete.");
    }
    result[localFace] = mapped->second;
  }
  return result;
}

std::unordered_map<int, int> globalToLocalFaceMap(
    const std::vector<int>& localToGlobalFace) {
  std::unordered_map<int, int> result;
  result.reserve(localToGlobalFace.size());
  for (int localFace = 0; localFace < static_cast<int>(localToGlobalFace.size());
       ++localFace) {
    result.emplace(localToGlobalFace[localFace], localFace);
  }
  return result;
}

std::vector<dgsem::StaticMeshMPIInterfaceFace2D> finalizeMPIInterfaceFaces(
    const std::vector<LocalFaceDescriptor>& descriptors,
    const std::unordered_map<int, int>& localFaceByGlobalFace) {
  std::vector<dgsem::StaticMeshMPIInterfaceFace2D> mpiFaces;
  mpiFaces.reserve(descriptors.size());
  for (const LocalFaceDescriptor& descriptor : descriptors) {
    const auto localFace = localFaceByGlobalFace.find(descriptor.globalFace);
    if (localFace == localFaceByGlobalFace.end()) {
      throw std::runtime_error("Local Cartesian MMS MPI face was not found.");
    }

    dgsem::StaticMeshMPIInterfaceFace2D face;
    face.localFace = localFace->second;
    face.globalFace = descriptor.globalFace;
    face.localElement = descriptor.localElement;
    face.localFaceInElement = descriptor.localFaceInElement;
    face.neighborRank = descriptor.neighborRank;
    face.neighborGlobalElement = descriptor.neighborGlobalElement;
    face.neighborLocalFaceInElement = descriptor.neighborLocalFaceInElement;
    face.neighborStartNode = 0;
    face.neighborNodeIncrement = 1;
    face.periodic = descriptor.periodic;
    face.ownedToNeighborTranslation = descriptor.ownedToNeighborTranslation;
    face.boundaryName = descriptor.boundaryName;
    mpiFaces.push_back(std::move(face));
  }
  return mpiFaces;
}

dgsem::StaticLocalMesh2D buildLocalPeriodicCartesianMesh(
    int numElementsX, int numElementsY,
    const dgsem::OrthonormalLegendre2D& reference,
    const dgsem::StaticElementPartition2D& partition) {
  LocalNodeMap nodeMap;
  std::vector<int> localToGlobalElement;
  std::vector<dgsem::QuadElementNodes2D> localElements;
  std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges;
  std::vector<LocalFaceDescriptor> mpiFaceDescriptors;
  std::unordered_map<EdgeKey, int, EdgeKeyHash> globalFaceByLocalEdge;

  localToGlobalElement.reserve(partition.localNumElements());
  localElements.reserve(partition.localNumElements());
  nodeMap.points.reserve(4 * partition.localNumElements());

  for (int globalElement = partition.localBegin();
       globalElement < partition.localEnd(); ++globalElement) {
    const int localElement = static_cast<int>(localToGlobalElement.size());
    const int elementI = globalElement % numElementsX;
    const int elementJ = globalElement / numElementsX;
    if (elementJ < 0 || elementJ >= numElementsY) {
      throw std::out_of_range("Local Cartesian MMS element is out of range.");
    }

    std::array<int, 4> localNodes{};
    localNodes[0] = localNodeForGlobal(
        globalNodeIndex(elementI, elementJ, numElementsX),
        numElementsX, numElementsY, nodeMap);
    localNodes[1] = localNodeForGlobal(
        globalNodeIndex(elementI + 1, elementJ, numElementsX),
        numElementsX, numElementsY, nodeMap);
    localNodes[2] = localNodeForGlobal(
        globalNodeIndex(elementI + 1, elementJ + 1, numElementsX),
        numElementsX, numElementsY, nodeMap);
    localNodes[3] = localNodeForGlobal(
        globalNodeIndex(elementI, elementJ + 1, numElementsX),
        numElementsX, numElementsY, nodeMap);

    localToGlobalElement.push_back(globalElement);
    localElements.push_back(localNodes);

    const int leftNeighborI = (elementI > 0) ? elementI - 1 : numElementsX - 1;
    const int rightNeighborI = (elementI + 1 < numElementsX) ? elementI + 1 : 0;
    const int bottomNeighborJ = (elementJ > 0) ? elementJ - 1 : numElementsY - 1;
    const int topNeighborJ = (elementJ + 1 < numElementsY) ? elementJ + 1 : 0;

    const int leftFace = verticalFaceIndex(elementI, elementJ, numElementsX);
    const int rightFace = verticalFaceIndex(elementI + 1, elementJ, numElementsX);
    const int bottomFace =
        horizontalFaceIndex(elementI, elementJ, numElementsX, numElementsY);
    const int topFace =
        horizontalFaceIndex(elementI, elementJ + 1, numElementsX, numElementsY);

    mapLocalFaceToGlobal(localNodes, dgsem::OrthonormalLegendre2D::kLeftFace,
                         leftFace, globalFaceByLocalEdge);
    mapLocalFaceToGlobal(localNodes, dgsem::OrthonormalLegendre2D::kRightFace,
                         rightFace, globalFaceByLocalEdge);
    mapLocalFaceToGlobal(localNodes, dgsem::OrthonormalLegendre2D::kBottomFace,
                         bottomFace, globalFaceByLocalEdge);
    mapLocalFaceToGlobal(localNodes, dgsem::OrthonormalLegendre2D::kTopFace,
                         topFace, globalFaceByLocalEdge);

    addBoundaryOrMPIInterface(
        partition, localNodes, localElement,
        dgsem::OrthonormalLegendre2D::kLeftFace, leftFace,
        globalElementIndex(leftNeighborI, elementJ, numElementsX),
        dgsem::OrthonormalLegendre2D::kRightFace, elementI == 0,
        Eigen::Vector2d(kXRight - kXLeft, 0.0), "periodic_x_minus",
        boundaryEdges, mpiFaceDescriptors);
    addBoundaryOrMPIInterface(
        partition, localNodes, localElement,
        dgsem::OrthonormalLegendre2D::kRightFace, rightFace,
        globalElementIndex(rightNeighborI, elementJ, numElementsX),
        dgsem::OrthonormalLegendre2D::kLeftFace,
        elementI + 1 == numElementsX,
        Eigen::Vector2d(kXLeft - kXRight, 0.0), "periodic_x_plus",
        boundaryEdges, mpiFaceDescriptors);
    addBoundaryOrMPIInterface(
        partition, localNodes, localElement,
        dgsem::OrthonormalLegendre2D::kBottomFace, bottomFace,
        globalElementIndex(elementI, bottomNeighborJ, numElementsX),
        dgsem::OrthonormalLegendre2D::kTopFace, elementJ == 0,
        Eigen::Vector2d(0.0, kYTop - kYBottom), "periodic_y_minus",
        boundaryEdges, mpiFaceDescriptors);
    addBoundaryOrMPIInterface(
        partition, localNodes, localElement,
        dgsem::OrthonormalLegendre2D::kTopFace, topFace,
        globalElementIndex(elementI, topNeighborJ, numElementsX),
        dgsem::OrthonormalLegendre2D::kBottomFace,
        elementJ + 1 == numElementsY,
        Eigen::Vector2d(0.0, kYBottom - kYTop), "periodic_y_plus",
        boundaryEdges, mpiFaceDescriptors);
  }

  if (localToGlobalElement.empty()) {
    return dgsem::StaticLocalMesh2D(
        partition, nullptr, std::move(localToGlobalElement), {}, {}, {});
  }

  dgsem::MeshTopology2D localTopology =
      dgsem::UnstructuredQuadTopologyBuilder2D::build(
          nodeMap.points, localElements, boundaryEdges,
          reference.numFaceNodes());
  addLocalPeriodicPairsByName(localTopology, "periodic_x_minus",
                              "periodic_x_plus",
                              Eigen::Vector2d(kXRight - kXLeft, 0.0));
  addLocalPeriodicPairsByName(localTopology, "periodic_y_minus",
                              "periodic_y_plus",
                              Eigen::Vector2d(0.0, kYTop - kYBottom));

  std::vector<int> localFaces =
      localToGlobalFaces(localTopology, globalFaceByLocalEdge);
  const std::unordered_map<int, int> localFaceByGlobalFace =
      globalToLocalFaceMap(localFaces);
  std::vector<dgsem::StaticMeshMPIInterfaceFace2D> mpiFaces =
      finalizeMPIInterfaceFaces(mpiFaceDescriptors, localFaceByGlobalFace);

  auto mesh = std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      std::move(localTopology), reference);
  return dgsem::StaticLocalMesh2D(
      partition, std::move(mesh), std::move(localToGlobalElement),
      std::move(nodeMap.localToGlobalNode), std::move(localFaces),
      std::move(mpiFaces));
}

ScalarDerivatives sinWaveDerivatives(double amplitude, double phase) {
  const double sinPhase = std::sin(phase);
  const double cosPhase = std::cos(phase);

  ScalarDerivatives derivatives;
  derivatives.value = 1.0 + amplitude * sinPhase;
  derivatives.t = amplitude * kOmega * cosPhase;
  derivatives.x = -amplitude * kWaveNumberX * cosPhase;
  derivatives.y = -amplitude * kWaveNumberY * cosPhase;
  derivatives.xx = -amplitude * kWaveNumberX * kWaveNumberX * sinPhase;
  derivatives.xy = -amplitude * kWaveNumberX * kWaveNumberY * sinPhase;
  derivatives.yy = -amplitude * kWaveNumberY * kWaveNumberY * sinPhase;
  return derivatives;
}

ScalarDerivatives cosWaveDerivatives(double amplitude, double phase) {
  const double sinPhase = std::sin(phase);
  const double cosPhase = std::cos(phase);

  ScalarDerivatives derivatives;
  derivatives.value = 1.0 + amplitude * cosPhase;
  derivatives.t = -amplitude * kOmega * sinPhase;
  derivatives.x = amplitude * kWaveNumberX * sinPhase;
  derivatives.y = amplitude * kWaveNumberY * sinPhase;
  derivatives.xx = -amplitude * kWaveNumberX * kWaveNumberX * cosPhase;
  derivatives.xy = -amplitude * kWaveNumberX * kWaveNumberY * cosPhase;
  derivatives.yy = -amplitude * kWaveNumberY * kWaveNumberY * cosPhase;
  return derivatives;
}

ManufacturedDerivatives manufacturedDerivatives(double x, double y,
                                                double timeValue) {
  const double phase = kOmega * timeValue - kWaveNumberX * x - kWaveNumberY * y;

  ManufacturedDerivatives exact;
  exact.density = sinWaveDerivatives(kDensityAmplitude, phase);
  exact.velocityX = cosWaveDerivatives(kVelocityAmplitude, phase);
  exact.velocityY = cosWaveDerivatives(kVelocityAmplitude, phase);
  exact.temperature = sinWaveDerivatives(kTemperatureAmplitude, phase);

  const double rho = exact.density.value;
  const double u = exact.velocityX.value;
  const double v = exact.velocityY.value;
  const double temperature = exact.temperature.value;
  const double velocitySquared = u * u + v * v;

  exact.pressure = rho * temperature;
  exact.pressureT = exact.density.t * temperature + rho * exact.temperature.t;
  exact.pressureX = exact.density.x * temperature + rho * exact.temperature.x;
  exact.pressureY = exact.density.y * temperature + rho * exact.temperature.y;

  const double inverseGammaMinusOne = 1.0 / (kGamma - 1.0);
  exact.totalEnergy =
      exact.pressure * inverseGammaMinusOne + 0.5 * rho * velocitySquared;
  exact.totalEnergyT =
      exact.pressureT * inverseGammaMinusOne +
      0.5 * (exact.density.t * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.t + v * exact.velocityY.t));
  exact.totalEnergyX =
      exact.pressureX * inverseGammaMinusOne +
      0.5 * (exact.density.x * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.x + v * exact.velocityY.x));
  exact.totalEnergyY =
      exact.pressureY * inverseGammaMinusOne +
      0.5 * (exact.density.y * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.y + v * exact.velocityY.y));

  return exact;
}

Eigen::Vector4d exactConservative(const dgsem::EulerEquation2D& equation,
                                  double x, double y, double timeValue) {
  const ManufacturedDerivatives exact =
      manufacturedDerivatives(x, y, timeValue);
  return equation.primitiveToConservative(exact.density.value,
                                          exact.velocityX.value,
                                          exact.velocityY.value,
                                          exact.pressure);
}

Eigen::Vector4d manufacturedSource(
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion, double x,
    double y, double timeValue) {
  const ManufacturedDerivatives exact =
      manufacturedDerivatives(x, y, timeValue);

  const double rho = exact.density.value;
  const double u = exact.velocityX.value;
  const double v = exact.velocityY.value;
  const double totalEnergy = exact.totalEnergy;
  const double pressure = exact.pressure;
  const double totalEnthalpyTimesDensity = totalEnergy + pressure;

  Eigen::Vector4d timeDerivative = Eigen::Vector4d::Zero();
  timeDerivative(dgsem::EulerEquation2D::kDensityIndex) = exact.density.t;
  timeDerivative(dgsem::EulerEquation2D::kMomentumXIndex) =
      exact.density.t * u + rho * exact.velocityX.t;
  timeDerivative(dgsem::EulerEquation2D::kMomentumYIndex) =
      exact.density.t * v + rho * exact.velocityY.t;
  timeDerivative(dgsem::EulerEquation2D::kEnergyIndex) = exact.totalEnergyT;

  Eigen::Vector4d inviscidDivergence = Eigen::Vector4d::Zero();
  inviscidDivergence(dgsem::EulerEquation2D::kDensityIndex) =
      exact.density.x * u + rho * exact.velocityX.x +
      exact.density.y * v + rho * exact.velocityY.y;
  inviscidDivergence(dgsem::EulerEquation2D::kMomentumXIndex) =
      exact.density.x * u * u + 2.0 * rho * u * exact.velocityX.x +
      exact.pressureX + exact.density.y * u * v +
      rho * exact.velocityX.y * v + rho * u * exact.velocityY.y;
  inviscidDivergence(dgsem::EulerEquation2D::kMomentumYIndex) =
      exact.density.x * u * v + rho * exact.velocityX.x * v +
      rho * u * exact.velocityY.x + exact.density.y * v * v +
      2.0 * rho * v * exact.velocityY.y + exact.pressureY;
  inviscidDivergence(dgsem::EulerEquation2D::kEnergyIndex) =
      (exact.totalEnergyX + exact.pressureX) * u +
      totalEnthalpyTimesDensity * exact.velocityX.x +
      (exact.totalEnergyY + exact.pressureY) * v +
      totalEnthalpyTimesDensity * exact.velocityY.y;

  const double mu = diffusion.dynamicViscosity();
  const double kappa = diffusion.thermalConductivity();
  const double tau11 =
      mu * (4.0 * exact.velocityX.x - 2.0 * exact.velocityY.y) / 3.0;
  const double tau22 =
      mu * (4.0 * exact.velocityY.y - 2.0 * exact.velocityX.x) / 3.0;
  const double tau12 = mu * (exact.velocityX.y + exact.velocityY.x);
  const double tau11X =
      mu * (4.0 * exact.velocityX.xx - 2.0 * exact.velocityY.xy) / 3.0;
  const double tau12X = mu * (exact.velocityX.xy + exact.velocityY.xx);
  const double tau12Y = mu * (exact.velocityX.yy + exact.velocityY.xy);
  const double tau22Y =
      mu * (4.0 * exact.velocityY.yy - 2.0 * exact.velocityX.xy) / 3.0;

  Eigen::Vector4d viscousDivergence = Eigen::Vector4d::Zero();
  viscousDivergence(dgsem::EulerEquation2D::kMomentumXIndex) =
      tau11X + tau12Y;
  viscousDivergence(dgsem::EulerEquation2D::kMomentumYIndex) =
      tau12X + tau22Y;
  viscousDivergence(dgsem::EulerEquation2D::kEnergyIndex) =
      exact.velocityX.x * tau11 + u * tau11X +
      exact.velocityY.x * tau12 + v * tau12X +
      kappa * exact.temperature.xx + exact.velocityX.y * tau12 +
      u * tau12Y + exact.velocityY.y * tau22 + v * tau22Y +
      kappa * exact.temperature.yy;

  return timeDerivative + inviscidDivergence - viscousDivergence;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void addSourceField(const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                    dgsem::Field2D& rhs, double timeValue) {
  const auto& diffusion =
      dynamic_cast<const dgsem::CompressibleNavierStokesDiffusion2D&>(
          spatial.diffusion());

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d nodalSource =
          manufacturedSource(diffusion, spatial.physicalNodesX()(node, element),
                             spatial.physicalNodesY()(node, element),
                             timeValue);
      for (int variable = 0; variable < spatial.numVariables(); ++variable) {
        rhs.var(variable)(node, element) += nodalSource(variable);
      }
    }
  }
}

dgsem::Field2D computeRhsWithSourceAndMPIInterfaceFaces(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state, double timeValue,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache) {
  dgsem::Field2D rhs = spatial.computeRHSWithMPIInterfaceFaces(
      state, timeValue, localMesh, exchangeCache);
  addSourceField(spatial, rhs, timeValue);
  return rhs;
}

bool tryRk4StepWithSourceAndMPIInterfaceFaces(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    dgsem::Field2D& state, double timeValue, double dt,
    const dgsem::StaticLocalMesh2D& localMesh,
    const dgsem::MPIInterfaceExchangeCache2D& exchangeCache,
    MPI_Comm communicator) {
  const dgsem::Field2D k1 = computeRhsWithSourceAndMPIInterfaceFaces(
      spatial, state, timeValue, localMesh, exchangeCache);
  const dgsem::Field2D u1 = state + 0.5 * dt * k1;
  if (!isGloballyPositive(u1, kGamma, communicator)) {
    return false;
  }
  const dgsem::Field2D k2 = computeRhsWithSourceAndMPIInterfaceFaces(
      spatial, u1, timeValue + 0.5 * dt, localMesh, exchangeCache);
  const dgsem::Field2D u2 = state + 0.5 * dt * k2;
  if (!isGloballyPositive(u2, kGamma, communicator)) {
    return false;
  }
  const dgsem::Field2D k3 = computeRhsWithSourceAndMPIInterfaceFaces(
      spatial, u2, timeValue + 0.5 * dt, localMesh, exchangeCache);
  const dgsem::Field2D u3 = state + dt * k3;
  if (!isGloballyPositive(u3, kGamma, communicator)) {
    return false;
  }
  const dgsem::Field2D k4 = computeRhsWithSourceAndMPIInterfaceFaces(
      spatial, u3, timeValue + dt, localMesh, exchangeCache);

  const dgsem::Field2D candidate =
      state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  if (!isGloballyPositive(candidate, kGamma, communicator)) {
    return false;
  }

  state = candidate;
  return true;
}

dgsem::Field2D solveWithSourceAndMPIInterfaceFaces(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& initialState, double t0, double tEnd, double cfl,
    double cflParabolic, const dgsem::StaticLocalMesh2D& localMesh,
    MPI_Comm communicator, ConvergenceRow& row) {
  dgsem::Field2D state = initialState;
  double timeValue = t0;
  const dgsem::MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);

  while (timeValue < tEnd) {
    const double dtEstimate =
        spatial.estimateGlobalHyperbolicParabolicDt(state, cfl, cflParabolic,
                                                    communicator);
    double dt = std::min(dtEstimate, tEnd - timeValue);
    int positivityRetries = 0;
    while (!tryRk4StepWithSourceAndMPIInterfaceFaces(
        spatial, state, timeValue, dt, localMesh, exchangeCache,
        communicator)) {
      dt *= 0.5;
      ++positivityRetries;
      if (positivityRetries > 20 || dt <= 1.0e-14) {
        const StateHealth health =
            globalStateHealth(state, kGamma, communicator);
        std::ostringstream message;
        message << "Navier-Stokes MMS MPI BR2 positivity retry failed at t="
                << timeValue << ", dt=" << dt
                << ", min_density=" << health.minDensity
                << ", min_pressure=" << health.minPressure << ".";
        throw std::runtime_error(message.str());
      }
    }
    timeValue += dt;
    row.numSteps += 1;
    row.minDt = std::min(row.minDt, dt);
    row.maxDt = std::max(row.maxDt, dt);
  }

  return state;
}

ErrorSummary computeGlobalErrors(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& numerical, double timeValue,
    MPI_Comm communicator) {
  double densityL2Squared = 0.0;
  double velocityXL2Squared = 0.0;
  double velocityYL2Squared = 0.0;
  double temperatureL2Squared = 0.0;
  double densityLinf = 0.0;
  double velocityXLinf = 0.0;
  double velocityYLinf = 0.0;
  double temperatureLinf = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double numericalDensity = primitive(0);
      const double numericalVelocityX = primitive(1);
      const double numericalVelocityY = primitive(2);
      const double numericalTemperature = primitive(3) / primitive(0);
      const ManufacturedDerivatives exact = manufacturedDerivatives(
          spatial.physicalNodesX()(node, element),
          spatial.physicalNodesY()(node, element), timeValue);

      const double densityError = numericalDensity - exact.density.value;
      const double velocityXError =
          numericalVelocityX - exact.velocityX.value;
      const double velocityYError =
          numericalVelocityY - exact.velocityY.value;
      const double temperatureError =
          numericalTemperature - exact.temperature.value;
      const double weight = spatial.reference().weights()(node) *
                            spatial.mesh().jacobians()(node, element);

      densityL2Squared += weight * densityError * densityError;
      velocityXL2Squared += weight * velocityXError * velocityXError;
      velocityYL2Squared += weight * velocityYError * velocityYError;
      temperatureL2Squared += weight * temperatureError * temperatureError;
      densityLinf = std::max(densityLinf, std::abs(densityError));
      velocityXLinf = std::max(velocityXLinf, std::abs(velocityXError));
      velocityYLinf = std::max(velocityYLinf, std::abs(velocityYError));
      temperatureLinf = std::max(temperatureLinf, std::abs(temperatureError));
    }
  }

  ErrorSummary errors;
  errors.densityL2 =
      std::sqrt(dgsem::mpiAllReduceSum(densityL2Squared, communicator));
  errors.velocityXL2 =
      std::sqrt(dgsem::mpiAllReduceSum(velocityXL2Squared, communicator));
  errors.velocityYL2 =
      std::sqrt(dgsem::mpiAllReduceSum(velocityYL2Squared, communicator));
  errors.temperatureL2 =
      std::sqrt(dgsem::mpiAllReduceSum(temperatureL2Squared, communicator));
  errors.densityLinf = dgsem::mpiAllReduceMax(densityLinf, communicator);
  errors.velocityXLinf = dgsem::mpiAllReduceMax(velocityXLinf, communicator);
  errors.velocityYLinf = dgsem::mpiAllReduceMax(velocityYLinf, communicator);
  errors.temperatureLinf =
      dgsem::mpiAllReduceMax(temperatureLinf, communicator);
  return errors;
}

double observedOrder(double coarseError, double fineError, double ratio) {
  return std::log(coarseError / fineError) / std::log(ratio);
}

ErrorSummary observedOrders(const ErrorSummary& coarse,
                            const ErrorSummary& fine, double ratio) {
  ErrorSummary orders;
  orders.densityL2 = observedOrder(coarse.densityL2, fine.densityL2, ratio);
  orders.velocityXL2 =
      observedOrder(coarse.velocityXL2, fine.velocityXL2, ratio);
  orders.velocityYL2 =
      observedOrder(coarse.velocityYL2, fine.velocityYL2, ratio);
  orders.temperatureL2 =
      observedOrder(coarse.temperatureL2, fine.temperatureL2, ratio);
  orders.densityLinf =
      observedOrder(coarse.densityLinf, fine.densityLinf, ratio);
  orders.velocityXLinf =
      observedOrder(coarse.velocityXLinf, fine.velocityXLinf, ratio);
  orders.velocityYLinf =
      observedOrder(coarse.velocityYLinf, fine.velocityYLinf, ratio);
  orders.temperatureLinf =
      observedOrder(coarse.temperatureLinf, fine.temperatureLinf, ratio);
  return orders;
}

ErrorSummary runCase(const RunConfig& config, int numElementsPerDirection,
                     const dgsem::MPIEnvironment& mpi,
                     ConvergenceRow& row) {
  const int numGlobalElements =
      numElementsPerDirection * numElementsPerDirection;
  if (mpi.size() > numGlobalElements) {
    throw std::invalid_argument(
        "Navier-Stokes MMS MPI convergence requires no more ranks than "
        "global elements.");
  }

  const dgsem::OrthonormalLegendre2D reference(config.degree);
  const dgsem::StaticElementPartition2D partition(
      numGlobalElements, mpi.rank(), mpi.size());
  const dgsem::StaticLocalMesh2D localMesh =
      buildLocalPeriodicCartesianMesh(numElementsPerDirection,
                                      numElementsPerDirection, reference,
                                      partition);
  if (!localMesh.hasMesh()) {
    throw std::runtime_error(
        "Navier-Stokes MMS MPI convergence produced an empty local mesh.");
  }

  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeIntegral = std::make_shared<dgsem::StandardVolumeIntegral2D>();
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);

  const std::shared_ptr<dgsem::Mesh2D> mesh = localMesh.meshPtr();
  dgsem::DGSpatialOperator2D hyperbolic(reference, mesh, equation, surfaceFlux,
                                        boundary, volumeIntegral);
  auto parabolic =
      std::make_shared<dgsem::BR2ParabolicOperator2D>(reference, mesh,
                                                      diffusion);
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return exactConservative(*equation, x, y, 0.0);
  });
  const dgsem::Field2D numerical = solveWithSourceAndMPIInterfaceFaces(
      spatial, initialState, 0.0, config.tEnd, config.cfl,
      config.cflParabolic, localMesh, mpi.communicator(), row);

  const double partitionedElements = dgsem::mpiAllReduceSum(
      static_cast<double>(localMesh.numLocalElements()), mpi.communicator());
  if (static_cast<int>(partitionedElements) != numGlobalElements) {
    throw std::runtime_error(
        "Navier-Stokes MMS MPI partition does not cover the global mesh.");
  }

  return computeGlobalErrors(*equation, spatial, numerical, config.tEnd,
                             mpi.communicator());
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open MPI Navier-Stokes MMS CSV: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_ranks,mesh_size,"
         "num_steps,min_dt,max_dt,density_l2_error,velocity_x_l2_error,"
         "velocity_y_l2_error,temperature_l2_error,density_linf_error,"
         "velocity_x_linf_error,velocity_y_linf_error,temperature_linf_error,"
         "density_l2_order,velocity_x_l2_order,velocity_y_l2_order,"
         "temperature_l2_order,density_linf_order,velocity_x_linf_order,"
         "velocity_y_linf_order,temperature_linf_order,expected_order\n";
  out << std::setprecision(16);

  const auto writeMaybeNan = [&](double value) {
    if (std::isnan(value)) {
      out << "nan";
    } else {
      out << value;
    }
  };

  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.numRanks << ',' << row.meshSize << ','
        << row.numSteps << ',' << row.minDt << ',' << row.maxDt << ','
        << row.errors.densityL2 << ',' << row.errors.velocityXL2 << ','
        << row.errors.velocityYL2 << ',' << row.errors.temperatureL2 << ','
        << row.errors.densityLinf << ',' << row.errors.velocityXLinf << ','
        << row.errors.velocityYLinf << ',' << row.errors.temperatureLinf
        << ',';
    writeMaybeNan(row.observedOrders.densityL2);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityXL2);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityYL2);
    out << ',';
    writeMaybeNan(row.observedOrders.temperatureL2);
    out << ',';
    writeMaybeNan(row.observedOrders.densityLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityXLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityYLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.temperatureLinf);
    out << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);
  const RunConfig config = parseRunConfig(argc, argv);
  std::vector<ConvergenceRow> rows;
  ErrorSummary previousErrors;
  int previousMeshSize = 0;

  if (mpi.isRoot()) {
    std::cout << "DGSEM 2D Navier-Stokes MMS MPI convergence study\n";
    std::cout << "Manufactured primitive variables:\n";
    std::cout << "  rho = 1 + 0.25 sin(w t - kx x - ky y)\n";
    std::cout << "  u   = 1 + 0.25 cos(w t - kx x - ky y)\n";
    std::cout << "  v   = 1 + 0.25 cos(w t - kx x - ky y)\n";
    std::cout << "  T   = 1 + 0.10 sin(w t - kx x - ky y)\n";
    std::cout << "w = kx = ky = 2 pi, p = rho T\n";
    std::cout << "Surface flux : Rusanov\n";
    std::cout << "Volume       : StandardVolumeIntegral2D\n";
    std::cout << "Parabolic    : BR2\n";
    std::cout << "Boundary     : periodic in x and y\n";
    std::cout << "MPI ranks    : " << mpi.size() << '\n';
    std::cout << "mu = " << kDynamicViscosity << ", Pr = " << kPrandtl
              << ", gamma = " << kGamma << "\n";
    std::cout << "N = " << config.degree << ", tEnd = " << config.tEnd
              << ", CFL = " << config.cfl
              << ", CFL_parabolic = " << config.cflParabolic << "\n";
    std::cout << "Expected smooth order: " << (config.degree + 1)
              << std::endl;
  }

  for (int meshSize : config.meshSizes) {
    ConvergenceRow row;
    row.degree = config.degree;
    row.numElementsX = meshSize;
    row.numElementsY = meshSize;
    row.numRanks = mpi.size();
    row.meshSize = (kXRight - kXLeft) / static_cast<double>(meshSize);
    row.expectedOrder = static_cast<double>(config.degree + 1);

    if (mpi.isRoot()) {
      std::cout << "Starting Kx = " << meshSize << ", Ky = " << meshSize
                << std::endl;
    }

    row.errors = runCase(config, meshSize, mpi, row);
    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) / static_cast<double>(previousMeshSize);
      row.observedOrders =
          observedOrders(previousErrors, row.errors, refinementRatio);
    } else {
      row.observedOrders.densityL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityXL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityYL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.temperatureL2 =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.densityLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityXLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityYLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.temperatureLinf =
          std::numeric_limits<double>::quiet_NaN();
    }

    if (mpi.isRoot()) {
      std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
                << ", steps = " << row.numSteps << ", dt[min,max] = ["
                << row.minDt << ", " << row.maxDt << "]\n";
      std::cout << "  L2: rho = " << row.errors.densityL2
                << ", u = " << row.errors.velocityXL2
                << ", v = " << row.errors.velocityYL2
                << ", T = " << row.errors.temperatureL2;
      if (!std::isnan(row.observedOrders.densityL2)) {
        std::cout << "\n  order(L2): rho = " << row.observedOrders.densityL2
                  << ", u = " << row.observedOrders.velocityXL2
                  << ", v = " << row.observedOrders.velocityYL2
                  << ", T = " << row.observedOrders.temperatureL2;
      }
      std::cout << std::endl;
    }

    previousErrors = row.errors;
    previousMeshSize = meshSize;
    rows.push_back(row);
  }

  if (mpi.isRoot()) {
    const std::filesystem::path outputDir =
        "docs/results/2d/navier_stokes/mms_convergence_mpi";
    std::filesystem::create_directories(outputDir);
    const std::filesystem::path csvPath =
        outputDir / ("dgsem2d_navier_stokes_mms_convergence_mpi_N" +
                     std::to_string(config.degree) + "_ranks" +
                     std::to_string(mpi.size()) + ".csv");
    writeCsv(csvPath, rows);

    std::ofstream readme(outputDir / "README.md");
    readme << "# 2D Navier-Stokes MMS MPI convergence\n\n"
           << "Manufactured primitive variables: "
              "`rho = 1 + 0.25 sin(phi)`, `u = 1 + 0.25 cos(phi)`, "
              "`v = 1 + 0.25 cos(phi)`, `T = 1 + 0.10 sin(phi)`, where "
              "`phi = 2 pi t - 2 pi x - 2 pi y`. The equation of state is "
              "`p = rho T`, with `mu = 0.01` and `Pr = 1`.\n\n"
           << "The MPI executable uses `StandardVolumeIntegral2D`, BR2 "
              "viscous terms, Rusanov surface fluxes, and global CFL "
              "time-step reduction across ranks.\n";

    std::cout << "CSV: " << csvPath << std::endl;
  }

  return 0;
}
