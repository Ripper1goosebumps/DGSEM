#include "tests/common/2d/test_utils_2d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace {

constexpr int kDegree = 3;
constexpr double kXMin = 0.0;
constexpr double kXMax = 2.0;
constexpr double kYMin = -1.0;
constexpr double kYMax = 2.0;
constexpr int kNumElementsX = 2;
constexpr int kNumElementsY = 1;
constexpr double kTolerance = 1.0e-12;

void testUnstructuredQuadTopologyBuilder(const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {1.0, 0.0}, {2.0, 0.0},
      {0.0, 1.0}, {1.0, 1.0}, {2.0, 1.0},
  };

  std::vector<dgsem::QuadElementNodes2D> elements;
  elements.push_back({0, 1, 4, 3});
  elements.push_back({5, 4, 1, 2});

  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 3, "inflow"},
      {0, 1, "bottom"},
      {1, 2, "bottom"},
      {2, 5, "right"},
      {5, 4, "top"},
      {3, 4, "top"},
  };

  const dgsem::MeshTopology2D topology =
      dgsem::UnstructuredQuadTopologyBuilder2D::build(points, elements, boundaryEdges,
                                                      reference.numFaceNodes());

  dgsem::test::require(topology.numElements == 2 && topology.numGlobalNodes == 6 &&
                           topology.numFaces == 7,
                       "Unstructured quad topology regression: basic counts changed.");
  const int inflowFace =
      topology.elementToFace(dgsem::OrthonormalLegendre2D::kLeftFace, 0);
  dgsem::test::require(topology.faceBoundaryNames[inflowFace] == "inflow",
                       "Unstructured quad topology regression: boundary name assignment changed.");

  const dgsem::MeshComputationCache2D cache =
      dgsem::buildMeshComputationCache2D(topology);
  dgsem::test::require(static_cast<int>(cache.interfaces.size()) == 1,
                       "Unstructured quad topology regression: interface count changed.");
  dgsem::test::require(static_cast<int>(cache.boundaryFaces.size()) == 6,
                       "Unstructured quad topology regression: boundary face count changed.");
  dgsem::test::require(cache.interfaces.front().primaryElement == 0 &&
                           cache.interfaces.front().secondaryElement == 1 &&
                           cache.interfaces.front().primaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kRightFace &&
                           cache.interfaces.front().secondaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kRightFace,
                       "Unstructured quad topology regression: interface connectivity changed.");
  dgsem::test::require(cache.interfaces.front().secondaryStartNode ==
                           reference.numFaceNodes() - 1 &&
                           cache.interfaces.front().secondaryNodeIncrement == -1,
                       "Unstructured quad topology regression: cache orientation changed.");

  const dgsem::UnstructuredQuadMesh2D mesh(points, elements, boundaryEdges, reference);
  dgsem::test::require(mesh.numElements() == 2 && mesh.numGlobalNodes() == 6 &&
                           mesh.numFaces() == 7,
                       "Unstructured quad mesh regression: basic mesh counts changed.");
  dgsem::test::require(mesh.faceBoundaryNames()[inflowFace] == "inflow",
                       "Unstructured quad mesh regression: boundary name lookup changed.");
  dgsem::test::require(mesh.jacobians().minCoeff() > 0.0,
                       "Unstructured quad mesh regression: Jacobian must stay positive.");

  double totalArea = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    totalArea +=
        (reference.weights().array() * mesh.jacobians().col(element).array()).sum();
  }
  dgsem::test::requireNear(totalArea, 2.0, 1.0e-12,
                           "Unstructured quad mesh regression: total area changed.");

  const dgsem::FaceGeometry2D sharedFace0 =
      mesh.faceGeometry(0, dgsem::OrthonormalLegendre2D::kRightFace);
  dgsem::test::requireNear(sharedFace0.x(0), 1.0, kTolerance,
                           "Unstructured quad mesh regression: shared face x changed.");
  dgsem::test::requireNear(sharedFace0.nx(0), 1.0, kTolerance,
                           "Unstructured quad mesh regression: primary shared normal changed.");
  dgsem::test::requireNear(sharedFace0.ny(0), 0.0, kTolerance,
                           "Unstructured quad mesh regression: primary shared normal y changed.");
  dgsem::test::requireNear(sharedFace0.sJ(0), 0.5, kTolerance,
                           "Unstructured quad mesh regression: primary face Jacobian changed.");

  const dgsem::FaceGeometry2D sharedFace1 =
      mesh.faceGeometry(1, dgsem::OrthonormalLegendre2D::kRightFace);
  dgsem::test::requireNear(sharedFace1.nx(0), -1.0, kTolerance,
                           "Unstructured quad mesh regression: secondary shared normal changed.");
  dgsem::test::requireNear(sharedFace1.ny(0), 0.0, kTolerance,
                           "Unstructured quad mesh regression: secondary shared normal y changed.");
  dgsem::test::requireNear(sharedFace1.sJ(0), 0.5, kTolerance,
                           "Unstructured quad mesh regression: secondary face Jacobian changed.");
}

void testPeriodicFacePairCache(const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<dgsem::MeshPoint2D> points = {
      {0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0},
  };
  const std::vector<dgsem::QuadElementNodes2D> elements = {
      {0, 1, 2, 3},
  };
  const std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges = {
      {0, 3, "periodic_x_minus"},
      {1, 2, "periodic_x_plus"},
      {0, 1, "bottom"},
      {3, 2, "top"},
  };

  dgsem::MeshTopology2D topology =
      dgsem::UnstructuredQuadTopologyBuilder2D::build(points, elements, boundaryEdges,
                                                      reference.numFaceNodes());
  dgsem::UnstructuredQuadTopologyBuilder2D::addPeriodicFacePairsByTranslation(
      topology, "periodic_x_minus", "periodic_x_plus", Eigen::Vector2d(1.0, 0.0));

  const dgsem::MeshComputationCache2D cache =
      dgsem::buildMeshComputationCache2D(topology);
  dgsem::test::require(static_cast<int>(topology.periodicFacePairs.size()) == 1,
                       "Periodic face pair regression: automatic pairing count changed.");
  dgsem::test::require(static_cast<int>(cache.interfaces.size()) == 1,
                       "Periodic face pair regression: paired faces should become an interface.");
  dgsem::test::require(static_cast<int>(cache.boundaryFaces.size()) == 2,
                       "Periodic face pair regression: paired faces should be removed from physical boundaries.");
  const dgsem::InterfaceCache2D& periodicInterface = cache.interfaces.front();
  dgsem::test::require(periodicInterface.periodic,
                       "Periodic face pair regression: interface should be marked periodic.");
  dgsem::test::require(periodicInterface.primaryElement == 0 &&
                           periodicInterface.secondaryElement == 0 &&
                           periodicInterface.primaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kLeftFace &&
                           periodicInterface.secondaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kRightFace,
                       "Periodic face pair regression: local face inference changed.");
  dgsem::test::require(periodicInterface.matchedSecondaryNode(0) == 0 &&
                           periodicInterface.matchedSecondaryNode(reference.numFaceNodes() - 1) ==
                               reference.numFaceNodes() - 1,
                           "Periodic face pair regression: node traversal changed.");
}

void testCurvilinearQuadMesh(const dgsem::OrthonormalLegendre2D& reference) {
  const double invSqrt2 = 1.0 / std::sqrt(2.0);
  dgsem::CurvilinearQuadMeshData2D data;
  data.cornerPoints = {
      {1.0, 0.0},
      {2.0, 0.0},
      {0.0, 2.0},
      {0.0, 1.0},
  };
  data.elements = {{0, 1, 2, 3}};
  data.boundaryEdges = {
      {0, 3, "cylinder"},
      {1, 2, "farfield"},
      {0, 1, "radial_0"},
      {3, 2, "radial_1"},
  };
  data.curvedFaces = {
      {0,
       dgsem::OrthonormalLegendre2D::kLeftFace,
       "cylinder",
       {{1.0, 0.0}, {invSqrt2, invSqrt2}, {0.0, 1.0}}},
      {0,
       dgsem::OrthonormalLegendre2D::kRightFace,
       "farfield",
       {{2.0, 0.0}, {2.0 * invSqrt2, 2.0 * invSqrt2}, {0.0, 2.0}}},
  };

  const dgsem::CurvilinearQuadMesh2D mesh(data, reference);
  dgsem::test::require(mesh.numElements() == 1 && mesh.numFaces() == 4,
                       "Curvilinear quad mesh regression: basic counts changed.");
  dgsem::test::require(mesh.jacobians().minCoeff() > 0.0,
                       "Curvilinear quad mesh regression: Jacobian must stay positive.");

  const dgsem::FaceGeometry2D cylinderFace =
      mesh.faceGeometry(0, dgsem::OrthonormalLegendre2D::kLeftFace);
  for (int node = 0; node < cylinderFace.x.size(); ++node) {
    const double radius =
        std::hypot(cylinderFace.x(node), cylinderFace.y(node));
    dgsem::test::require(radius > 0.95,
                         "Curvilinear quad mesh regression: curved wall collapsed toward chord.");
    const double normalDotRadius =
        cylinderFace.nx(node) * cylinderFace.x(node) +
        cylinderFace.ny(node) * cylinderFace.y(node);
    dgsem::test::require(normalDotRadius < -0.90,
                         "Curvilinear quad mesh regression: cylinder normal orientation changed.");
  }
}

void testHohqMeshReader(const dgsem::OrthonormalLegendre2D& reference) {
  const std::filesystem::path meshPath =
      std::filesystem::temp_directory_path() / "dgsem_hohq_reader_smoke.mesh";

  {
    std::ofstream out(meshPath);
    out << "ISM-V2\n";
    out << "4 4 1 2\n";
    out << "0.0 0.0 0.0\n";
    out << "1.0 0.0 0.0\n";
    out << "1.0 1.0 0.0\n";
    out << "0.0 1.0 0.0\n";
    out << "1 2 1 0 1 0\n";
    out << "2 3 1 0 2 0\n";
    out << "3 4 1 0 3 0\n";
    out << "1 4 1 0 4 0\n";
    out << "1 2 3 4\n";
    out << "0 0 0 1\n";
    out << "0.0 0.0 0.0\n";
    out << "-0.1 0.5 0.0\n";
    out << "0.0 1.0 0.0\n";
    out << "bottom right top wall\n";
  }

  const dgsem::CurvilinearQuadMeshData2D data =
      dgsem::readHohqMesh2D(meshPath);
  std::filesystem::remove(meshPath);

  dgsem::test::require(data.geometryDegree == 2,
                       "HOHQMesh reader regression: geometry degree changed.");
  dgsem::test::require(!data.topology.empty(),
                       "HOHQMesh reader regression: topology should come from surface table.");
  dgsem::test::require(static_cast<int>(data.cornerPoints.size()) == 4 &&
                           static_cast<int>(data.elements.size()) == 1 &&
                           static_cast<int>(data.boundaryEdges.size()) == 4 &&
                           static_cast<int>(data.curvedFaces.size()) == 1,
                       "HOHQMesh reader regression: basic mesh counts changed.");
  dgsem::test::require(data.curvedFaces.front().boundaryName == "wall",
                       "HOHQMesh reader regression: curved boundary label changed.");

  const dgsem::CurvilinearQuadMesh2D mesh(data, reference);
  dgsem::test::require(mesh.jacobians().minCoeff() > 0.0,
                       "HOHQMesh reader regression: imported curved mesh Jacobian changed.");
  const dgsem::FaceGeometry2D wallFace =
      mesh.faceGeometry(0, dgsem::OrthonormalLegendre2D::kLeftFace);
  dgsem::test::require(wallFace.x.minCoeff() < -1.0e-3,
                       "HOHQMesh reader regression: curved wall data was not used.");
  dgsem::test::require(mesh.faceBoundaryNames()[mesh.elementToFace()(
                           dgsem::OrthonormalLegendre2D::kLeftFace, 0)] == "wall",
                           "HOHQMesh reader regression: boundary name assignment changed.");
}

void testGeneratedHohqCylinderMeshReader() {
  const std::filesystem::path meshPath =
      std::filesystem::path(DGSEM_SOURCE_DIR) / "examples/2d/mesh/data" /
      "hohq_cylinder_quad.mesh";
  dgsem::test::require(std::filesystem::exists(meshPath),
                       "Generated HOHQMesh cylinder sample is missing.");

  const dgsem::CurvilinearQuadMeshData2D data =
      dgsem::readHohqMesh2D(meshPath);
  dgsem::test::require(data.geometryDegree == 4,
                       "Generated HOHQMesh cylinder: geometry degree changed.");
  dgsem::test::require(static_cast<int>(data.cornerPoints.size()) == 108 &&
                           static_cast<int>(data.elements.size()) == 88 &&
                           data.topology.numFaces == 196 &&
                           static_cast<int>(data.curvedFaces.size()) == 24,
                       "Generated HOHQMesh cylinder: mesh counts changed.");

  int cylinderCurvedFaces = 0;
  for (const dgsem::CurvedQuadFace2D& curvedFace : data.curvedFaces) {
    if (curvedFace.boundaryName == "cylinder") {
      ++cylinderCurvedFaces;
      for (const dgsem::MeshPoint2D& point : curvedFace.interpolationPoints) {
        dgsem::test::requireNear(std::hypot(point.x, point.y), 0.35, 1.0e-10,
                                 "Generated HOHQMesh cylinder: curved wall radius changed.");
      }
    }
  }
  dgsem::test::require(cylinderCurvedFaces == 24,
                       "Generated HOHQMesh cylinder: curved boundary labels changed.");

  const dgsem::OrthonormalLegendre2D reference(4);
  const dgsem::CurvilinearQuadMesh2D mesh(data, reference);
  dgsem::test::require(mesh.jacobians().minCoeff() > 1.0e-6,
                       "Generated HOHQMesh cylinder: imported Jacobian is too small.");

  bool sawCylinderBoundary = false;
  for (const std::string& boundaryName : mesh.faceBoundaryNames()) {
    sawCylinderBoundary = sawCylinderBoundary || boundaryName == "cylinder";
  }
  dgsem::test::require(sawCylinderBoundary,
                       "Generated HOHQMesh cylinder: cylinder boundary name missing.");
}

void testHohqMeshReaderBuildsSurfaceTopology() {
  const std::filesystem::path meshPath =
      std::filesystem::temp_directory_path() /
      "dgsem_hohq_surface_topology.mesh";

  {
    std::ofstream out(meshPath);
    out << "ISM-V2\n";
    out << "6 7 2 1\n";
    out << "0.0 0.0 0.0\n";
    out << "1.0 0.0 0.0\n";
    out << "2.0 0.0 0.0\n";
    out << "0.0 1.0 0.0\n";
    out << "1.0 1.0 0.0\n";
    out << "2.0 1.0 0.0\n";
    out << "1 2 1 0 1 0\n";
    out << "2 5 1 2 2 4\n";
    out << "4 5 1 0 3 0\n";
    out << "1 4 1 0 4 0\n";
    out << "2 3 2 0 1 0\n";
    out << "3 6 2 0 2 0\n";
    out << "5 6 2 0 3 0\n";
    out << "1 2 5 4\n";
    out << "0 0 0 0\n";
    out << "bottom --- top left\n";
    out << "2 3 6 5\n";
    out << "0 0 0 0\n";
    out << "bottom right top ---\n";
  }

  const dgsem::CurvilinearQuadMeshData2D data =
      dgsem::readHohqMesh2D(meshPath);
  std::filesystem::remove(meshPath);

  dgsem::test::require(data.topology.numFaces == 7,
                       "HOHQMesh reader regression: surface topology face count changed.");
  const int leftRightFace = data.topology.elementToFace(
      dgsem::OrthonormalLegendre2D::kRightFace, 0);
  const int rightLeftFace = data.topology.elementToFace(
      dgsem::OrthonormalLegendre2D::kLeftFace, 1);
  dgsem::test::require(leftRightFace == rightLeftFace,
                       "HOHQMesh reader regression: surface table interface was not shared.");
  dgsem::test::require(data.topology.faceToElement(0, leftRightFace) == 0 &&
                           data.topology.faceToElement(1, leftRightFace) == 1,
                       "HOHQMesh reader regression: surface table interface elements changed.");

  const dgsem::OrthonormalLegendre2D reference(kDegree);
  const dgsem::CurvilinearQuadMesh2D mesh(data, reference);
  dgsem::test::require(mesh.numElements() == 2 && mesh.numFaces() == 7 &&
                           mesh.jacobians().minCoeff() > 0.0,
                       "HOHQMesh reader regression: surface topology mesh construction failed.");
}

void testHohqMeshReaderRejectsBadSurfaceOrientation() {
  const std::filesystem::path meshPath =
      std::filesystem::temp_directory_path() /
      "dgsem_hohq_bad_surface_orientation.mesh";

  {
    std::ofstream out(meshPath);
    out << "ISM-V2\n";
    out << "6 7 2 1\n";
    out << "0.0 0.0 0.0\n";
    out << "1.0 0.0 0.0\n";
    out << "2.0 0.0 0.0\n";
    out << "0.0 1.0 0.0\n";
    out << "1.0 1.0 0.0\n";
    out << "2.0 1.0 0.0\n";
    out << "1 2 1 0 1 0\n";
    out << "2 5 1 2 2 -4\n";
    out << "4 5 1 0 3 0\n";
    out << "1 4 1 0 4 0\n";
    out << "2 3 2 0 1 0\n";
    out << "3 6 2 0 2 0\n";
    out << "5 6 2 0 3 0\n";
    out << "1 2 5 4\n";
    out << "0 0 0 0\n";
    out << "bottom --- top left\n";
    out << "2 3 6 5\n";
    out << "0 0 0 0\n";
    out << "bottom right top ---\n";
  }

  bool rejected = false;
  try {
    (void)dgsem::readHohqMesh2D(meshPath);
  } catch (const std::exception&) {
    rejected = true;
  }
  std::filesystem::remove(meshPath);

  dgsem::test::require(
      rejected,
      "HOHQMesh reader regression: bad surface orientation should be rejected.");
}

}  // namespace

int main() {
  dgsem::OrthonormalLegendre2D reference(kDegree);
  const dgsem::MeshTopology2D topology = dgsem::CartesianQuadMeshGenerator2D::buildTopology(
      kXMin, kXMax, kYMin, kYMax, kNumElementsX, kNumElementsY, reference.numFaceNodes());
  dgsem::CartesianQuadMesh2D mesh(kXMin, kXMax, kYMin, kYMax, kNumElementsX, kNumElementsY,
                                  reference);

  dgsem::test::require(!topology.empty(),
                       "Mesh2D sanity regression: generated topology should not be empty.");
  dgsem::test::require(mesh.numElements() == 2 && mesh.numGlobalNodes() == 6 &&
                           mesh.numFaces() == 7,
                       "Mesh2D sanity regression: basic topology counts changed unexpectedly.");

  dgsem::test::require(
      (mesh.elementToNode().col(0).array() == Eigen::Vector4i(0, 1, 4, 3).array()).all(),
      "Mesh2D sanity regression: representative element-to-node mapping changed.");
  dgsem::test::require(
      (mesh.faceToElement().col(1).array() == Eigen::Vector2i(0, 1).array()).all(),
      "Mesh2D sanity regression: representative internal face connectivity changed.");

  const int leftBoundaryFace =
      mesh.elementToFace()(dgsem::OrthonormalLegendre2D::kLeftFace, 0);
  dgsem::test::require(mesh.faceBoundaryNames()[leftBoundaryFace] == "left",
                       "Mesh2D sanity regression: boundary name changed unexpectedly.");

  const dgsem::MeshComputationCache2D cache =
      dgsem::buildMeshComputationCache2D(mesh.topology());
  dgsem::test::require(static_cast<int>(cache.interfaces.size()) == 1,
                       "Mesh2D sanity regression: structured 2x1 mesh should have one interface.");
  dgsem::test::require(static_cast<int>(cache.boundaryFaces.size()) == 6,
                       "Mesh2D sanity regression: structured 2x1 mesh should have six boundary faces.");

  const dgsem::InterfaceCache2D& interfaceCache = cache.interfaces.front();
  dgsem::test::require(interfaceCache.primaryElement == 0 &&
                           interfaceCache.secondaryElement == 1 &&
                           interfaceCache.primaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kRightFace &&
                           interfaceCache.secondaryLocalFace ==
                               dgsem::OrthonormalLegendre2D::kLeftFace,
                       "Mesh2D sanity regression: representative interface cache changed.");
  dgsem::test::require(interfaceCache.matchedSecondaryNode(0) == 0 &&
                           interfaceCache.matchedSecondaryNode(mesh.numFaceNodes() - 1) ==
                               mesh.numFaceNodes() - 1,
                       "Mesh2D sanity regression: representative interface node matching changed.");

  const double minJacobian = mesh.jacobians().minCoeff();
  dgsem::test::require(minJacobian > 0.0,
                       "Mesh2D sanity regression: Jacobian must remain positive.");

  double totalArea = 0.0;
  for (int element = 0; element < mesh.numElements(); ++element) {
    totalArea +=
        (reference.weights().array() * mesh.jacobians().col(element).array()).sum();
  }
  std::cout << "mesh2d total area = " << totalArea
            << ", min Jacobian = " << minJacobian << "\n";
  dgsem::test::requireNear(totalArea, (kXMax - kXMin) * (kYMax - kYMin), 1.0e-12,
                           "Mesh2D sanity regression: total area changed unexpectedly.");

  const dgsem::FaceGeometry2D rightFace =
      mesh.faceGeometry(0, dgsem::OrthonormalLegendre2D::kRightFace);
  dgsem::test::require(static_cast<int>(rightFace.x.size()) == mesh.numFaceNodes(),
                       "Mesh2D sanity regression: face geometry size mismatch.");
  dgsem::test::requireNear(rightFace.x(0), 1.0, kTolerance,
                           "Mesh2D sanity regression: representative face x-coordinate changed.");
  dgsem::test::requireNear(rightFace.nx(0), 1.0, kTolerance,
                           "Mesh2D sanity regression: representative face normal x changed.");
  dgsem::test::requireNear(rightFace.ny(0), 0.0, kTolerance,
                           "Mesh2D sanity regression: representative face normal y changed.");
  dgsem::test::requireNear(rightFace.sJ(0), 1.5, kTolerance,
                           "Mesh2D sanity regression: representative face Jacobian changed.");

  testUnstructuredQuadTopologyBuilder(reference);
  testPeriodicFacePairCache(reference);
  testCurvilinearQuadMesh(reference);
  testHohqMeshReader(reference);
  testGeneratedHohqCylinderMeshReader();
  testHohqMeshReaderBuildsSurfaceTopology();
  testHohqMeshReaderRejectsBadSurfaceOrientation();

  return 0;
}
