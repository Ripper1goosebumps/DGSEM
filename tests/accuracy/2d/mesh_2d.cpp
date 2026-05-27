#include "tests/common/2d/test_utils_2d.hpp"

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

  return 0;
}
