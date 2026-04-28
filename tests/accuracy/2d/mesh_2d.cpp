#include "tests/common/2d/test_utils_2d.hpp"

#include <iostream>

namespace {

constexpr int kDegree = 3;
constexpr double kXMin = 0.0;
constexpr double kXMax = 2.0;
constexpr double kYMin = -1.0;
constexpr double kYMax = 2.0;
constexpr int kNumElementsX = 2;
constexpr int kNumElementsY = 1;
constexpr double kTolerance = 1.0e-12;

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

  dgsem::test::require(mesh.faceNeighbors()(dgsem::OrthonormalLegendre2D::kRightFace, 0) == 1,
                       "Mesh2D sanity regression: representative neighbor lookup changed.");
  dgsem::test::require(
      mesh.faceNeighborFaces()(dgsem::OrthonormalLegendre2D::kRightFace, 0) ==
          dgsem::OrthonormalLegendre2D::kLeftFace,
      "Mesh2D sanity regression: representative neighbor-face lookup changed.");
  dgsem::test::require(
      mesh.boundaryTags()(dgsem::OrthonormalLegendre2D::kLeftFace, 0) ==
              dgsem::Mesh2D::kLeftBoundary &&
          mesh.boundaryTags()(dgsem::OrthonormalLegendre2D::kRightFace, 0) ==
              dgsem::Mesh2D::kInteriorBoundary,
      "Mesh2D sanity regression: boundary tags changed unexpectedly.");

  dgsem::test::require(
      mesh.faceNodeOrientations()(dgsem::OrthonormalLegendre2D::kRightFace, 0) == 1,
      "Mesh2D sanity regression: interior face orientation changed unexpectedly.");
  dgsem::test::require(
      !mesh.faceNodesAreReversed(0, dgsem::OrthonormalLegendre2D::kRightFace),
      "Mesh2D sanity regression: structured internal face should not require reversal.");
  dgsem::test::require(
      mesh.faceNodeMatching(0, dgsem::OrthonormalLegendre2D::kRightFace, 0) == 0 &&
          mesh.faceNodeMatching(0, dgsem::OrthonormalLegendre2D::kRightFace,
                                mesh.numFaceNodes() - 1) == mesh.numFaceNodes() - 1,
      "Mesh2D sanity regression: representative face-node matching changed.");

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

  return 0;
}
