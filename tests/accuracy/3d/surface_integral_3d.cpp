#include "tests/common/test_utils_3d.hpp"

#include "dgsem/boundaries/hyperbolic_boundary_3d.hpp"
#include "dgsem/cartesian_hex_mesh_3d.hpp"
#include "dgsem/equations/equation_3d.hpp"
#include "dgsem/equations/euler_3d.hpp"
#include "dgsem/field_3d.hpp"
#include "dgsem/fluxes/hyperbolic_numerical_flux_3d.hpp"
#include "dgsem/mesh_cache_3d.hpp"
#include "dgsem/operators/surface_integral_3d.hpp"
#include "dgsem/operators/volume_integral_3d.hpp"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

class CopyBoundary3D final : public dgsem::HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "CopyBoundary3D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation3D&) const override {}

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation3D&,
      const dgsem::HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    dgsem::test::require(faceGeometry.localFace >= 0 &&
                             faceGeometry.localFace < 6,
                         "Boundary received an invalid local face.");
    dgsem::test::require(faceGeometry.localNode >= 0,
                         "Boundary received an invalid local node.");
    dgsem::test::require(faceGeometry.coordinate.allFinite() &&
                             faceGeometry.outwardNormal.allFinite() &&
                             faceGeometry.surfaceJacobian > 0.0,
                         "Boundary received invalid face geometry.");
    ++calls[static_cast<std::size_t>(faceGeometry.localFace)];
    lastTime = time;
    return interiorState;
  }

  mutable std::array<int, 6> calls{};
  mutable double lastTime = 0.0;
};

class UnitFluxBoundary3D final
    : public dgsem::HyperbolicBoundaryCondition3D {
 public:
  std::string name() const override { return "UnitFluxBoundary3D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation3D&) const override {}

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation3D&,
      const dgsem::HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd& interiorState, double) const override {
    return interiorState;
  }

  Eigen::VectorXd numericalFlux(
      const dgsem::HyperbolicEquation3D& equation,
      const dgsem::HyperbolicNumericalFlux3D&,
      const dgsem::HyperbolicFaceGeometry3D&,
      const Eigen::VectorXd&, double) const override {
    return Eigen::VectorXd::Ones(equation.numVars());
  }
};

class GeometryOverrideMesh3D final : public dgsem::Mesh3D {
 public:
  explicit GeometryOverrideMesh3D(const dgsem::Mesh3D& base)
      : base_(base),
        faceNodeX_(base.faceNodeX()),
        faceNodeY_(base.faceNodeY()),
        faceNodeZ_(base.faceNodeZ()),
        faceNormalsX_(base.faceNormalsX()),
        faceNormalsY_(base.faceNormalsY()),
        faceNormalsZ_(base.faceNormalsZ()),
        faceJacobians_(base.faceJacobians()),
        faceScaledNormalsX_(base.faceScaledNormalsX()),
        faceScaledNormalsY_(base.faceScaledNormalsY()),
        faceScaledNormalsZ_(base.faceScaledNormalsZ()) {}

  int numElements() const noexcept override { return base_.numElements(); }
  int numGlobalNodes() const noexcept override {
    return base_.numGlobalNodes();
  }
  int numFaces() const noexcept override { return base_.numFaces(); }
  int numNodesPerElement() const noexcept override {
    return base_.numNodesPerElement();
  }
  int numFaceNodes() const noexcept override {
    return base_.numFaceNodes();
  }
  int numFacesPerElement() const noexcept override {
    return base_.numFacesPerElement();
  }
  const dgsem::MeshTopology3D& topology() const noexcept override {
    return base_.topology();
  }

#define DGSEM_FORWARD_MATRIX(method)                 \
  const Eigen::MatrixXd& method() const noexcept override { \
    return base_.method();                           \
  }
  DGSEM_FORWARD_MATRIX(x)
  DGSEM_FORWARD_MATRIX(y)
  DGSEM_FORWARD_MATRIX(z)
  DGSEM_FORWARD_MATRIX(xr)
  DGSEM_FORWARD_MATRIX(xs)
  DGSEM_FORWARD_MATRIX(xt)
  DGSEM_FORWARD_MATRIX(yr)
  DGSEM_FORWARD_MATRIX(ys)
  DGSEM_FORWARD_MATRIX(yt)
  DGSEM_FORWARD_MATRIX(zr)
  DGSEM_FORWARD_MATRIX(zs)
  DGSEM_FORWARD_MATRIX(zt)
  DGSEM_FORWARD_MATRIX(jacobians)
  DGSEM_FORWARD_MATRIX(rx)
  DGSEM_FORWARD_MATRIX(sx)
  DGSEM_FORWARD_MATRIX(tx)
  DGSEM_FORWARD_MATRIX(ry)
  DGSEM_FORWARD_MATRIX(sy)
  DGSEM_FORWARD_MATRIX(ty)
  DGSEM_FORWARD_MATRIX(rz)
  DGSEM_FORWARD_MATRIX(sz)
  DGSEM_FORWARD_MATRIX(tz)
  DGSEM_FORWARD_MATRIX(ja1x)
  DGSEM_FORWARD_MATRIX(ja1y)
  DGSEM_FORWARD_MATRIX(ja1z)
  DGSEM_FORWARD_MATRIX(ja2x)
  DGSEM_FORWARD_MATRIX(ja2y)
  DGSEM_FORWARD_MATRIX(ja2z)
  DGSEM_FORWARD_MATRIX(ja3x)
  DGSEM_FORWARD_MATRIX(ja3y)
  DGSEM_FORWARD_MATRIX(ja3z)
#undef DGSEM_FORWARD_MATRIX

  const Eigen::MatrixXd& faceNodeX() const noexcept override {
    return faceNodeX_;
  }
  const Eigen::MatrixXd& faceNodeY() const noexcept override {
    return faceNodeY_;
  }
  const Eigen::MatrixXd& faceNodeZ() const noexcept override {
    return faceNodeZ_;
  }
  const Eigen::MatrixXd& faceNormalsX() const noexcept override {
    return faceNormalsX_;
  }
  const Eigen::MatrixXd& faceNormalsY() const noexcept override {
    return faceNormalsY_;
  }
  const Eigen::MatrixXd& faceNormalsZ() const noexcept override {
    return faceNormalsZ_;
  }
  const Eigen::MatrixXd& faceJacobians() const noexcept override {
    return faceJacobians_;
  }
  const Eigen::MatrixXd& faceScaledNormalsX() const noexcept override {
    return faceScaledNormalsX_;
  }
  const Eigen::MatrixXd& faceScaledNormalsY() const noexcept override {
    return faceScaledNormalsY_;
  }
  const Eigen::MatrixXd& faceScaledNormalsZ() const noexcept override {
    return faceScaledNormalsZ_;
  }

  dgsem::FaceGeometry3D faceGeometry(int element,
                                     int localFace) const override {
    dgsem::FaceGeometry3D geometry;
    const int firstRow = localFace * numFaceNodes();
    geometry.x = faceNodeX_.block(firstRow, element, numFaceNodes(), 1);
    geometry.y = faceNodeY_.block(firstRow, element, numFaceNodes(), 1);
    geometry.z = faceNodeZ_.block(firstRow, element, numFaceNodes(), 1);
    geometry.nx = faceNormalsX_.block(firstRow, element, numFaceNodes(), 1);
    geometry.ny = faceNormalsY_.block(firstRow, element, numFaceNodes(), 1);
    geometry.nz = faceNormalsZ_.block(firstRow, element, numFaceNodes(), 1);
    geometry.sJ = faceJacobians_.block(firstRow, element, numFaceNodes(), 1);
    geometry.scaledNormalX = faceScaledNormalsX_.block(
        firstRow, element, numFaceNodes(), 1);
    geometry.scaledNormalY = faceScaledNormalsY_.block(
        firstRow, element, numFaceNodes(), 1);
    geometry.scaledNormalZ = faceScaledNormalsZ_.block(
        firstRow, element, numFaceNodes(), 1);
    return geometry;
  }

  Eigen::MatrixXd& mutableFaceNodeX() { return faceNodeX_; }
  Eigen::MatrixXd& mutableFaceNormalsX() { return faceNormalsX_; }
  Eigen::MatrixXd& mutableFaceNormalsY() { return faceNormalsY_; }
  Eigen::MatrixXd& mutableFaceNormalsZ() { return faceNormalsZ_; }
  Eigen::MatrixXd& mutableFaceJacobians() { return faceJacobians_; }

 private:
  const dgsem::Mesh3D& base_;
  Eigen::MatrixXd faceNodeX_;
  Eigen::MatrixXd faceNodeY_;
  Eigen::MatrixXd faceNodeZ_;
  Eigen::MatrixXd faceNormalsX_;
  Eigen::MatrixXd faceNormalsY_;
  Eigen::MatrixXd faceNormalsZ_;
  Eigen::MatrixXd faceJacobians_;
  Eigen::MatrixXd faceScaledNormalsX_;
  Eigen::MatrixXd faceScaledNormalsY_;
  Eigen::MatrixXd faceScaledNormalsZ_;
};

dgsem::HyperbolicBoundaryRegistry3D makeBoundaryRegistry(
    const std::shared_ptr<dgsem::HyperbolicBoundaryCondition3D>& boundary) {
  dgsem::HyperbolicBoundaryRegistry3D registry;
  for (const char* name : {"left", "right", "bottom", "top", "back",
                           "front"}) {
    registry.registerBoundary(name, boundary);
  }
  return registry;
}

template <typename Function>
bool throwsWithText(Function&& function, const std::string& text) {
  try {
    function();
  } catch (const std::invalid_argument& exception) {
    return std::string(exception.what()).find(text) != std::string::npos;
  }
  return false;
}

dgsem::Field3D scalarField(const dgsem::Mesh3D& mesh) {
  dgsem::Field3D state(1, mesh.numNodesPerElement(), mesh.numElements());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
      state.var(0)(node, element) = 0.7 + 0.25 * element;
    }
  }
  return state;
}

dgsem::Field3D constantEulerField(const dgsem::Mesh3D& mesh,
                                  const dgsem::EulerState3D& value) {
  dgsem::Field3D state(5, mesh.numNodesPerElement(), mesh.numElements());
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable).setConstant(value(variable));
  }
  return state;
}

double maxAbs(const dgsem::Field3D& field) {
  double maximum = 0.0;
  for (int variable = 0; variable < field.numVars(); ++variable) {
    maximum = std::max(
        maximum, field.var(variable).cwiseAbs().maxCoeff());
  }
  return maximum;
}

Eigen::VectorXd weightedDomainIntegral(
    const dgsem::OrthonormalLegendre3D& reference,
    const dgsem::Mesh3D& mesh, const dgsem::Field3D& field) {
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(field.numVars());
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int node = 0; node < reference.numNodes(); ++node) {
      const double weight =
          reference.weights()(node) * mesh.jacobians()(node, element);
      for (int variable = 0; variable < field.numVars(); ++variable) {
        integral(variable) +=
            weight * field.var(variable)(node, element);
      }
    }
  }
  return integral;
}

void testAllSixPhysicalFaces() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::CartesianHexMesh3D mesh(
      -1.0, 1.0, -2.0, 2.0, 0.0, 3.0, 1, 1, 1, reference);
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh.topology());
  const dgsem::LinearAdvectionEquation3D equation(
      Eigen::Vector3d(0.8, -0.3, 0.25));
  const dgsem::RusanovFlux3D flux;
  const auto boundary = std::make_shared<CopyBoundary3D>();
  const dgsem::HyperbolicBoundaryRegistry3D registry =
      makeBoundaryRegistry(boundary);
  const dgsem::Field3D state = scalarField(mesh);
  const dgsem::HyperbolicSurfaceIntegral3D surface;

  require(surface.name() == "HyperbolicSurfaceIntegral3D",
          "HyperbolicSurfaceIntegral3D name mismatch.");
  const dgsem::Field3D rhs = surface.computeSurfaceRHS(
      reference, mesh, cache, equation, flux, registry, state, 0.625);
  require(maxAbs(rhs) < 2.0e-13,
          "Copy boundary should give zero surface correction.");
  for (int localFace = 0; localFace < 6; ++localFace) {
    require(boundary->calls[static_cast<std::size_t>(localFace)] ==
                reference.numFaceNodes(),
            "Surface integral did not visit every node of a local face.");
  }
  requireNear(boundary->lastTime, 0.625, 0.0,
              "Surface integral did not pass time to the boundary.");
}

void testEndpointPlaneAccumulation() {
  using dgsem::test::requireNear;

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::CartesianHexMesh3D mesh(
      0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1, 1, 1, reference);
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh.topology());
  const dgsem::LinearAdvectionEquation3D equation(Eigen::Vector3d::Zero());
  const dgsem::RusanovFlux3D flux;
  const auto boundary = std::make_shared<UnitFluxBoundary3D>();
  const dgsem::HyperbolicBoundaryRegistry3D registry =
      makeBoundaryRegistry(boundary);
  const dgsem::Field3D state = scalarField(mesh);
  const dgsem::HyperbolicSurfaceIntegral3D surface;
  const dgsem::Field3D rhs = surface.computeSurfaceRHS(
      reference, mesh, cache, equation, flux, registry, state);

  const double oneFaceCorrection =
      -2.0 * reference.faceLiftScale(
                 dgsem::OrthonormalLegendre3D::kLeftFace);
  requireNear(rhs.var(0)(reference.volumeNodeIndex(0, 1, 1), 0),
              oneFaceCorrection, 2.0e-13,
              "A face-interior node should receive one face correction.");
  requireNear(rhs.var(0)(reference.volumeNodeIndex(0, 0, 1), 0),
              2.0 * oneFaceCorrection, 2.0e-13,
              "An edge node should accumulate two face corrections.");
  requireNear(rhs.var(0)(reference.volumeNodeIndex(0, 0, 0), 0),
              3.0 * oneFaceCorrection, 2.0e-13,
              "A corner node should accumulate three face corrections.");
}

void testTwoElementPeriodicConservation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(4);
  const dgsem::CartesianHexMesh3D mesh(
      0.0, 2.0, -0.5, 0.5, -1.0, 1.0, 2, 1, 1, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh.topology());
  const dgsem::LinearAdvectionEquation3D equation(
      Eigen::Vector3d(0.65, -0.2, 0.35));
  const dgsem::RusanovFlux3D flux;
  const dgsem::HyperbolicBoundaryRegistry3D emptyRegistry;
  const dgsem::Field3D state = scalarField(mesh);
  const dgsem::StandardVolumeIntegral3D volume;
  const dgsem::HyperbolicSurfaceIntegral3D surface;

  dgsem::Field3D rhs =
      volume.computeVolumeRHS(reference, mesh, equation, state);
  surface.addSurfaceRHS(reference, mesh, cache, equation, flux,
                        emptyRegistry, state, rhs);
  require(weightedDomainIntegral(reference, mesh, rhs).norm() < 2.0e-13,
          "Two-element periodic interface flux is not globally "
          "conservative.");
}

void testPeriodicEulerFreeStream() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(3);
  const dgsem::CartesianHexMesh3D mesh(
      -1.0, 1.0, -1.5, 1.5, 0.2, 2.2, 2, 2, 2, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(mesh.topology());
  const dgsem::EulerEquation3D equation(1.4);
  const dgsem::EulerState3D freeStream =
      equation.primitiveToConservative(1.15, 0.42, -0.17, 0.08, 0.93);
  const dgsem::Field3D state = constantEulerField(mesh, freeStream);
  const dgsem::RusanovFlux3D flux;
  const dgsem::HyperbolicBoundaryRegistry3D emptyRegistry;
  const dgsem::StandardVolumeIntegral3D volume;
  const dgsem::HyperbolicSurfaceIntegral3D surface;

  dgsem::Field3D rhs =
      volume.computeVolumeRHS(reference, mesh, equation, state);
  surface.addSurfaceRHS(reference, mesh, cache, equation, flux,
                        emptyRegistry, state, rhs);
  require(maxAbs(rhs) < 8.0e-12,
          "Fully periodic Euler free stream RHS is not machine zero.");
}

void testNeighborGeometryValidation() {
  using dgsem::test::require;

  const dgsem::OrthonormalLegendre3D reference(2);
  const dgsem::CartesianHexMesh3D base(
      0.0, 2.0, 0.0, 1.0, 0.0, 1.0, 2, 1, 1, reference);
  const dgsem::MeshComputationCache3D cache =
      dgsem::buildMeshComputationCache3D(base.topology());
  require(cache.interfaces.size() == 1,
          "Geometry-validation fixture requires one internal face.");
  const dgsem::InterfaceCache3D& interfaceCache = cache.interfaces.front();
  const int localNode = interfaceCache.matchedSecondaryNode(
      0, 0, reference.numNodes1D());
  const int row = interfaceCache.secondaryLocalFace *
                      reference.numFaceNodes() +
                  localNode;
  const int element = interfaceCache.secondaryElement;

  const dgsem::LinearAdvectionEquation3D equation(
      Eigen::Vector3d(1.0, 0.2, -0.1));
  const dgsem::RusanovFlux3D flux;
  const auto boundary = std::make_shared<CopyBoundary3D>();
  const dgsem::HyperbolicBoundaryRegistry3D registry =
      makeBoundaryRegistry(boundary);
  const dgsem::Field3D state = scalarField(base);
  const dgsem::HyperbolicSurfaceIntegral3D surface;

  GeometryOverrideMesh3D badCoordinates(base);
  badCoordinates.mutableFaceNodeX()(row, element) += 0.125;
  require(throwsWithText(
              [&] {
                (void)surface.computeSurfaceRHS(
                    reference, badCoordinates, cache, equation, flux,
                    registry, state);
              },
              "coordinates do not match"),
          "Surface integral should explicitly reject mismatched neighboring "
          "coordinates.");

  GeometryOverrideMesh3D badNormals(base);
  badNormals.mutableFaceNormalsX()(row, element) *= -1.0;
  badNormals.mutableFaceNormalsY()(row, element) *= -1.0;
  badNormals.mutableFaceNormalsZ()(row, element) *= -1.0;
  require(throwsWithText(
              [&] {
                (void)surface.computeSurfaceRHS(
                    reference, badNormals, cache, equation, flux, registry,
                    state);
              },
              "normals are not opposite"),
          "Surface integral should explicitly reject inconsistent neighboring "
          "normals.");

  GeometryOverrideMesh3D badSurfaceJacobians(base);
  badSurfaceJacobians.mutableFaceJacobians()(row, element) *= 1.2;
  require(throwsWithText(
              [&] {
                (void)surface.computeSurfaceRHS(
                    reference, badSurfaceJacobians, cache, equation, flux,
                    registry, state);
              },
              "surface Jacobians do not match"),
          "Surface integral should explicitly reject mismatched neighboring "
          "surface Jacobians.");
}

}  // namespace

int main() {
  testAllSixPhysicalFaces();
  testEndpointPlaneAccumulation();
  testTwoElementPeriodicConservation();
  testPeriodicEulerFreeStream();
  testNeighborGeometryValidation();
  return 0;
}
