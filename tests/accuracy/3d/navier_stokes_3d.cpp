#include "tests/common/test_utils_3d.hpp"

#include <Eigen/Geometry>

#include <iostream>
#include <limits>

namespace {
using namespace dgsem;
using dgsem::test::require;

void near(const Eigen::VectorXd& a, const Eigen::VectorXd& b, double tol, const char* message) {
  require(a.size() == b.size() && a.allFinite() && b.allFinite() &&
          (a - b).cwiseAbs().maxCoeff() <= tol, message);
}
template <class F> void invalid(F&& f) {
  bool caught = false;
  try { f(); } catch (const std::invalid_argument&) { caught = true; }
  require(caught, "Expected invalid_argument.");
}

void constitutiveTests() {
  const EulerEquation3D euler(1.4);
  const CompressibleNavierStokesDiffusion3D model(euler, 2.0, 0.7);
  const auto u = euler.primitiveToConservative(2.0, 0.7, -0.4, 0.2, 2.6);
  Eigen::VectorXd w(5), dx(5), dy(5), dz(5);
  w << 2.0, 0.7, -0.4, 0.2, 1.3;
  dx << 0.5, 1, 2, 3, 4;
  dy << 0.3, 5, -2, 7, -3;
  dz << 0.1, -4, 6, 4, 2;
  near(model.gradientVariables(u), w, 1e-15, "T must equal p/rho, not p.");
  require(std::abs(model.thermalConductivity() - 10.0) < 4e-15, "Wrong conductivity.");
  require(std::abs(model.maxDiffusivity(u) - 2.0) < 4e-15, "Wrong maximum diffusivity.");
  require(model.numVars() == 5 && model.numGradientVars() == 5 &&
          model.velocityZGradientIndex() == 3 && model.temperatureGradientIndex() == 4,
          "Incorrect model layout.");
  Eigen::Matrix3d stress;
  stress << 0, 14, -2, 14, -12, 26, -2, 26, 12;
  Eigen::Matrix<double, 5, 3> expected = Eigen::Matrix<double, 5, 3>::Zero();
  expected.block<3, 3>(1, 0) = stress;
  expected.row(4) = w.segment<3>(1).transpose() * stress;
  expected.row(4) += Eigen::RowVector3d(40, -30, 20);
  near(model.viscousFluxX(w, dx, dy, dz), expected.col(0), 2e-14, "Incorrect x stress/heat flux.");
  near(model.viscousFluxY(w, dx, dy, dz), expected.col(1), 2e-14, "Incorrect y stress/heat flux.");
  near(model.viscousFluxZ(w, dx, dy, dz), expected.col(2), 2e-14, "Incorrect z stress/heat flux.");
  const Eigen::Vector3d n(0.7, -1.2, 0.4);
  near(model.normalViscousFlux(w, dx, dy, dz, n), expected * n, 3e-14, "Wrong normal projection.");
  near(model.normalViscousFlux(w, dx, dy, dz, -2.0 * n), -2.0 * expected * n,
       6e-14, "Normal scaling/reversal failed.");
  const Eigen::VectorXd zero = Eigen::VectorXd::Zero(5);
  near(model.viscousFluxZ(w, zero, zero, zero), zero, 0, "Translation must have zero viscous flux.");
  // Rigid rotation has antisymmetric velocity gradient, hence zero stress.
  Eigen::VectorXd rx = zero, ry = zero, rz = zero;
  rx(2) = 3; rx(3) = -2; ry(1) = -3; ry(3) = 4; rz(1) = 2; rz(2) = -4;
  near(model.normalViscousFlux(w, rx, ry, rz, n), zero, 0, "Rigid rotation generated stress.");
  const CompressibleNavierStokesDiffusion3D inviscid(euler, 0.0, 0.7);
  near(inviscid.normalViscousFlux(w, dx, dy, dz, n), zero, 0, "mu=0 must give zero flux.");
  require(inviscid.maxDiffusivity(u) == 0.0, "mu=0 diffusivity must vanish.");

  // A genuinely oblique rotation checks tensor covariance and cross derivatives.
  const Eigen::Matrix3d rotation = Eigen::AngleAxisd(0.61, Eigen::Vector3d(1, 2, -3).normalized()).toRotationMatrix();
  Eigen::Matrix3d grad;
  grad.col(0) = dx.segment<3>(1); grad.col(1) = dy.segment<3>(1); grad.col(2) = dz.segment<3>(1);
  grad = (rotation * grad * rotation.transpose()).eval();
  const Eigen::Vector3d tempGrad = rotation * Eigen::Vector3d(dx(4), dy(4), dz(4));
  Eigen::VectorXd wr = w, dxr = zero, dyr = zero, dzr = zero;
  wr.segment<3>(1) = rotation * w.segment<3>(1);
  dxr.segment<3>(1) = grad.col(0); dyr.segment<3>(1) = grad.col(1); dzr.segment<3>(1) = grad.col(2);
  dxr(4) = tempGrad.x(); dyr(4) = tempGrad.y(); dzr(4) = tempGrad.z();
  Eigen::VectorXd rotatedExpected = expected * n;
  rotatedExpected.segment<3>(1) = rotation * rotatedExpected.segment<3>(1).eval();
  near(model.normalViscousFlux(wr, dxr, dyr, dzr, rotation * n), rotatedExpected,
       8e-14, "Viscous flux does not transform as a tensor.");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  for (double mu : {-1.0, nan, inf}) invalid([&] { CompressibleNavierStokesDiffusion3D bad(euler, mu, 0.7); });
  for (double pr : {0.0, -1.0, nan, inf}) invalid([&] { CompressibleNavierStokesDiffusion3D bad(euler, 1.0, pr); });
  invalid([&] { model.gradientVariables(Eigen::VectorXd::Zero(5)); });
  invalid([&] { model.viscousFluxX(w, Eigen::VectorXd::Zero(4), dy, dz); });
  invalid([&] { auto bad = w; bad(4) = nan; model.viscousFluxX(bad, dx, dy, dz); });
  invalid([&] { model.normalViscousFlux(w, dx, dy, dz, Eigen::Vector3d(nan, 0, 0)); });
  invalid([&] { model.validateForEquation(EulerEquation3D(1.67)); });
  invalid([&] { model.validateForEquation(LinearAdvectionEquation3D(n)); });
  model.validateForEquation(euler);
}

void gradientContainerTests() {
  ParabolicGradient3D empty;
  require(empty.empty(), "Default gradient should be empty.");
  require(ParabolicGradient3D::zerosLike(empty).empty(), "zerosLike(empty) must be empty.");
  ParabolicGradient3D grad(5, 27, 2);
  grad.dWdx().var(0).setOnes(); grad.dWdy().var(1).setConstant(2); grad.dWdz().var(2).setConstant(3);
  auto zero = ParabolicGradient3D::zerosLike(grad);
  grad.assertCompatible(zero, "gradient test");
  require(!zero.empty() && zero.numGradientVars() == 5 && zero.numElements() == 2 &&
          zero.numNodesPerElement() == 27 && zero.dWdz().var(2).isZero(0), "Gradient shape/zero failed.");
  grad.setZero();
  require(grad.dWdx().var(0).isZero(0) && grad.dWdy().var(1).isZero(0), "Gradient setZero failed.");
  invalid([] { ParabolicGradient3D bad(Field3D(5, 27, 2), Field3D(4, 27, 2), Field3D(5, 27, 2)); });
  // Mutable directional fields must still be checked by consumers.
  grad.dWdz() = Field3D(5, 27, 1);
  invalid([&] { grad.assertCompatible(zero, "bad gradient"); });
  invalid([&] { grad.setZero(); });
}
}  // namespace

int main() {
  constitutiveTests();
  gradientContainerTests();
  std::cout << "3D NS constitutive/gradient-container tests passed\n";
}
