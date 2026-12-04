#include "tests/common/test_utils_3d.hpp"

#include <array>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <tuple>

namespace {
using namespace dgsem;
using dgsem::test::require;
constexpr double pi = 3.14159265358979323846;
const EulerEquation3D euler(1.4);

void near(double a, double b, double tol, const char* message) {
  require(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tol, message);
}
template <class F> void invalid(F&& f) {
  bool caught = false;
  try { f(); } catch (const std::invalid_argument&) { caught = true; }
  require(caught, "Expected invalid_argument.");
}
Eigen::VectorXd at(const Field3D& field, int q, int e) {
  Eigen::VectorXd value(field.numVars());
  for (int v = 0; v < value.size(); ++v) value(v) = field.var(v)(q, e);
  return value;
}
Eigen::Vector3d coordinate(const Mesh3D& mesh, int q, int e) {
  return {mesh.x()(q, e), mesh.y()(q, e), mesh.z()(q, e)};
}
Field3D sample(const Mesh3D& mesh, const std::function<Eigen::VectorXd(const Eigen::Vector3d&)>& primitive) {
  Field3D state(5, mesh.numNodesPerElement(), mesh.numElements());
  for (int e = 0; e < mesh.numElements(); ++e) for (int q = 0; q < mesh.numNodesPerElement(); ++q) {
    const Eigen::VectorXd w = primitive(coordinate(mesh, q, e));
    const auto u = euler.primitiveToConservative(w(0), w(1), w(2), w(3), w(0) * w(4));
    for (int v = 0; v < 5; ++v) state.var(v)(q, e) = u(v);
  }
  return state;
}

Eigen::VectorXd polynomial(const Eigen::Vector3d& x, double time = 0.0) {
  Eigen::VectorXd w(5);
  w << 2 + .1*x(0) + .02*x(1) + .02*time,
       .2 + .1*x(0)*x(0) + .3*x(1) + .2*x(2) + .03*time,
       -.1 + .2*x(0) + .15*x(1)*x(1) - .1*x(2),
       .3 - .1*x(0) + .25*x(1) + .12*x(2)*x(2),
       2 + .1*x(0)*x(0) + .2*x(1)*x(1) + .3*x(2)*x(2) + .04*x(0)*x(1) + .04*time;
  return w;
}
Eigen::Matrix<double, 5, 3> polynomialGradient(const Eigen::Vector3d& x) {
  Eigen::Matrix<double, 5, 3> g;
  g << .1, .02, 0,
       .2*x(0), .3, .2,
       .2, .3*x(1), -.1,
       -.1, .25, .24*x(2),
       .2*x(0)+.04*x(1), .4*x(1)+.04*x(0), .6*x(2);
  return g;
}
class AnalyticBoundary final : public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override { return "AnalyticPolynomialTestBoundary"; }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd&, double time) const override {
    return polynomial(face.coordinate, time);
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D& model,
      const ParabolicFaceGeometry3D& face, const Eigen::VectorXd&, const Eigen::VectorXd&,
      const Eigen::VectorXd&, const Eigen::VectorXd&, double time) const override {
    const auto g = polynomialGradient(face.coordinate);
    return model.normalViscousFlux(polynomial(face.coordinate, time), g.col(0), g.col(1), g.col(2), face.outwardNormal);
  }
};

class ZeroFluxBoundary final : public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override { return "TestZeroFluxBoundary"; }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd& interior, double) const override {
    return interior;
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D& model,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd&, const Eigen::VectorXd&,
      const Eigen::VectorXd&, const Eigen::VectorXd&, double) const override {
    return Eigen::VectorXd::Zero(model.numVars());
  }
};

class InvalidTraceBoundary final : public ParabolicBoundaryCondition3D {
 public:
  explicit InvalidTraceBoundary(bool invalidGradient) : invalidGradient_(invalidGradient) {}
  std::string name() const override { return "TestInvalidTraceBoundary"; }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd& interior, double) const override {
    if (invalidGradient_) return Eigen::VectorXd::Zero(4);
    return interior;
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd&, const Eigen::VectorXd&,
      const Eigen::VectorXd&, const Eigen::VectorXd&, double) const override {
    return Eigen::VectorXd::Constant(5, std::numeric_limits<double>::quiet_NaN());
  }
 private:
  bool invalidGradient_;
};

void checkPolynomial(const OrthonormalLegendre3D& reference, std::shared_ptr<Mesh3D> mesh,
                     bool divergence) {
  constexpr double time = 0.37;
  auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(euler, .23, .72);
  auto boundary = std::make_shared<AnalyticBoundary>();
  BR1ParabolicOperator3D op(reference, mesh, model, boundary);
  const auto state = sample(*mesh, [](const Eigen::Vector3d& x) { return polynomial(x, time); });
  const auto gradient = op.computeGradient(state, time);
  const Field3D* fields[] = {&gradient.dWdx(), &gradient.dWdy(), &gradient.dWdz()};
  for (int e = 0; e < mesh->numElements(); ++e) for (int q = 0; q < reference.numNodes(); ++q) {
    const auto exact = polynomialGradient(coordinate(*mesh, q, e));
    for (int d = 0; d < 3; ++d) for (int v = 0; v < 5; ++v) {
      near(fields[d]->var(v)(q, e), exact(v, d), 8e-12, "BR1 polynomial gradient is not exact.");
    }
  }
  if (!divergence) return;
  const auto rhs = op.computeParabolicRHS(state, time);
  for (int e = 0; e < mesh->numElements(); ++e) for (int q = 0; q < reference.numNodes(); ++q) {
    const auto x = coordinate(*mesh, q, e);
    const auto w = polynomial(x, time);
    const Eigen::Matrix3d g = polynomialGradient(x).block<3, 3>(1, 0);
    const Eigen::Vector3d divStress = (4.0/3.0) * .23 * Eigen::Vector3d(.2, .3, .24);
    const double work = .23 * ((g + g.transpose()).cwiseProduct(g).sum() - (2.0/3.0)*g.trace()*g.trace());
    Eigen::VectorXd expected(5);
    expected << 0, divStress(0), divStress(1), divStress(2),
        w.segment<3>(1).dot(divStress) + work + model->thermalConductivity()*1.2;
    require(at(rhs, q, e).allFinite() && (at(rhs, q, e)-expected).cwiseAbs().maxCoeff() < 2e-10,
            "BR1 viscous divergence/viscous heating is not exact.");
  }
}

void polynomialAndLiftingTests() {
  for (int degree : {2, 3, 4}) {
    const OrthonormalLegendre3D reference(degree);
    auto mesh = std::make_shared<CartesianHexMesh3D>(-1, 2, -2, 1, -.5, 1.5, 2, 3, 2, reference);
    checkPolynomial(reference, mesh, degree >= 3);
  }
  for (int degree : {1, 2, 3, 4}) {
    const OrthonormalLegendre3D reference(degree);
    auto mesh = std::make_shared<CartesianHexMesh3D>(0, 2, 0, 3, 0, 4, 2, 1, 1, reference);
    auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(euler, .1, .72);
    BR1ParabolicOperator3D op(reference, mesh, model, std::make_shared<ExtrapolateParabolicBoundary3D>());
    Field3D state(5, reference.numNodes(), 2);
    for (int e = 0; e < 2; ++e) {
      const auto u = euler.primitiveToConservative(2+e, .3, -.2, .1, 2+e);
      for (int v = 0; v < 5; ++v) state.var(v).col(e).setConstant(u(v));
    }
    const auto gradient = op.computeGradient(state);
    const int n = reference.numNodes1D();
    const double lift = 1.0 / reference.weights1D()(0);
    for (int e = 0; e < 2; ++e) for (int q = 0; q < reference.numNodes(); ++q) {
      const bool onInterface = q % n == (e == 0 ? n-1 : 0);
      for (int v = 0; v < 5; ++v) {
        near(gradient.dWdx().var(v)(q, e), v == 0 && onInterface ? lift : 0, 3e-13,
             "Incorrect BR1 averaged trace/lifting sign/endpoint weight.");
        near(gradient.dWdy().var(v)(q, e), 0, 2e-13, "Unexpected y lifting.");
        near(gradient.dWdz().var(v)(q, e), 0, 2e-13, "Unexpected z lifting.");
      }
    }
  }
}

// Two Cartesian cells with eight different proper local coordinate rotations.
// Normal reversal plus the four tangential rotations spans all eight square
// permutations while keeping every element Jacobian positive.
std::shared_ptr<UnstructuredHexMesh3D> permutedPair(const OrthonormalLegendre3D& reference,
                                                  int swap, int flipU, int flipV) {
  std::vector<MeshPoint3D> points;
  std::map<std::tuple<int,int,int>, int> ids;
  std::vector<HexElementNodes3D> cells;
  const std::array<std::array<int,3>,8> corners{{{{0,0,0}},{{1,0,0}},{{1,1,0}},{{0,1,0}},
                                                {{0,0,1}},{{1,0,1}},{{1,1,1}},{{0,1,1}}}};
  const int sy = flipU ? -1 : 1, sz = flipV ? -1 : 1;
  const int sx = sy * sz * (swap ? -1 : 1);
  for (int e = 0; e < 2; ++e) {
    HexElementNodes3D cell;
    for (int c = 0; c < 8; ++c) {
      const auto& l = corners[c];
      int x = l[0], y = l[1], z = l[2];
      if (e == 1) {
        x = 1 + (sx*(2*l[0]-1)+1)/2;
        y = (sy*(2*l[swap ? 2 : 1]-1)+1)/2;
        z = (sz*(2*l[swap ? 1 : 2]-1)+1)/2;
      }
      const auto key = std::make_tuple(x,y,z);
      if (!ids.count(key)) {
        ids[key] = static_cast<int>(points.size());
        points.push_back({static_cast<double>(x),static_cast<double>(y),static_cast<double>(z)});
      }
      cell[c] = ids.at(key);
    }
    cells.push_back(cell);
  }
  std::vector<HexBoundaryFace3D> boundaries;
  for (const auto& cell : cells) for (int f = 0; f < 6; ++f) {
    const auto face = hexLocalFaceCornerNodes3D(cell, f);
    bool internal = true;
    for (int id : face) internal = internal && points[id].x == 1;
    if (!internal) boundaries.push_back({face, "outer"});
  }
  return std::make_shared<UnstructuredHexMesh3D>(points, cells, boundaries, reference);
}
void permutationTests() {
  const OrthonormalLegendre3D reference(3);
  std::array<bool, 8> covered{};
  for (int s = 0; s < 2; ++s) for (int u = 0; u < 2; ++u) for (int v = 0; v < 2; ++v) {
    auto mesh = permutedPair(reference, s, u, v);
    const auto cache = buildMeshComputationCache3D(mesh->topology());
    require(cache.interfaces.size() == 1, "Expected one shared face.");
    const auto p = cache.interfaces.front().secondaryPermutation;
    covered[4*p.swapUV + 2*p.flipU + p.flipV] = true;
    checkPolynomial(reference, mesh, true);
    auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(euler,.23,.72);
    BR1ParabolicOperator3D zeroFlux(reference, mesh, model, std::make_shared<ZeroFluxBoundary>());
    auto state = sample(*mesh, [](const Eigen::Vector3d& x) { return polynomial(x); });
    // Force nonzero jumps and unequal fluxes across the permuted interface.
    state.var(1).col(1).array() += .07;
    state.var(2).col(1).array() -= .04;
    const auto rhs = zeroFlux.computeParabolicRHS(state);
    for (int variable = 0; variable < 5; ++variable) {
      double integral = 0;
      for (int e = 0; e < 2; ++e) {
        integral += (reference.weights().array()*mesh->jacobians().col(e).array()*rhs.var(variable).col(e).array()).sum();
      }
      near(integral, 0, 2e-11, "Permuted viscous face fluxes do not cancel conservatively.");
    }
  }
  for (bool yes : covered) require(yes, "Not all eight face permutations were exercised.");
  // Oblique affine physical coordinates exercise every cross-metric entry,
  // not only permutations of axis-aligned reference derivatives.
  auto oblique = std::make_shared<CurvilinearHexMesh3D>(2,2,2,reference,
      [](double x, double y, double z) {
        return Eigen::Vector3d(x+.2*y+.1*z, .1*x+1.5*y-.2*z, .05*x+.15*y+.8*z);
      });
  checkPolynomial(reference, oblique, true);
}

void periodicTests() {
  const OrthonormalLegendre3D reference(3);
  auto mesh = std::make_shared<CartesianHexMesh3D>(-1, 1, -2, 2, -.5, .5, 3, 2, 2,
      reference, CartesianPeriodicFaces3D{true,true,true});
  auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(euler, .17, .72);
  BR1ParabolicOperator3D op(reference, mesh, model);
  auto state = sample(*mesh, [](const Eigen::Vector3d& x) {
    Eigen::VectorXd w(5);
    w << 2+.1*std::sin(pi*x(0)), .3*std::sin(.5*pi*x(1)), .2*std::cos(2*pi*x(2)),
        .1*std::sin(pi*x(0)+.5*pi*x(1)), 2+.2*std::cos(pi*x(0)+.5*pi*x(1)+2*pi*x(2));
    return w;
  });
  auto rhs = op.computeParabolicRHS(state);
  for (int v = 0; v < 5; ++v) {
    double integral = 0;
    require(rhs.var(v).allFinite(), "Non-finite periodic RHS.");
    for (int e = 0; e < mesh->numElements(); ++e) {
      integral += (reference.weights().array()*mesh->jacobians().col(e).array()*rhs.var(v).col(e).array()).sum();
    }
    near(integral, 0, 3e-12, "Periodic viscous RHS is not conservative.");
  }
  require(rhs.var(0).isZero(0), "Single-component viscosity must not diffuse mass.");
  // Isolate heat conduction. Deliberately introduce element-local jumps so this
  // checks the BR1 surface terms, not only a continuous volume derivative.
  state = sample(*mesh, [](const Eigen::Vector3d& x) {
    Eigen::VectorXd w(5); w << 1, 0, 0, 0, 2+.2*std::cos(pi*x(0)+.5*pi*x(1)+2*pi*x(2)); return w;
  });
  for (int e = 0; e < mesh->numElements(); ++e) state.var(4).col(e).array() += .01*e/(euler.gamma()-1);
  rhs = op.computeParabolicRHS(state);
  const auto grad = op.computeGradient(state);
  const auto w = op.computeGradientVariables(state);
  double energyPairing = 0, gradientNorm = 0;
  for (int e = 0; e < mesh->numElements(); ++e) for (int q = 0; q < reference.numNodes(); ++q) {
    const double weight = reference.weights()(q)*mesh->jacobians()(q,e);
    energyPairing += weight*w.var(4)(q,e)*rhs.var(4)(q,e);
    gradientNorm += weight*(std::pow(grad.dWdx().var(4)(q,e),2)+
        std::pow(grad.dWdy().var(4)(q,e),2)+std::pow(grad.dWdz().var(4)(q,e),2));
  }
  require(energyPairing < 0 && gradientNorm > 0, "Heat operator has the wrong dissipative sign.");
  near(energyPairing, -model->thermalConductivity()*gradientNorm, 3e-12,
       "BR1 heat-conduction discrete integration-by-parts identity failed.");
  const auto constant = sample(*mesh, [](const Eigen::Vector3d&) {
    Eigen::VectorXd w(5); w << 2, .3, -.2, .1, 1.5; return w;
  });
  const auto constantRhs = op.computeParabolicRHS(constant);
  for (int v = 0; v < 5; ++v) require(constantRhs.var(v).cwiseAbs().maxCoeff() < 3e-12,
                                     "Constant state has nonzero viscous RHS.");
  invalid([&] { op.computeGradient(Field3D(4, reference.numNodes(), mesh->numElements())); });
  invalid([&] { op.computeParabolicRHS(state, std::numeric_limits<double>::quiet_NaN()); });
}

void configurationTests() {
  const OrthonormalLegendre3D reference(3);
  auto model = std::make_shared<CompressibleNavierStokesDiffusion3D>(euler, .1, .72);
  auto mesh = std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,1,1,1,reference);
  invalid([&] { BR1ParabolicOperator3D bad(reference, mesh, model); }); // no implicit physical BC
  invalid([&] { BR1ParabolicOperator3D bad(reference, nullptr, model); });
  invalid([&] { BR1ParabolicOperator3D bad(OrthonormalLegendre3D(2), mesh, model); });
  auto curved = std::make_shared<CurvilinearHexMesh3D>(2,2,2,reference,
      [](double x, double y, double z) { return Eigen::Vector3d(x+.02*x*y, y, z); });
  BR1ParabolicOperator3D curvedOperator(reference, curved, model,
      std::make_shared<ExtrapolateParabolicBoundary3D>());
  invalid([&] { validateAffineParabolicMesh3D(reference,*curved); });
  auto registry = std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const auto& f : buildMeshComputationCache3D(mesh->topology()).boundaryFaces) {
    registry->registerBoundary(f.boundaryName, std::make_shared<ExtrapolateParabolicBoundary3D>());
  }
  BR1ParabolicOperator3D good(reference, mesh, model, registry);
  invalid([&] { registry->registerBoundary("bad", nullptr); });
  invalid([&] { registry->boundaryForName("not_registered"); });
  const auto state = sample(*mesh, [](const Eigen::Vector3d& x) { return polynomial(x); });
  for (bool invalidGradient : {false, true}) {
    BR1ParabolicOperator3D badTrace(reference, mesh, model,
        std::make_shared<InvalidTraceBoundary>(invalidGradient));
    invalid([&] { badTrace.computeParabolicRHS(state); });
  }
  auto partitionTopology = mesh->topology();
  const auto f = good.meshCache().boundaryFaces.front();
  partitionTopology.faceBoundaryNames[f.face] = "mpi_rank_1";
  auto partition = std::make_shared<UnstructuredHexMesh3D>(std::move(partitionTopology), reference);
  bool rejectedMPI = false;
  try {
    BR1ParabolicOperator3D bad(reference, partition, model, std::make_shared<ExtrapolateParabolicBoundary3D>());
  } catch (const std::invalid_argument& error) {
    rejectedMPI = std::string(error.what()).find("MPI partition faces") != std::string::npos;
  }
  require(rejectedMPI, "Serial parabolic operator must reject MPI partition interfaces explicitly.");
}
}  // namespace

int main() {
  polynomialAndLiftingTests();
  permutationTests();
  periodicTests();
  configurationTests();
  std::cout << "3D serial BR1 gradient/divergence/permutation/conservation tests passed\n";
}
