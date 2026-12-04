#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/manufactured_solution_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns = dgsem::examples::ns3d;

// Scalar adapter to isolate the BR1 diffusion/time coupling. It is deliberately
// test-only; a nonuniform temperature and zero velocity alone is not a solution
// of the unforced compressible NS momentum equations.
class HeatModel final : public CompressibleViscousDiffusionModel3D {
 public:
  int numVars() const noexcept override { return 1; }
  int numGradientVars() const noexcept override { return 1; }
  std::string name() const override { return "TestScalarHeat"; }
  int velocityXGradientIndex() const noexcept override { return -1; }
  int velocityYGradientIndex() const noexcept override { return -1; }
  int velocityZGradientIndex() const noexcept override { return -1; }
  int temperatureGradientIndex() const noexcept override { return 0; }
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& state) const override { return state; }
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd&,const Eigen::VectorXd& x,
      const Eigen::VectorXd&,const Eigen::VectorXd&) const override { return .1*x; }
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd& y,const Eigen::VectorXd&) const override { return .1*y; }
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::VectorXd& z) const override { return .1*z; }
  double maxDiffusivity(const Eigen::VectorXd&) const override { return .1; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override {
    require(dynamic_cast<const LinearAdvectionEquation3D*>(&equation),"Heat adapter requires scalar equation.");
  }
};

void heatEvolution() {
  double previousError=0;
  for (int k : {3,6}) {
    const OrthonormalLegendre3D reference(3);
    auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,k,k,k,reference,
        CartesianPeriodicFaces3D{true,true,true});
    auto equation=std::make_shared<LinearAdvectionEquation3D>(Eigen::Vector3d::Zero());
    DGSpatialOperator3D hyper(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>());
    DGHyperbolicParabolicOperator3D spatial(hyper,
        std::make_shared<BR1ParabolicOperator3D>(reference,mesh,std::make_shared<HeatModel>()));
    DGHyperbolicParabolicSolver3D solver(spatial,std::make_shared<RK4HyperbolicParabolicIntegrator3D>());
    const auto initial=hyper.sampleScalar([](double x,double y,double z) {
      return 1+.1*std::sin(2*ns::kPi*x)*std::sin(4*ns::kPi*y)*std::cos(2*ns::kPi*z);
    });
    constexpr double endTime=.0025;
    const auto final=solver.solveWithCfl(initial,0,endTime,.15,.2);
    double error=0, massDifference=0, initialNorm=0, finalNorm=0;
    for (int e=0; e<mesh->numElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      const double weight=reference.weights()(q)*mesh->jacobians()(q,e);
      const double expected=1+std::exp(-.1*24*ns::kPi*ns::kPi*endTime)*(initial.var(0)(q,e)-1);
      const double value=final.var(0)(q,e);
      require(std::isfinite(value),"Non-finite heat solution.");
      error+=weight*std::pow(value-expected,2);
      massDifference+=weight*(value-initial.var(0)(q,e));
      initialNorm+=weight*std::pow(initial.var(0)(q,e)-1,2);
      finalNorm+=weight*std::pow(value-1,2);
    }
    error=std::sqrt(error);
    require(finalNorm<initialNorm && std::abs(massDifference)<2e-13,"Heat evolution must dissipate fluctuations and conserve mass.");
    require(error>0 && (!previousError || error<previousError/3),"Heat evolution refinement did not reduce error.");
    std::cout << "Heat k = " << k << ", RMS L2 = " << error << '\n';
    previousError=error;
  }
}

Eigen::VectorXd flux(const ns::ManufacturedSolution3D& exact, const Eigen::Vector3d& x,
                     double time, int direction, bool viscous) {
  const auto u=exact.conservative(x,time);
  if (viscous) {
    const CompressibleNavierStokesDiffusion3D model(exact.equation(),exact.mu(),exact.prandtl());
    const auto g=exact.gradient(x,time);
    return model.normalViscousFlux(model.gradientVariables(u),g.col(0),g.col(1),g.col(2),
                                   Eigen::Vector3d::Unit(direction));
  }
  if (direction==0) return exact.equation().fluxX(u);
  if (direction==1) return exact.equation().fluxY(u);
  return exact.equation().fluxZ(u);
}
void sourceVerification() {
  const ns::ManufacturedSolution3D exact;
  for (const Eigen::Vector3d x : {Eigen::Vector3d(.13,.27,.41),Eigen::Vector3d(.32,.61,.79)}) {
    constexpr double time=.17, delta=1e-5;
    Eigen::VectorXd expected=(exact.conservative(x,time+delta)-exact.conservative(x,time-delta))/(2*delta);
    for (int d=0; d<3; ++d) {
      const Eigen::Vector3d shift=delta*Eigen::Vector3d::Unit(d);
      expected+=(flux(exact,x+shift,time,d,false)-flux(exact,x-shift,time,d,false))/(2*delta);
      expected-=(flux(exact,x+shift,time,d,true)-flux(exact,x-shift,time,d,true))/(2*delta);
    }
    require((expected-exact.source(x,time)).cwiseAbs().maxCoeff()<2e-7,
            "Analytic NS source disagrees with independent finite differences.");
    for (int d=0; d<3; ++d) {
      require((exact.conservative(x,time)-exact.conservative(x+Eigen::Vector3d::Unit(d),time)).norm()<2e-14,
              "NS MMS is not periodic.");
    }
  }
}

void manufacturedEvolution() {
  const ns::ManufacturedSolution3D exact;
  double previous=0;
  for (int k : {2,4}) {
    const OrthonormalLegendre3D reference(3);
    auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,k,k,k,reference,
        CartesianPeriodicFaces3D{true,true,true});
    auto equation=std::make_shared<EulerEquation3D>(1.4);
    DGSpatialOperator3D hyper(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),
        std::make_shared<HyperbolicBoundaryRegistry3D>(),
        std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>()),
        [&](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double time) { return exact.source(x,time); });
    DGHyperbolicParabolicOperator3D spatial(hyper,std::make_shared<BR1ParabolicOperator3D>(reference,mesh,
        std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation,exact.mu(),exact.prandtl())));
    DGHyperbolicParabolicSolver3D solver(spatial,std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>());
    const auto initial=hyper.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},0); });
    const auto final=solver.solveWithCfl(initial,0,.002,.1,.1);
    const auto error=ns::errors(spatial,final,exact,.002);
    require(error.rmsL2.allFinite() && error.linf.allFinite() && error.combinedRmsL2>0,
            "Invalid NS MMS errors.");
    require(!previous || error.combinedRmsL2<previous,"NS MMS refinement did not reduce error.");
    std::cout << "NS MMS k = " << k << ", primitive RMS L2 = " << error.combinedRmsL2;
    if (previous) std::cout << ", observed order = " << std::log(previous/error.combinedRmsL2)/std::log(2.0);
    std::cout << ", expected = 4\n";
    previous=error.combinedRmsL2;
  }
}
}  // namespace

int main() {
  sourceVerification(); heatEvolution(); manufacturedEvolution();
  std::cout << "3D heat/NS MMS small-scale evolution tests passed\n";
}
