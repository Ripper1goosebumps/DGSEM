#include "tests/common/test_utils_3d.hpp"

#include <Eigen/Geometry>

#include <array>
#include <iostream>
#include <limits>
#include <set>

namespace {
using namespace dgsem;
using dgsem::test::require;

void near(double actual, double expected, double tolerance, const char* message) {
  require(std::isfinite(actual) && std::isfinite(expected) &&
          std::abs(actual-expected)<=tolerance,message);
}
template <class F> void invalid(F&& function) {
  bool caught=false;
  try { function(); } catch (const std::invalid_argument&) { caught=true; }
  require(caught,"Expected invalid argument rejection.");
}
void same(const Field3D& a, const Field3D& b, double tolerance=0) {
  a.assertCompatible(b,"time integration test");
  for (int v=0; v<a.numVars(); ++v) require(a.var(v).allFinite() &&
      (a.var(v)-b.var(v)).cwiseAbs().maxCoeff()<=tolerance,"State mismatch.");
}
DGHyperbolicParabolicOperator3D periodic(int degree, double mu,
    SourceTermFunction3D source={}, int refinement=1) {
  const OrthonormalLegendre3D reference(degree);
  auto mesh=std::make_shared<CartesianHexMesh3D>(0,2,0,3,0,4,
      4*refinement,3*refinement,2*refinement,reference,CartesianPeriodicFaces3D{true,true,true});
  auto equation=std::make_shared<EulerEquation3D>(1.4);
  DGSpatialOperator3D euler(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),std::make_shared<StandardVolumeIntegral3D>(),source);
  return {euler,std::make_shared<BR1ParabolicOperator3D>(reference,mesh,
      std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation,mu,.7))};
}
Field3D constant(const DGHyperbolicParabolicOperator3D& op, double rho=2, double pressure=2) {
  return op.hyperbolicOperator().sample([&](double,double,double) {
    return EulerEquation3D(1.4).primitiveToConservative(rho,.3,-.2,.1,pressure);
  });
}
void cflTests() {
  const auto spatial=periodic(3,.12);
  const auto state=constant(spatial);
  const double expected=.2/(256*.12*(4+1+.25));
  near(spatial.estimateParabolicDt(state,.2),expected,2e-18,"Cartesian viscous timestep mismatch.");
  near(periodic(3,.24).estimateParabolicDt(state,.2),expected/2,2e-18,"Wrong inverse-mu scaling.");
  near(periodic(3,.12,{},2).estimateParabolicDt(constant(periodic(3,.12,{},2)),.2),expected/4,
       2e-18,"Wrong h^2 scaling.");
  const auto lower=periodic(2,.12);
  near(lower.estimateParabolicDt(constant(lower),.2),expected*256/81,3e-18,"Wrong degree scaling.");
  auto lowDensity=state;
  const auto u=EulerEquation3D(1.4).primitiveToConservative(1,.3,-.2,.1,2);
  for (int v=0; v<5; ++v) lowDensity.var(v)(0,0)=u(v);
  near(spatial.estimateParabolicDt(lowDensity,.2),expected/2,2e-18,"Diffusivity must use the most restrictive node.");
  const auto zero=periodic(3,0);
  require(std::isinf(zero.estimateParabolicDt(state,.2)),"mu=0 should remove only the viscous constraint.");
  near(zero.estimateHyperbolicParabolicDt(state,.1,.2),zero.estimateHyperbolicDt(state,.1),0,
       "Zero viscosity failed to recover Euler CFL.");
  for (double mu : {1e-8,10.0}) {
    const auto op=periodic(3,mu);
    near(op.estimateHyperbolicParabolicDt(state,.1,.2),
        std::min(op.estimateHyperbolicDt(state,.1),op.estimateParabolicDt(state,.2)),0,
        "Combined timestep must take the minimum.");
  }
  for (double bad : {0.0,-1.0,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}) {
    invalid([&] { spatial.estimateParabolicDt(state,bad); });
    invalid([&] { spatial.estimateHyperbolicParabolicDt(state,bad,.2); });
  }
  invalid([&] { spatial.estimateParabolicDt(Field3D(4,64,24),.2); });
  auto bad=state; bad.var(0)(0,0)=-1;
  invalid([&] { spatial.estimateParabolicDt(bad,.2); });
  const OrthonormalLegendre3D reference(3);
  const auto rotation=Eigen::AngleAxisd(.43,Eigen::Vector3d(1,2,3).normalized()).toRotationMatrix();
  Eigen::Matrix3d shear;
  shear << 1,.2,.1, .1,1.5,-.2, .05,.15,.8;
  for (const Eigen::Matrix3d& mapping : {Eigen::Matrix3d::Identity().eval(),rotation,shear}) {
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(1,1,1,reference,
        [mapping](double x,double y,double z) { return Eigen::Vector3d(mapping*Eigen::Vector3d(x,y,z)); });
    auto model=std::make_shared<CompressibleNavierStokesDiffusion3D>(EulerEquation3D(1.4),.12,.7);
    BR1ParabolicOperator3D op(reference,mesh,model,std::make_shared<ExtrapolateParabolicBoundary3D>());
    Field3D affineState(5,reference.numNodes(),1);
    const auto uniform=EulerEquation3D(1.4).primitiveToConservative(2,0,0,0,2);
    for (int v=0; v<5; ++v) affineState.var(v).setConstant(uniform(v));
    const Eigen::Matrix3d inverse=mapping.inverse();
    const Eigen::Matrix3d metric=inverse*inverse.transpose();
    const double affineExpected=.2/(.25*.12*256*metric.cwiseAbs().sum());
    near(op.estimateParabolicDt(affineState,.2),affineExpected,2e-15,
         "Viscous CFL must include oblique cross metrics and be rotation invariant.");
  }
}

class TrackingBoundary final : public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override { return "TrackingNSBoundary"; }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&,const Eigen::VectorXd& w,double t) const override {
    gradientTimes.insert(std::llround(t*1e12)); return w;
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D& model,
      const ParabolicFaceGeometry3D&,const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::VectorXd&,double t) const override {
    fluxTimes.insert(std::llround(t*1e12)); return Eigen::VectorXd::Zero(model.numVars());
  }
  mutable std::set<long long> gradientTimes,fluxTimes;
};
class CountingHook final : public HyperbolicStageHook3D {
 public:
  std::string name() const override { return "CountNSStages"; }
  void apply(const DGSpatialOperator3D&,Field3D&) const override { ++count; }
  mutable int count=0;
};
class FailingHook final : public HyperbolicStageHook3D {
 public:
  std::string name() const override { return "IntentionalStageFailure"; }
  void apply(const DGSpatialOperator3D&,Field3D& state) const override {
    state.var(0).setConstant(123);
    throw std::runtime_error("Intentional test failure.");
  }
};

void integratorTests() {
  const std::array<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>,3> methods{{
      std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),
      std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
      std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}};
  const std::array<std::vector<double>,3> stageTimes{{{0,.5,.5,1},{0,1,.5},
      {0,1432997174477.0/9575080441755.0,2526269341429.0/6820363962896.0,
       2006345519317.0/3224310063776.0,2802321613138.0/2924317926251.0}}};
  for (int m=0; m<3; ++m) {
    const auto& method=methods[m];
    const OrthonormalLegendre3D reference(1);
    auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,1,1,1,reference);
    auto equation=std::make_shared<EulerEquation3D>(1.4);
    auto hyperBC=std::make_shared<HyperbolicBoundaryRegistry3D>();
    for (const char* name : {"left","right","bottom","top","back","front"})
      hyperBC->registerBoundary(name,std::make_shared<SupersonicOutflowEulerBoundary3D>());
    auto boundary=std::make_shared<TrackingBoundary>();
    std::set<long long> sourceTimes;
    const SourceTermFunction3D source=[&](const HyperbolicEquation3D&,const Eigen::VectorXd& u,
                                        const Eigen::Vector3d&,double t) {
      sourceTimes.insert(std::llround(t*1e12));
      Eigen::VectorXd s=Eigen::VectorXd::Zero(5); s(4)=u(4); return s;
    };
    DGSpatialOperator3D hyper(reference,mesh,equation,std::make_shared<RusanovFlux3D>(),hyperBC,
        std::make_shared<StandardVolumeIntegral3D>(),source);
    DGHyperbolicParabolicOperator3D op(hyper,std::make_shared<BR1ParabolicOperator3D>(reference,mesh,
        std::make_shared<CompressibleNavierStokesDiffusion3D>(*equation,.1,.72),boundary));
    const auto initial=hyper.sample([&](double,double,double) {
      return equation->primitiveToConservative(1,0,0,0,std::exp(.3));
    });
    auto state=initial;
    CountingHook hook;
    method->step(op,state,.3,.1,hook);
    require(hook.count==static_cast<int>(stageTimes[m].size()),"Incorrect NS stage hook count.");
    for (double c : stageTimes[m]) {
      const auto time=std::llround((.3+.1*c)*1e12);
      require(boundary->gradientTimes.count(time) && boundary->fluxTimes.count(time) && sourceTimes.count(time),
              "NS gradient/flux/source did not receive the RK stage time.");
    }
    DGHyperbolicParabolicSolver3D solver(op,method);
    std::array<double,3> errors{};
    for (int r=0; r<3; ++r) {
      const double dt=.1/std::pow(2,r);
      state=solver.solve(initial,.3,.7,dt);
      errors[r]=std::abs(state.var(4)(0,0)-2.5*std::exp(.7));
    }
    const double observed=std::log(errors[1]/errors[2])/std::log(2.0);
    require(observed>method->order()-.12 && observed<method->order()+.12,"Incorrect NS temporal order.");
    std::cout << method->name() << ": temporal order = " << observed << ", expected = " << method->order() << '\n';
    // Non-integer last step and zero-duration solve must return the right time/state.
    const auto clipped=solver.solve(initial,.3,.335,.02);
    near(clipped.var(4)(0,0),2.5*std::exp(.335),1e-7,"Final timestep was not clipped correctly.");
    same(solver.solve(initial,.3,.3,.1),initial);
    same(solver.solveWithCfl(initial,.3,.3,.1,.1),initial);
    const auto cflSolved=solver.solveWithCfl(initial,.3,.305,.1,.1);
    near(cflSolved.var(4)(0,0),2.5*std::exp(.305),1e-8,"Adaptive CFL solve failed.");
    auto positivity=std::make_shared<EulerPositivityPreservingHook3D>();
    DGHyperbolicParabolicSolver3D limited(op,method,positivity);
    state=initial;
    limited.advanceOneStep(state,.3,.001);
    require(positivity->cumulativeStatistics().stageApplications==static_cast<int>(stageTimes[m].size()),
            "Existing Euler positivity hook was not applied at every NS stage.");
    auto failing=std::make_shared<FailingHook>();
    DGHyperbolicParabolicSolver3D atomic(op,method,failing);
    state=initial;
    bool failed=false;
    try { atomic.advanceOneStep(state,.3,.01); } catch (const std::runtime_error&) { failed=true; }
    require(failed,"Expected stage failure."); same(state,initial);
    for (double dt : {0.0,-.1,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()})
      invalid([&] { method->step(op,state,.3,dt); });
    invalid([&] { solver.solve(initial,.7,.3,.1); });
    invalid([&] { solver.solve(initial,.3,.7,std::numeric_limits<double>::quiet_NaN()); });
    invalid([&] { solver.solveWithCfl(initial,.3,.7,.1,std::numeric_limits<double>::infinity()); });
    invalid([&] { solver.solve(initial,.3,std::numeric_limits<double>::quiet_NaN(),.1); });
    invalid([&] { method->step(op,state,1e20,1e-30); });
    invalid([&] { DGHyperbolicParabolicSolver3D bad(op,nullptr); });
  }
}

void inviscidLimitTests() {
  const auto spatial=periodic(2,0);
  const auto initial=spatial.hyperbolicOperator().sample([](double x,double y,double z) {
    return EulerEquation3D(1.4).primitiveToConservative(2+.1*std::sin(x+y+z),.2,-.1,.3,2);
  });
  auto a=initial,b=initial;
  RK4HyperbolicParabolicIntegrator3D().step(spatial,a,.2,.001);
  RK4Integrator3D().stepHyperbolic(spatial.hyperbolicOperator(),b,.2,.001); same(a,b);
  a=initial; b=initial;
  SSPRK3HyperbolicParabolicIntegrator3D().step(spatial,a,.2,.001);
  SSPRK3Integrator3D().stepHyperbolic(spatial.hyperbolicOperator(),b,.2,.001); same(a,b);
  a=initial; b=initial;
  CarpenterKennedy2N54HyperbolicParabolicIntegrator3D().step(spatial,a,.2,.001);
  CarpenterKennedy2N54Integrator3D().stepHyperbolic(spatial.hyperbolicOperator(),b,.2,.001); same(a,b);
}
}  // namespace

int main() {
  cflTests(); integratorTests(); inviscidLimitTests();
  std::cout << "3D NS CFL/time integration tests passed\n";
}
