#include "tests/common/test_utils_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Geometry>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace dgsem;
using dgsem::test::require;
const EulerEquation3D equation(1.4);
constexpr double mu=.04, pr=.72;

void near(double value,double expected,double tolerance,const char* message) {
  require(std::isfinite(value) && std::isfinite(expected) && std::abs(value-expected)<tolerance,message);
}
void vectorNear(const Eigen::VectorXd& value,const Eigen::VectorXd& expected,double tolerance,const char* message) {
  require(value.size()==expected.size() && value.allFinite() && expected.allFinite() &&
      (value-expected).cwiseAbs().maxCoeff()<tolerance,message);
}
template<class Function> void invalid(Function&& function) {
  bool caught=false;
  try { function(); } catch (const std::invalid_argument&) { caught=true; }
  require(caught,"Expected invalid wall configuration to be rejected.");
}
double maximum(const Field3D& field) {
  double result=0;
  for (int v=0; v<field.numVars(); ++v) {
    require(field.var(v).allFinite(),"Non-finite wall result.");
    result=std::max(result,field.var(v).cwiseAbs().maxCoeff());
  }
  return result;
}
Eigen::VectorXd node(const Field3D& state,int q,int e) {
  Eigen::VectorXd result(state.numVars());
  for (int v=0; v<state.numVars(); ++v) result(v)=state.var(v)(q,e);
  return result;
}
std::shared_ptr<CompressibleNavierStokesDiffusion3D> model(double viscosity=mu) {
  return std::make_shared<CompressibleNavierStokesDiffusion3D>(equation,viscosity,pr);
}
Eigen::Matrix3d rotation() {
  return Eigen::AngleAxisd(.63,Eigen::Vector3d(1,2,-1).normalized()).toRotationMatrix();
}

class ScalarTestModel final : public CompressibleViscousDiffusionModel3D {
 public:
  int numVars() const noexcept override { return 1; }
  int numGradientVars() const noexcept override { return 1; }
  std::string name() const override { return "UnsupportedScalarWallTestModel"; }
  int velocityXGradientIndex() const noexcept override { return 0; }
  int velocityYGradientIndex() const noexcept override { return 0; }
  int velocityZGradientIndex() const noexcept override { return 0; }
  int temperatureGradientIndex() const noexcept override { return 0; }
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& w) const override { return w; }
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd&,const Eigen::VectorXd& x,
      const Eigen::VectorXd&,const Eigen::VectorXd&) const override { return x; }
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd& y,const Eigen::VectorXd&) const override { return y; }
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd&,const Eigen::VectorXd&,
      const Eigen::VectorXd&,const Eigen::VectorXd& z) const override { return z; }
  double maxDiffusivity(const Eigen::VectorXd&) const override { return 1; }
  void validateForEquation(const HyperbolicEquation3D&) const override {}
};

void traceTests() {
  auto diffusion=model();
  ParabolicFaceGeometry3D face;
  face.coordinate={.2,.3,.4}; face.outwardNormal=Eigen::Vector3d(1,2,-2)/3;
  const Eigen::Vector3d velocity(.3,-.1,.05);
  Eigen::VectorXd w(5); w<<2,.7,-.4,.2,1.3;
  Eigen::Matrix<double,5,3> gradient;
  gradient << .1,.2,.3, .3,-.4,.2, .7,.6,-.1, -.2,.8,-.3, -.4,.8,1.1;
  const Eigen::Matrix3d g=gradient.block<3,3>(1,0);
  const Eigen::Matrix3d stress=mu*(g+g.transpose()-(2.0/3)*g.trace()*Eigen::Matrix3d::Identity());
  const Eigen::Vector3d traction=stress*face.outwardNormal;
  for (bool isothermal : {false,true}) {
    std::shared_ptr<ParabolicBoundaryCondition3D> wall;
    if (isothermal) wall=std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(velocity,1.8);
    else wall=std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>(velocity);
    auto expected=w; expected.segment<3>(1)=velocity;
    if (isothermal) expected(4)=1.8;
    vectorNear(wall->boundaryGradientVariables(*diffusion,face,w,.2),expected,1e-15,
               "Wall trace must impose velocity/temperature, not ghost reflection.");
    Eigen::VectorXd expectedFlux(5);
    expectedFlux<<0,traction,velocity.dot(traction)+(isothermal ? diffusion->thermalConductivity()*
        gradient.row(4).dot(face.outwardNormal) : 0);
    const auto flux=wall->normalViscousFlux(*diffusion,face,w,gradient.col(0),gradient.col(1),gradient.col(2),.2);
    vectorNear(flux,expectedFlux,3e-15,"Wrong 3D wall traction, heat flux or mechanical work.");
    near(flux(0),0,1e-30,"Wall has viscous mass diffusion.");
    auto reversed=face; reversed.outwardNormal*=-1;
    vectorNear(wall->normalViscousFlux(*diffusion,reversed,w,gradient.col(0),gradient.col(1),gradient.col(2)),
        -expectedFlux,3e-15,"Reversing the normal did not reverse wall flux.");
    auto scaled=face; scaled.outwardNormal*=7;
    vectorNear(wall->normalViscousFlux(*diffusion,scaled,w,gradient.col(0),gradient.col(1),gradient.col(2)),
        expectedFlux,3e-15,"Wall flux is per unit normal; surface J is applied by BR1 once.");
    // Rotation covariance checks all six shear derivatives and the third velocity.
    const auto r=rotation();
    auto rotatedFace=face; rotatedFace.coordinate=r*face.coordinate; rotatedFace.outwardNormal=r*face.outwardNormal;
    auto rotatedW=w; rotatedW.segment<3>(1)=r*w.segment<3>(1);
    Eigen::Matrix<double,5,3> rotatedGradient;
    rotatedGradient.row(0)=gradient.row(0)*r.transpose();
    rotatedGradient.block<3,3>(1,0)=r*g*r.transpose();
    rotatedGradient.row(4)=gradient.row(4)*r.transpose();
    std::shared_ptr<ParabolicBoundaryCondition3D> rotatedWall;
    if (isothermal) rotatedWall=std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(Eigen::Vector3d(r*velocity),1.8);
    else rotatedWall=std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>(Eigen::Vector3d(r*velocity));
    auto rotatedExpected=expectedFlux; rotatedExpected.segment<3>(1)=r*traction;
    vectorNear(rotatedWall->normalViscousFlux(*diffusion,rotatedFace,rotatedW,
        rotatedGradient.col(0),rotatedGradient.col(1),rotatedGradient.col(2)),rotatedExpected,5e-15,
        "Wall flux is not rotation covariant.");
    vectorNear(wall->normalViscousFlux(*model(0),face,w,gradient.col(0),gradient.col(1),gradient.col(2)),
        Eigen::VectorXd::Zero(5),1e-30,"Zero viscosity wall flux is not zero.");
  }
  NoSlipAdiabaticWallNavierStokesBoundary3D stationary;
  near(stationary.normalViscousFlux(*diffusion,face,w,gradient.col(0),gradient.col(1),gradient.col(2))(4),
      0,1e-30,"Static adiabatic wall must have exactly zero energy flux.");
  const WallVelocityFunction3D vf=[velocity](const Eigen::Vector3d& x,double t) {
    return Eigen::Vector3d((1+x(0)+t)*velocity);
  };
  const WallTemperatureFunction3D tf=[](const Eigen::Vector3d& x,double t) { return 1+x(1)+2*t; };
  NoSlipIsothermalWallNavierStokesBoundary3D callback(vf,tf);
  for (double time : {.1,.2}) {
    const auto trace=callback.boundaryGradientVariables(*diffusion,face,w,time);
    vectorNear(trace.segment<3>(1),vf(face.coordinate,time),1e-15,"Velocity callback ignored position/time.");
    near(trace(4),tf(face.coordinate,time),1e-15,"Temperature callback ignored position/time.");
  }
  ParabolicBoundaryRegistry3D registry{{"wall",std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>()}};
  face.boundaryName="wall";
  vectorNear(registry.boundaryGradientVariables(*diffusion,face,w),stationary.boundaryGradientVariables(*diffusion,face,w),
      1e-30,"Registry changed wall traces.");
  const double nan=std::numeric_limits<double>::quiet_NaN();
  invalid([&] { NoSlipAdiabaticWallNavierStokesBoundary3D bad(Eigen::Vector3d(nan,0,0)); });
  for (double temperature : {0.,-1.,nan,std::numeric_limits<double>::infinity()})
    invalid([&] { NoSlipIsothermalWallNavierStokesBoundary3D bad(temperature); });
  invalid([&] { NoSlipAdiabaticWallNavierStokesBoundary3D bad(WallVelocityFunction3D{}); });
  invalid([&] { NoSlipIsothermalWallNavierStokesBoundary3D bad(vf,WallTemperatureFunction3D{}); });
  for (bool badTemperature : {false,true}) {
    NoSlipIsothermalWallNavierStokesBoundary3D bad(
        badTemperature ? vf : WallVelocityFunction3D([nan](const Eigen::Vector3d&,double) { return Eigen::Vector3d(nan,0,0); }),
        badTemperature ? WallTemperatureFunction3D([nan](const Eigen::Vector3d&,double) { return nan; }) : tf);
    invalid([&] { bad.boundaryGradientVariables(*diffusion,face,w); });
  }
  auto badFace=face; badFace.outwardNormal.setZero();
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,badFace,w); });
  badFace=face; badFace.outwardNormal(1)=nan;
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,badFace,w); });
  badFace=face; badFace.coordinate(0)=nan;
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,badFace,w); });
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,face,w,nan); });
  NoSlipAdiabaticWallNavierStokesBoundary3D normalMotion(face.outwardNormal);
  invalid([&] { normalMotion.boundaryGradientVariables(*diffusion,face,w); });
  auto invalidW=w; invalidW(4)=-1;
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,face,invalidW); });
  invalid([&] { stationary.boundaryGradientVariables(*diffusion,face,Eigen::VectorXd::Zero(4)); });
  auto badDerivative=gradient.col(0).eval(); badDerivative(1)=nan;
  invalid([&] { stationary.normalViscousFlux(*diffusion,face,w,badDerivative,gradient.col(1),gradient.col(2)); });
  invalid([&] { stationary.normalViscousFlux(*diffusion,face,w,Eigen::VectorXd::Zero(4),gradient.col(1),gradient.col(2)); });
  invalid([&] { stationary.validateForDiffusion(ScalarTestModel{}); });
  invalid([&] { callback.validateForDiffusion(ScalarTestModel{}); });
}

CurvilinearHexMapping3D channelMapping(bool rotated,bool curved) {
  const Eigen::Matrix3d r=rotated ? rotation() : Eigen::Matrix3d::Identity();
  return [r,curved](double xi,double eta,double zeta) {
    const double x=.5*(xi+1),y=.5*(eta+1),z=.5*(zeta+1);
    const double bump=x*(1-x)*z*(1-z);
    return Eigen::Vector3d(r*Eigen::Vector3d(x,y+(curved ? .25*bump+.1*y*(1-y)*bump : 0),z));
  };
}
std::shared_ptr<HyperbolicBoundaryRegistry3D> hyperWalls() {
  auto registry=std::make_shared<HyperbolicBoundaryRegistry3D>();
  for (const char* name : {"bottom","top","left","right","back","front"})
    registry->registerBoundary(name,std::make_shared<SlipWallEulerBoundary3D>());
  return registry;
}
DGSpatialOperator3D hyper(const OrthonormalLegendre3D& reference,std::shared_ptr<Mesh3D> mesh,bool split) {
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  return {reference,mesh,std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),hyperWalls(),volume};
}
Field3D arbitraryState(const DGSpatialOperator3D& spatial) {
  auto state=spatial.sample([](double x,double y,double z) {
    return equation.primitiveToConservative(2+.1*std::sin(x+2*y-z),.2+.03*std::sin(y),
        -.1+.02*std::cos(x+z),.1+.04*std::sin(x-y),2+.1*std::cos(2*x-y+z));
  });
  for (int e=0; e<state.numElements(); ++e) state.var(4).col(e).array()+=.01*(e%3);
  return state;
}
double integral(const OrthonormalLegendre3D& reference,const Mesh3D& mesh,const Field3D& field,int v) {
  double result=0;
  for (int e=0; e<mesh.numElements(); ++e)
    result+=(reference.weights().array()*mesh.jacobians().col(e).array()*field.var(v).col(e).array()).sum();
  return result;
}
ParabolicFaceGeometry3D geometry(const OrthonormalLegendre3D& reference,const Mesh3D& mesh,
                               const BoundaryFaceCache3D& face,int a) {
  const int row=face.localFace*reference.numFaceNodes()+a,e=face.element;
  ParabolicFaceGeometry3D result;
  result.boundaryName=face.boundaryName; result.element=e; result.localFace=face.localFace; result.localNode=a;
  result.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
  result.surfaceJacobian=mesh.faceJacobians()(row,e);
  result.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
  return result;
}
double boundaryEnergy(const BR1ParabolicOperator3D& br1,const Field3D& state,const ParabolicGradient3D& gradient,double time) {
  const auto w=br1.computeGradientVariables(state);
  double energy=0;
  for (const auto& face : br1.meshCache().boundaryFaces) {
    if (face.boundaryName.rfind("mpi_",0)==0) continue;
    for (int a=0; a<br1.numFaceNodes(); ++a) {
      const int q=br1.reference().faceNodeIndices()(face.localFace,a),e=face.element;
      const auto geo=geometry(br1.reference(),br1.mesh(),face,a);
      const auto flux=br1.parabolicBoundary().normalViscousFlux(br1.diffusion(),geo,node(w,q,e),
          node(gradient.dWdx(),q,e),node(gradient.dWdy(),q,e),node(gradient.dWdz(),q,e),time);
      energy+=br1.reference().faceWeights()(a)*geo.surfaceJacobian*flux(4);
    }
  }
  return energy;
}
std::shared_ptr<ParabolicBoundaryCondition3D> channelWalls(bool curved,bool isothermal) {
  const auto r=rotation();
  const WallVelocityFunction3D velocity=[r,curved](const Eigen::Vector3d& p,double time) {
    const Eigen::Vector3d x=r.transpose()*p;
    const double a=.15*(1+time),b=-.08*(1+.5*time);
    const double dx=curved ? .25*(1-2*x(0))*x(2)*(1-x(2)) : 0;
    const double dz=curved ? .25*x(0)*(1-x(0))*(1-2*x(2)) : 0;
    return Eigen::Vector3d(r*Eigen::Vector3d(a,dx*a+dz*b,b));
  };
  if (isothermal) return std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(velocity,
      WallTemperatureFunction3D([](const Eigen::Vector3d& p,double time) { return 1.1+.01*p.squaredNorm()+.02*time; }));
  return std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>(velocity);
}

void analyticSteadyTests() {
  for (int degree : {2,3,4}) for (bool rotated : {false,true}) for (bool couette : {false,true}) {
    const OrthonormalLegendre3D reference(degree);
    const Eigen::Matrix3d r=rotated ? rotation() : Eigen::Matrix3d::Identity();
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(2,2,2,reference,channelMapping(rotated,false),
        CartesianPeriodicFaces3D{true,false,true});
    auto registry=std::make_shared<ParabolicBoundaryRegistry3D>();
    const Eigen::Vector3d speed(.2,0,-.1);
    registry->registerBoundary("bottom",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(1));
    registry->registerBoundary("top",std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(
        couette ? Eigen::Vector3d(r*speed) : Eigen::Vector3d::Zero(),couette ? 1 : 1.2));
    auto br1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,model(),registry);
    const double kappa=model()->thermalConductivity();
    for (bool split : {false,true}) {
      auto h=hyper(reference,mesh,split);
      DGHyperbolicParabolicOperator3D spatial(h,br1);
      const auto initial=h.sample([&](double x,double y,double z) {
        const double height=(r.transpose()*Eigen::Vector3d(x,y,z))(1);
        const double temperature=couette ? 1+mu*speed.squaredNorm()/(2*kappa)*height*(1-height) : 1+.2*height;
        const Eigen::Vector3d velocity=couette ? Eigen::Vector3d(r*(height*speed)) : Eigen::Vector3d::Zero();
        return equation.primitiveToConservative(2/temperature,velocity(0),velocity(1),velocity(2),2);
      });
      require(maximum(spatial.computeRHS(initial))<3e-10,"Wall conduction/Couette steady balance failed (including viscous heating).");
      for (auto rk : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
          std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
          std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
        auto final=initial;
        DGHyperbolicParabolicSolver3D(spatial,rk).advanceOneStep(final,.1,1e-4);
        require(maximum(final-initial)<3e-13,"RK destroyed the analytic thermal wall balance.");
      }
    }
  }
}

void serialBalances() {
  const OrthonormalLegendre3D reference(3);
  for (bool curved : {false,true}) for (int mode : {0,1,2}) {
    const auto periodic=mode==0 ? CartesianPeriodicFaces3D{} : CartesianPeriodicFaces3D{true,false,true};
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(3,2,2,reference,channelMapping(true,curved),periodic);
    std::shared_ptr<ParabolicBoundaryCondition3D> wall=std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>();
    if (mode) wall=channelWalls(curved,mode==2);
    auto br1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,model(),wall);
    for (bool split : {false,true}) {
      auto h=hyper(reference,mesh,split);
      DGHyperbolicParabolicOperator3D spatial(h,br1);
      const auto state=arbitraryState(h);
      const auto rhs=spatial.computeRHS(state,.2);
      near(integral(reference,*mesh,rhs,0),0,3e-12,"Impermeable NS walls leak mass.");
      const double energy=boundaryEnergy(*br1,state,br1->computeGradient(state,.2),.2);
      near(integral(reference,*mesh,rhs,4),energy,2e-11,"Full NS energy does not equal boundary heat/work.");
      if (mode==0) near(energy,0,1e-30,"Closed static adiabatic cavity has energy flux.");
      else require(std::abs(energy)>1e-5,"Wall test did not excite nonzero work/heat.");
      auto final=state;
      DGHyperbolicParabolicSolver3D(spatial,std::make_shared<RK4HyperbolicParabolicIntegrator3D>())
          .advanceOneStep(final,.2,1e-5);
      (void)maximum(final);
      near(integral(reference,*mesh,final,0),integral(reference,*mesh,state,0),3e-13,"RK wall mass balance failed.");
      if (mode==0) near(integral(reference,*mesh,final,4),integral(reference,*mesh,state,4),3e-13,"RK closed cavity energy balance failed.");
    }
  }
}

void stageTimeTests() {
  const OrthonormalLegendre3D reference(3);
  auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,2,2,2,reference,
      CartesianPeriodicFaces3D{true,false,true});
  for (auto rk : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
      std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
      std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
    std::vector<double> calls;
    auto wall=std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(
        WallVelocityFunction3D([](const Eigen::Vector3d&,double time) { return Eigen::Vector3d(.1*(1+time),0,0); }),
        WallTemperatureFunction3D([&](const Eigen::Vector3d&,double time) { calls.push_back(time); return 1+.01*time; }));
    auto h=hyper(reference,mesh,true);
    DGHyperbolicParabolicOperator3D spatial(h,std::make_shared<BR1ParabolicOperator3D>(reference,mesh,model(),wall));
    auto state=h.sample([](double,double,double) { return equation.primitiveToConservative(2,0,0,0,2); });
    constexpr double time=.17,dt=1e-4;
    DGHyperbolicParabolicSolver3D(spatial,rk).advanceOneStep(state,time,dt);
    std::vector<double> fractions{0,.5,1};
    if (rk->name().find("2N54")!=std::string::npos) fractions={0,
        1432997174477.0/9575080441755.0,2526269341429.0/6820363962896.0,
        2006345519317.0/3224310063776.0,2802321613138.0/2924317926251.0};
    require(!calls.empty(),"Wall callbacks were not called in RK stages.");
    for (double fraction : fractions) {
      bool found=false;
      for (double t : calls) if (std::abs(t-(time+fraction*dt))<1e-15) found=true;
      require(found,"Wall temperature callback missed an RK stage time.");
    }
    for (double t : calls) {
      bool found=false;
      for (double fraction : fractions) if (std::abs(t-(time+fraction*dt))<1e-15) found=true;
      require(found,"Wall callback evaluated at an incorrect RK stage time.");
    }
  }
}

double localDifference(const Field3D& actual,const Field3D& expected,const StaticLocalMesh3D& local) {
  double result=0;
  for (int v=0; v<actual.numVars(); ++v) {
    require(actual.var(v).allFinite() && expected.var(v).allFinite(),"Nonfinite MPI wall comparison.");
    for (int e=0; e<actual.numElements(); ++e)
      result=std::max(result,(actual.var(v).col(e)-expected.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff());
  }
  return result;
}
void mpiTests(const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();
  const OrthonormalLegendre3D reference(3);
  for (bool curved : {false,true}) for (int mode : {0,1,2}) {
    const auto periodic=mode==0 ? CartesianPeriodicFaces3D{} : CartesianPeriodicFaces3D{true,false,true};
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(3,2,2,reference,channelMapping(true,curved),periodic);
    const StaticElementPartition3D partition(3,2,2,mpi.rank(),mpi.size());
    const auto local=buildStaticLocalCurvilinearHexMesh3D(3,2,2,reference,partition,channelMapping(true,curved),periodic);
    const MPIInterfaceExchangeCache3D exchange(local,reference,comm);
    std::shared_ptr<ParabolicBoundaryCondition3D> wall=std::make_shared<NoSlipAdiabaticWallNavierStokesBoundary3D>();
    if (mode) wall=channelWalls(curved,mode==2);
    auto sb=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,model(),wall);
    auto mb=std::make_shared<BR1ParabolicOperator3D>(reference,local,model(),wall);
    for (bool split : {false,true}) {
      auto sh=hyper(reference,mesh,split),mh=hyper(reference,local.meshPtr(),split);
      DGHyperbolicParabolicOperator3D serial(sh,sb),parallel(mh,mb);
      const auto global=arbitraryState(sh),state=extractLocalField3D(global,local);
      const auto sg=sb->computeGradient(global,.2);
      const auto mg=mb->computeGradientWithMPIInterfaceFaces(state,.2,local,exchange);
      for (const auto pair : {std::make_pair(&mg.dWdx(),&sg.dWdx()),std::make_pair(&mg.dWdy(),&sg.dWdy()),
                             std::make_pair(&mg.dWdz(),&sg.dWdz())})
        require(mpiAllReduceMax(localDifference(*pair.first,*pair.second,local),comm)<3e-12,"MPI wall gradient differs from serial.");
      const auto rhs=parallel.computeRHSWithMPIInterfaceFaces(state,.2,local,exchange);
      require(mpiAllReduceMax(localDifference(rhs,serial.computeRHS(global,.2),local),comm)<2e-10,"MPI wall RHS differs from serial.");
      near(mpiAllReduceSum(integral(reference,local.mesh(),rhs,0),comm),0,3e-12,"MPI wall mass leakage.");
      const double boundary=mpiAllReduceSum(boundaryEnergy(*mb,state,mg,.2),comm);
      near(mpiAllReduceSum(integral(reference,local.mesh(),rhs,4),comm),boundary,3e-11,"MPI wall energy/heat/work balance failed.");
      for (auto rk : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
          std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
          std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
        auto expected=global,actual=state;
        DGHyperbolicParabolicSolver3D(serial,rk).advanceOneStep(expected,.2,1e-5);
        DGHyperbolicParabolicSolver3D(parallel,rk).advanceOneStepWithMPIInterfaceFaces(actual,.2,1e-5,local,exchange);
        require(mpiAllReduceMax(localDifference(actual,expected,local),comm)<3e-12,"MPI wall RK step differs from serial.");
      }
    }
    // Single-rank invalid callback must reach all ranks before communication,
    // and a solver failure must leave the caller state unchanged.
    auto badWall=std::make_shared<NoSlipIsothermalWallNavierStokesBoundary3D>(
        WallVelocityFunction3D([](const Eigen::Vector3d&,double) { return Eigen::Vector3d::Zero(); }),
        WallTemperatureFunction3D([&](const Eigen::Vector3d&,double) {
          return mpi.rank()==0 ? -1.0 : 1.0;
        }));
    auto badBr1=std::make_shared<BR1ParabolicOperator3D>(reference,local,model(),badWall);
    auto h=hyper(reference,local.meshPtr(),true);
    DGHyperbolicParabolicOperator3D badSpatial(h,badBr1);
    auto state=h.sample([](double,double,double) { return equation.primitiveToConservative(2,0,0,0,2); });
    const auto saved=state;
    bool failed=false;
    try {
      DGHyperbolicParabolicSolver3D(badSpatial,std::make_shared<RK4HyperbolicParabolicIntegrator3D>())
          .advanceOneStepWithMPIInterfaceFaces(state,0,1e-5,local,exchange);
    } catch (const std::exception&) { failed=true; }
    require(mpiAllReduceMin(failed ? 1.0 : 0.0,comm)==1,"One-rank bad wall callback did not fail collectively.");
    require(maximum(state-saved)==0 && !exchange.exchangeInProgress(),"Failed MPI wall step did not roll back cleanly.");
  }
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    if (mpi.size()==1) { traceTests(); analyticSteadyTests(); serialBalances(); stageTimeTests(); }
    else { require(mpi.size()==4,"Run MPI wall tests with four ranks."); mpiTests(mpi); }
    if (mpi.isRoot()) std::cout << "3D NS wall traces/traction/heat/work/steady balance/RK tests passed (ranks=" << mpi.size() << ")\n";
  } catch (const std::exception& error) {
    std::cerr << "rank " << mpi.rank() << ": " << error.what() << '\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
