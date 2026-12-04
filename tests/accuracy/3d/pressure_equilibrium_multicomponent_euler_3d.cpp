#include "tests/common/test_utils_3d.hpp"
#include "dgsem/equations/2d/pressure_equilibrium_multicomponent_euler_2d.hpp"
#include "dgsem/equations/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/pressure_equilibrium_multicomponent_euler_3d.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

namespace {
using namespace dgsem;
using dgsem::test::require;
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
const Eigen::Vector2d gammas(1.4,5.0/3.0),gasConstants(287,2077);

void near(double value,double expected,double tolerance,const char* message) {
  require(std::isfinite(value) && std::isfinite(expected) &&
      std::abs(value-expected)<=tolerance*(1+std::abs(expected)),message);
}
void vectorNear(const Eigen::VectorXd& value,const Eigen::VectorXd& expected,double tolerance,const char* message) {
  require(value.size()==expected.size() && value.allFinite() && expected.allFinite(),message);
  require((value-expected).cwiseAbs().maxCoeff()<=tolerance*(1+expected.cwiseAbs().maxCoeff()),message);
}
template<class F> void failure(F&& function,const char* message) {
  bool caught=false;
  try { function(); } catch(const std::exception&) { caught=true; }
  require(caught,message);
}
Eigen::VectorXd lift(const Eigen::VectorXd& state) {
  Eigen::VectorXd value=Eigen::VectorXd::Zero(state.size()+1);
  value.head<2>()=state.head<2>();value.tail(state.size()-2)=state.tail(state.size()-2);return value;
}
Eigen::VectorXd rotate(const Eigen::VectorXd& state,const Eigen::Matrix3d& r) {
  Eigen::VectorXd result=state;result.head<3>()=r*state.head<3>();return result;
}

void thermodynamics() {
  const Equation eq(gammas,gasConstants);
  require(eq.numVars()==7 && eq.numConservativeVars()==6 && eq.thetaIndex()==6 &&
      eq.partialDensityIndex(0)==4 && eq.partialDensityIndex(1)==5,"Seven-variable model ordering mismatch.");
  require(dynamic_cast<const NonconservativeEquation3D*>(static_cast<const HyperbolicEquation3D*>(&eq)),
      "Pressure-equilibrium model must expose the nonconservative interface.");
  const double p=1e5,t=p/(1.29*287),rhoHe=p/(2077*t);
  for(const auto& partial:std::vector<Eigen::Vector2d>{{1.29,0},{0,rhoHe},{.4,.02},{.01,.2}}) {
    const auto q=eq.primitiveToConservative(25,-3,9,p,partial);
    const auto primitive=eq.conservativeToPrimitive(q);
    const double rho=partial.sum(),theta=partial.dot(eq.heatCapacitiesCv())/partial.dot(gasConstants);
    near(eq.density(q),rho,1e-14,"Mixture density mismatch.");
    near(eq.theta(q),theta,1e-14,"Thermodynamic theta initialization mismatch.");
    near(eq.totalEnergy(q),p*theta+.5*rho*(25*25+3*3+9*9),2e-14,"Total energy omitted the z kinetic energy.");
    near(eq.pressure(q),p,2e-14,"p_theta closure mismatch.");
    near(eq.equationOfStatePressure(q),p,5e-14,"Initial EOS pressure mismatch.");
    near(eq.pressureClosureMismatch(q),0,2e-9,"Consistent initialization has a pressure mismatch.");
    near(eq.temperature(q),p/partial.dot(gasConstants),2e-14,"Temperature must use composition/internal energy.");
    near(eq.massFractions(q).sum(),1,1e-14,"Mass fractions do not sum to one.");
    near(eq.mixtureGasConstant(q),partial.dot(gasConstants)/rho,2e-14,"Mixture gas constant mismatch.");
    near(eq.mixtureHeatCapacityCv(q),partial.dot(eq.heatCapacitiesCv())/rho,2e-14,"Mixture cv mismatch.");
    near(eq.mixtureHeatCapacityCp(q),partial.dot(eq.heatCapacitiesCp())/rho,2e-14,"Mixture cp mismatch.");
    near(eq.mixtureGamma(q),partial.dot(eq.heatCapacitiesCp())/partial.dot(eq.heatCapacitiesCv()),2e-14,"Mixture gamma mismatch.");
    vectorNear(primitive.head<3>(),Eigen::Vector3d(25,-3,9),1e-14,"Velocity roundtrip mismatch.");
    vectorNear(eq.primitiveToConservativeWithTheta(primitive(0),primitive(1),primitive(2),primitive(3),
        primitive.segment(4,2),primitive(6)),q,2e-14,"Full primitive roundtrip reset theta.");
    require(eq.isAdmissible(q,0,1e-12),"Pure/mixed admissible state was rejected.");
    for(int i=0;i<2;++i) if(partial(i)==0) require(q(4+i)==0,"Missing component must stay exactly zero.");
  }
  const auto air=eq.primitiveToConservative(0,0,0,p,Eigen::Vector2d(1.29,0));
  const auto helium=eq.primitiveToConservative(0,0,0,p,Eigen::Vector2d(0,rhoHe));
  near(eq.theta(air),2.5,1e-14,"Pure air theta mismatch.");near(eq.theta(helium),1.5,1e-14,"Pure helium theta mismatch.");
  near(eq.temperature(air),eq.temperature(helium),2e-14,"Air/helium common initial temperature mismatch.");
  require(!eq.isAdmissible(air,1e-14,1e-12),"Positive species floor must exclude exact absent species.");
  const auto tiny=eq.primitiveToConservative(0,0,0,1e-8,Eigen::Vector2d(5e-13,0));
  require(eq.isAdmissible(tiny,0,1e-12) && !eq.isAdmissible(tiny,0,1e-12,1e-12,1e-12),"Total-density floor mismatch.");

  auto off=eq.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(.8,.05));
  const auto original=off;const double temperature=eq.temperature(off),mixtureGamma=eq.mixtureGamma(off);
  off(6)*=1.3;
  near(eq.pressure(off),2/1.3,2e-14,"Pressure must use transported theta.");
  near(eq.temperature(off),temperature,2e-14,"Changing only theta must not change caloric temperature.");
  near(eq.equationOfStatePressure(off),2,2e-14,"EOS pressure must be evaluated separately from theta pressure.");
  near(eq.pressureClosureMismatch(off),2-2/1.3,5e-14,"Signed closure diagnostic mismatch.");
  near(eq.mixtureGamma(off),mixtureGamma,2e-14,"Mixture gamma must not be reset from transported theta.");
  near(eq.soundSpeed(off),std::sqrt(mixtureGamma*eq.pressure(off)/eq.density(off)),2e-14,"Reference/2D acoustic closure mismatch.");
  require(std::abs(eq.mixtureGamma(off)-(1+1/eq.theta(off)))>.01,"Off-closure state must distinguish the two gamma definitions.");
  const auto primitive=eq.conservativeToPrimitive(off);
  vectorNear(eq.primitiveToConservativeWithTheta(primitive(0),primitive(1),primitive(2),primitive(3),primitive.segment(4,2),primitive(6)),off,2e-14,
      "Off-closure roundtrip replaced theta with its mixture value.");
  require(original(6)!=off(6),"Off-closure test is trivial.");

  const Equation three((Eigen::Vector3d()<<1.4,5.0/3.0,1.1).finished(),(Eigen::Vector3d()<<287,2077,56.9).finished());
  const auto threeState=three.primitiveToConservative(.2,-.1,.7,3,Eigen::Vector3d(1,0,.1));
  require(three.numVars()==8 && three.thetaIndex()==7 && three.isAdmissible(threeState,0,1e-12),"Component-count generic pressure-equilibrium layout failed.");
}

void fluxesAndDimensions() {
  const Equation eq(gammas,gasConstants);
  const auto q=eq.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(.8,.05));
  const Eigen::Vector3d velocity(.4,-.3,.2),normal(.7,-1.2,.9);
  const double rho=eq.density(q),un=velocity.dot(normal),p=2;
  Eigen::VectorXd expected(7);
  expected.head<3>()=rho*un*velocity+p*normal;
  expected(3)=(eq.totalEnergy(q)+p)*un;
  expected.segment<2>(4)=un*Eigen::Vector2d(.8,.05);expected(6)=0;
  vectorNear(eq.normalFlux(q,normal),expected,1e-14,"Three-dimensional conservative flux mismatch.");
  vectorNear(eq.normalFlux(q,normal),normal(0)*eq.fluxX(q)+normal(1)*eq.fluxY(q)+normal(2)*eq.fluxZ(q),1e-14,"Directional flux decomposition mismatch.");
  for(const auto& n:std::vector<Eigen::Vector3d>{Eigen::Vector3d::UnitX(),Eigen::Vector3d::UnitY(),Eigen::Vector3d::UnitZ(),normal})
    require(eq.normalFlux(q,n)(6)==0,"Theta must have exactly zero conservative flux in every direction.");
  vectorNear(eq.normalFlux(q,Eigen::Vector3d::Zero()),Eigen::VectorXd::Zero(7),0,"Zero normal must give zero flux.");
  const auto bounds=eq.waveSpeedBounds(q,q,normal);
  near(bounds.first,un-normal.norm()*eq.soundSpeed(q),2e-14,"Lower acoustic bound mismatch.");
  near(bounds.second,un+normal.norm()*eq.soundSpeed(q),2e-14,"Upper acoustic bound mismatch.");
  const auto opposite=eq.waveSpeedBounds(q,q,-normal);
  near(opposite.first,-bounds.second,2e-14,"Reversed-normal lower bound mismatch.");
  near(opposite.second,-bounds.first,2e-14,"Reversed-normal upper bound mismatch.");
  near(eq.maxWaveSpeed(q,q,normal),std::max(std::abs(bounds.first),std::abs(bounds.second)),2e-14,"Maximum wave speed mismatch.");
  near(eq.maxWaveSpeed(q,q,3*normal),3*eq.maxWaveSpeed(q,q,normal),2e-14,"Metric-scaled wave speed mismatch.");
  const Eigen::Matrix3d rotation=Eigen::AngleAxisd(.73,Eigen::Vector3d(1,2,3).normalized()).toRotationMatrix();
  vectorNear(eq.normalFlux(rotate(q,rotation),rotation*normal),rotate(expected,rotation),3e-14,"Flux is not rotationally covariant.");

  const Equation swapped(gammas.reverse().eval(),gasConstants.reverse().eval());
  const auto sw=swapped.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(.05,.8));
  auto fluxExpected=expected;std::swap(fluxExpected(4),fluxExpected(5));
  vectorNear(swapped.normalFlux(sw,normal),fluxExpected,2e-14,"Species permutation changed physical flux.");

  const PressureEquilibriumMulticomponentEulerEquation2D eq2(gammas,gasConstants);
  const auto q2=eq2.primitiveToConservativeWithTheta(.4,-.3,2,Eigen::Vector2d(.8,.05),2.1);
  const auto q3=eq.primitiveToConservativeWithTheta(.4,-.3,0,2,Eigen::Vector2d(.8,.05),2.1);
  vectorNear(q3,lift(q2),2e-14,"Planar state is not the existing 2D model's embedding.");
  vectorNear(eq.fluxX(q3),lift(eq2.fluxX(q2)),2e-14,"2D x-flux reduction mismatch.");
  vectorNear(eq.fluxY(q3),lift(eq2.fluxY(q2)),2e-14,"2D y-flux reduction mismatch.");
  near(eq.pressure(q3),eq2.pressure(q2),2e-14,"2D pressure reduction mismatch.");
  near(eq.temperature(q3),eq2.temperature(q2),2e-14,"2D temperature reduction mismatch.");
  near(eq.soundSpeed(q3),eq2.soundSpeed(q2),2e-14,"2D wave-speed reduction mismatch.");

  Eigen::VectorXd oneGamma(1),oneR(1);oneGamma<<1.4;oneR<<287;
  const Equation one(oneGamma,oneR);const EulerEquation3D single(1.4);
  const auto a=one.primitiveToConservative(.4,-.3,.2,2,(Eigen::VectorXd(1)<<.85).finished());
  const auto b=single.primitiveToConservative(.85,.4,-.3,.2,2);
  const auto f=one.normalFlux(a,normal),g=single.normalFlux(b,normal);
  vectorNear(f.head<3>(),g.segment<3>(1),2e-14,"Single-component momentum flux reduction mismatch.");
  near(f(3),g(4),2e-14,"Single-component energy flux reduction mismatch.");near(f(4),g(0),2e-14,"Single-component mass flux reduction mismatch.");
  near(one.soundSpeed(a),single.soundSpeed(b),2e-14,"Single-component acoustic reduction mismatch.");
}

void thetaProducts() {
  for(const auto selector:{PressureEquilibriumThetaInterfaceSpeed3D::kArithmeticMean,PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact}) {
    const Equation eq(gammas,gasConstants,selector);
    const auto air=eq.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(1,0));
    const auto helium=eq.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(0,.2));
    const NonconservativeEquation3D& productEquation=eq;
    auto dx=Eigen::VectorXd::Constant(7,.8).eval(),dy=Eigen::VectorXd::Constant(7,-.7).eval(),dz=Eigen::VectorXd::Constant(7,.4).eval();
    dx(6)=.7;dy(6)=-1.2;dz(6)=.9;
    const auto product=productEquation.nonconservativeVolumeProduct(air,dx,dy,dz);
    near(product(6),.4*.7+.3*1.2+.2*.9,1e-14,"Theta volume product must include z and have the PDE-left sign.");
    require(product.head(6).isZero(0),"Theta product changed conservative equations.");
    dx(6)=dy(6)=dz(6)=0;
    require(eq.nonconservativeVolumeProduct(air,dx,dy,dz).isZero(0),"Constant theta was changed by velocity/composition gradients.");
    for(const auto& n:std::vector<Eigen::Vector3d>{{.7,-1.2,.9},{-.7,1.2,-.9},{0,0,2},{0,0,-2},{1,0,0}}) {
      const double un=Eigen::Vector3d(.4,-.3,.2).dot(n);
      const auto f=productEquation.nonconservativeInterfaceFluctuation(air,helium,n);
      near(f(6),un*(un<0 ? eq.theta(helium)-eq.theta(air):0),3e-14,"Upwind theta fluctuation mismatch.");
      require(f.head(6).isZero(0),"Interface product changed conservative variables.");
      vectorNear(eq.nonconservativeInterfaceFluctuation(air,helium,3*n),3*f,3e-14,"Theta interface metric scaling mismatch.");
    }
    const auto faster=eq.primitiveToConservative(-.6,.2,.7,3,Eigen::Vector2d(1,0));
    require(eq.nonconservativeInterfaceFluctuation(air,faster,{.3,-.2,.8}).isZero(0),"Constant theta changed across a velocity/pressure jump.");
    require(eq.nonconservativeInterfaceFluctuation(air,helium,Eigen::Vector3d::Zero()).isZero(0),"Zero-normal theta fluctuation mismatch.");
    double speed=123;
    require(!eq.tryHLLCContactWaveSpeed(air,helium,Eigen::Vector3d::Zero(),speed) && speed==0,"Zero-normal contact speed must be unavailable.");
    const Eigen::Vector3d n(.7,-1.2,.9);double reverse=0,scaled=0;
    require(eq.tryHLLCContactWaveSpeed(faster,helium,n,speed) &&
        eq.tryHLLCContactWaveSpeed(helium,faster,-n,reverse) &&
        eq.tryHLLCContactWaveSpeed(faster,helium,3*n,scaled),"Contact speed unavailable for admissible states.");
    near(reverse,-speed,3e-14,"HLLC contact-speed orientation mismatch.");near(scaled,speed,3e-14,"HLLC contact speed must use the unit normal.");
    const Eigen::Matrix3d r=Eigen::AngleAxisd(.41,Eigen::Vector3d(2,-1,1).normalized()).toRotationMatrix();
    vectorNear(eq.nonconservativeInterfaceFluctuation(rotate(faster,r),rotate(helium,r),r*n),
        eq.nonconservativeInterfaceFluctuation(faster,helium,n),3e-14,"Theta product is not rotationally invariant.");
  }
  const PressureEquilibriumMulticomponentEulerEquation2D eq2(gammas,gasConstants,PressureEquilibriumThetaInterfaceSpeed2D::kHLLCContact);
  const Equation eq3(gammas,gasConstants,PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact);
  const auto a2=eq2.primitiveToConservative(-10,2,1.2e5,Eigen::Vector2d(1.29,0));
  const auto b2=eq2.primitiveToConservative(25,-3,1e5,Eigen::Vector2d(0,.178));
  vectorNear(eq3.nonconservativeInterfaceFluctuation(lift(a2),lift(b2),{-.3,.7,0}),
      lift(eq2.nonconservativeInterfaceFluctuation(a2,b2,{-.3,.7})),1e-13,"Planar HLLC theta fluctuation differs from 2D.");
}

void continuumContact() {
  // Independently differentiate an exact constant-p/velocity translating
  // contact field. This checks the seven-equation continuum model, not DG
  // pressure preservation (that needs the subsequent spatial assembly).
  const Equation eq(gammas,gasConstants);const Eigen::Vector3d velocity(.4,-.3,.2),x(.13,-.21,.32);
  const double time=.17,p=1.2,h=1e-5;
  auto values=[&](const Eigen::Vector3d& point,double t) {
    const Eigen::Vector3d y=point-t*velocity;
    Eigen::Vector2d partial(1+.1*std::sin(y.dot(Eigen::Vector3d(1,2,3))),.2+.03*std::cos(y.dot(Eigen::Vector3d(-2,1,1))));
    const double theta=2+.05*std::sin(y.dot(Eigen::Vector3d(2,-1,3)));
    return eq.primitiveToConservativeWithTheta(velocity(0),velocity(1),velocity(2),p,partial,theta);
  };
  const auto q=values(x,time);
  const Eigen::VectorXd qt=(values(x,time+h)-values(x,time-h))/(2*h);
  std::vector<Eigen::VectorXd> derivatives(3);Eigen::VectorXd residual=qt;
  for(int d=0;d<3;++d) {
    const Eigen::Vector3d offset=h*Eigen::Vector3d::Unit(d),normal=Eigen::Vector3d::Unit(d);
    const auto left=values(x-offset,time),right=values(x+offset,time);
    derivatives[d]=(right-left)/(2*h);
    residual+=(eq.normalFlux(right,normal)-eq.normalFlux(left,normal))/(2*h);
  }
  residual+=eq.nonconservativeVolumeProduct(q,derivatives[0],derivatives[1],derivatives[2]);
  require(residual.cwiseAbs().maxCoeff()<5e-9,"The full three-dimensional translating contact does not satisfy the model PDE.");
}

void invalidStatesAndAssemblyGuard() {
  const Equation eq(gammas,gasConstants);const double nan=std::numeric_limits<double>::quiet_NaN();
  const auto good=eq.primitiveToConservative(.4,-.3,.2,2,Eigen::Vector2d(.8,.05));
  for(auto bad:std::vector<Eigen::VectorXd>{Eigen::VectorXd::Zero(2),Eigen::VectorXd::Zero(7),good}) {
    if(bad.size()==7 && bad(6)>0) bad(4)=-.01;
    require(!eq.isAdmissible(bad,0,1e-12),"Invalid composition/shape was admitted.");
    failure([&] { eq.pressure(bad); },"Invalid physical pressure evaluation accepted.");
  }
  for(int index:{0,3,4,6}) {
    auto bad=good;bad(index)=nan;
    require(!eq.isAdmissible(bad,0,1e-12),"Nonfinite state admitted.");
    failure([&] { eq.fluxZ(bad); },"Nonfinite flux state accepted.");
  }
  for(int index:{3,6}) {
    auto bad=good;bad(index)=0;
    require(!eq.isAdmissible(bad,0,1e-12),"Nonpositive energy/theta admitted.");
    failure([&] { eq.pressure(bad); },"Nonpositive energy/theta accepted by pressure closure.");
  }
  failure([&] { eq.velocity(Eigen::VectorXd::Zero(1)); },"Short state must throw before Eigen head access.");
  failure([&] { eq.partialDensityIndex(-1); },"Negative component index accepted.");
  failure([&] { eq.partialDensityIndex(2); },"Out-of-range component index accepted.");
  failure([&] { eq.normalFlux(good,{nan,0,0}); },"Nonfinite normal accepted.");
  failure([&] { eq.nonconservativeVolumeProduct(good,Eigen::VectorXd::Zero(2),good,good); },"Wrong derivative shape accepted.");
  failure([&] { eq.primitiveToConservative(0,0,0,1,Eigen::Vector2d(0,0)); },"Vacuum mixture accepted.");
  failure([&] { eq.primitiveToConservativeWithTheta(0,0,0,1,Eigen::Vector2d(1,0),0); },"Zero supplied theta accepted.");
  failure([&] { eq.primitiveToConservative(nan,0,0,1,Eigen::Vector2d(1,0)); },"Nonfinite primitive velocity accepted.");
  failure([&] { Equation(Eigen::VectorXd(),Eigen::VectorXd()); },"Empty property arrays accepted.");
  failure([&] { Equation(Eigen::Vector2d(1,1.4),gasConstants); },"gamma<=1 accepted.");
  failure([&] { Equation(gammas,Eigen::Vector2d(287,0)); },"R<=0 accepted.");
  failure([&] { Equation(gammas,Eigen::Vector2d(287,nan)); },"Nonfinite properties accepted.");
  failure([&] { Equation(gammas,gasConstants,static_cast<PressureEquilibriumThetaInterfaceSpeed3D>(-1)); },"Invalid interface-speed selector accepted.");
  require(!eq.isAdmissible(good,-1,1e-12) && !eq.isAdmissible(good,0,0) && !eq.isAdmissible(good,0,1e-12,nan),"Invalid floors accepted.");
  const OrthonormalLegendre3D ref(2);
  auto mesh=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,1,1,1,ref,CartesianPeriodicFaces3D{true,true,true});
  failure([&] { DGSpatialOperator3D(ref,mesh,std::make_shared<Equation>(eq),std::make_shared<RusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),std::make_shared<StandardVolumeIntegral3D>()); },
      "Conservative-only spatial assembly silently omitted theta transport.");
}
}  // namespace

int main() {
  try {
    thermodynamics();fluxesAndDimensions();thetaProducts();continuumContact();invalidStatesAndAssemblyGuard();
    std::cout<<"Pressure-equilibrium Euler3D equation/thermodynamics regression passed (7 variables for air/helium).\n";
    return 0;
  } catch(const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
