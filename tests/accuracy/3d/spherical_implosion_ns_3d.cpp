#include "examples/3d/euler/spherical_implosion_output_3d.hpp"
#include "tests/common/test_utils_3d.hpp"
#include <iostream>

namespace {
using namespace dgsem;using dgsem::test::require;
namespace si=dgsem::examples::spherical_implosion;

si::Parameters constant() {
  si::Parameters p;p.transport="constant";p.problem="uniform";p.referenceRadius=.2;p.heliumFraction=.3;return p;
}
std::vector<si::RadialMixtureState> pointStates(const si::RadialMixtureSolver& solver,const std::function<si::MixturePrimitive(double)>& w) {
  std::vector<si::RadialMixtureState> q;for(double r:solver.radii())q.push_back(solver.physics().conservative(w(r)));return q;
}
void tensorAgreement() {
  for(const auto transport:{"constant","chapman-enskog"}) {
    auto p=constant();p.transport=transport;const si::MixturePhysics physics(p);
    PressureEquilibriumMulticomponentEulerEquation3D eq(Eigen::Vector2d(p.gamma,p.gammaHelium),
      Eigen::Vector2d(p.gasConstant,p.gasConstantHelium),PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact);
    PressureEquilibriumMulticomponentNavierStokesDiffusion3D diffusion(eq,physics.closure());
    const Eigen::Vector3d normal=Eigen::Vector3d(1,2,-3).normalized();
    const double radius=.1,ur=55,dur=650,t=350,dt=27,y=.3,dy=.6,theta=1.03*p.mixtureTheta(y);
    const double rho=p.pressure*theta/(p.mixtureCv(y)*t);
    const Eigen::VectorXd q=eq.primitiveToConservativeWithTheta(ur*normal(0),ur*normal(1),ur*normal(2),p.pressure,
      Eigen::Vector2d(rho*(1-y),rho*y),theta);
    require(std::abs(eq.temperature(q)-t)<1e-11 && std::abs(eq.theta(q)-theta)<1e-14,"Independent theta mapping changed thermodynamics.");
    const auto w=diffusion.gradientVariables(q);
    Eigen::MatrixXd g=Eigen::MatrixXd::Zero(w.size(),3);
    const Eigen::Matrix3d velocityGradient=(ur/radius)*Eigen::Matrix3d::Identity()+(dur-ur/radius)*normal*normal.transpose();
    g.block(1,0,3,3)=velocityGradient;g.row(4)=dt*normal.transpose();g.row(5)=dy*normal.transpose();
    const auto f=diffusion.normalViscousFlux(w,g.col(0),g.col(1),g.col(2),normal);
    si::MixturePrimitive primitive;primitive<<rho,ur,p.pressure,y,theta;
    const auto properties=physics.properties(primitive);
    const double tau=4*properties.dynamicViscosity*(dur-ur/radius)/3;
    const double j=rho*((1-y)*properties.speciesDiffusivities(1)+y*properties.speciesDiffusivities(0))*dy;
    const double energy=ur*tau+properties.thermalConductivity*dt+t*(physics.cp()(1)-physics.cp()(0))*j;
    require((f.head<3>()-tau*normal).norm()<1e-12 && std::abs(f(3)-energy)<1e-10*std::max(1.,std::abs(energy)),
      "Spherical stress/work/conduction/enthalpy differs from Cartesian constitutive tensor.");
    require(std::abs(f(5)-j)<1e-14 && f(4)+f(5)==0 && f(6)==0,"Species balancing or zero theta viscous flux failed.");
  }
}
void sphericalTransport() {
  const auto p=constant();const si::MixturePhysics physics(p);
  const auto thermal=[&](double r) {si::MixturePrimitive w;const double t=300+50*r*r;
    w<<.8,0,.8*p.mixtureCv(.3)*t/p.mixtureTheta(.3),.3,p.mixtureTheta(.3);return w;};
  si::RadialMixtureSolver heat(p,32,thermal);const auto qr=pointStates(heat,thermal);const auto rhs=heat.rhs(qr,false,true);
  for(std::size_t i=0;i<qr.size();++i) {
    require(std::abs(rhs.values[i](1)-6*p.kappa*50)<2e-7,"Spherical heat Laplacian misses 2/r geometry or origin regularity.");
    require(rhs.values[i](4)==0,"Heat flux changed theta.");
  }
  const auto composition=[&](double r) {si::MixturePrimitive w;const double y=.2+.4*r*r,t=300,theta=1.02*p.mixtureTheta(y);
    w<<.8,0,.8*p.mixtureCv(y)*t/theta,y,theta;return w;};
  si::RadialMixtureSolver species(p,32,composition);const auto qs=pointStates(species,composition);const auto srhs=species.rhs(qs,false,true);
  const double massRate=6*.8*p.diffusivity*.4;
  for(std::size_t i=0;i<qs.size();++i) {
    require(std::abs(srhs.values[i](3)-massRate)<1e-12 && srhs.values[i](2)+srhs.values[i](3)==0,
      "Radial species diffusion has wrong sign/geometry or loses total mass.");
    const double expected=300*(physics.cp()(1)-physics.cp()(0))*massRate;
    require(std::abs(srhs.values[i](1)-expected)<2e-7*std::max(1.,std::abs(expected)),"Radial diffusion enthalpy missing or wrong sign.");
    require(srhs.values[i](4)==0,"Species diffusion spuriously reset/diffused theta.");
  }
  const auto linear=[&](double r) {auto w=thermal(r);w(1)=20*r;return w;};
  si::RadialMixtureSolver homologous(p,32,linear);const auto stress=homologous.viscousFluxes(pointStates(homologous,linear));
  for(const auto& f:stress.faces)require(std::abs(f(0))<1e-16,"Homologous u=a*r has spurious deviatoric stress.");
  for(const auto transport:{"constant","chapman-enskog"}) {
    auto parameters=p;parameters.transport=transport;const si::MixturePhysics physical(parameters);double previous=0;
    for(int n:{32,64}) {
      const auto cubic=[&](double r) {auto w=thermal(r);w(1)=2000*r*r*r;return w;};
      si::RadialMixtureSolver solver(parameters,n,cubic);const auto q=pointStates(solver,cubic);const auto result=solver.rhs(q,false,true);
      double error=0,volume=0;
      for(int i=0;i<n-2;++i) {
        const double r=solver.radii()[i],delta=1e-7;
        const double mu=physical.properties(cubic(r)).dynamicViscosity;
        const double derivative=(physical.properties(cubic(r+delta)).dynamicViscosity-
          physical.properties(cubic(r-delta)).dynamicViscosity)/(2*delta);
        const double exact=(8./3)*2000*(r*r*derivative+5*r*mu);
        error+=solver.volumes()[i]*std::pow(result.values[i](0)-exact,2);volume+=solver.volumes()[i];
      }
      error=std::sqrt(error/volume);
      if(previous>0)require(previous/error>3.5,"Variable-viscosity radial curvature term does not converge at second order.");
      previous=error;
    }
  }
}
void thetaAndBalance() {
  auto p=constant();p.problem="smooth-mixture";p.heliumFraction=.4;p.compositionAmplitude=.2;p.temperatureAmplitude=.1;
  p.profileLength=.05;p.endTime=2e-7;
  si::RadialMixtureSolver solver(p,64);solver.advanceTo(p.endTime,.2,.08);
  const si::RadialMixtureState balance=solver.totals()-solver.initialTotals()+solver.integratedOutwardFlux();
  for(int v:{1,2,3})require(std::abs(balance(v))/std::max(1.,std::abs(solver.initialTotals()(v)))<1e-12,
    "Radial NS species/energy budget fails with physical transport.");
  const auto fixed=[&](double r) {auto w=solver.physics().upstream();w(1)=-20*r;w(4)=2.7;return w;};
  si::RadialMixtureSolver constantTheta(p,32,fixed);const auto result=constantTheta.rhs(pointStates(constantTheta,fixed));
  for(const auto& q:result.values)require(q(4)==0,"Constant theta is being transported as spherical conservative density.");
  double previous=0;
  for(int n:{32,64}) {
    auto inv=p;inv.transport="inviscid";
    const auto varying=[&](double r) {auto w=solver.physics().upstream();w(1)=20*r;w(4)=2.7+3*r*r;return w;};
    si::RadialMixtureSolver adv(inv,n,varying);const auto rhs=adv.rhs(pointStates(adv,varying));
    double error=0,volume=0;
    for(int i=2;i<n-2;++i){const double r=adv.radii()[i];error+=adv.volumes()[i]*std::pow(rhs.values[i](4)+120*r*r,2);volume+=adv.volumes()[i];}
    error=std::sqrt(error/volume);if(previous>0)require(previous/error>3.2,"Advective theta lost spatial consistency.");previous=error;
  }
}
void coarseReflection() {
  si::Parameters p;p.transport="chapman-enskog";p.referenceRadius=.4064;p.endTime=.0002;
  double previousFinal=0;
  for(int n:{64,128}) {
    si::RadialMixtureSolver solver(p,n);
    solver.advanceTo(.00005);
    auto w=solver.primitives();
    const auto incoming=si::frontRadii(solver.radii(),si::observables(w),p.shockRadius);
    require(incoming.inward>0 && incoming.inward<p.shockRadius && incoming.outward==0,
      "Pre-focus background has wrong wave direction.");
    solver.advanceTo(.000125);w=solver.primitives();
    const double centralPressure=w.front()(2);
    const auto reflected=si::frontRadii(solver.radii(),si::observables(w),p.shockRadius);
    require(centralPressure>5*p.pressure && reflected.outward>0,"Coarse spherical shock did not compress/reflect at the center.");
    solver.advanceTo(p.endTime);w=solver.primitives();
    const auto late=si::frontRadii(solver.radii(),si::observables(w),p.shockRadius);
    require(late.outward>reflected.outward && w.front()(2)<centralPressure,
      "Reflected shock did not expand or central pressure did not relax.");
    const auto balance=(solver.totals()-solver.initialTotals()+solver.integratedOutwardFlux()).eval();
    for(int v:{1,2,3})require(std::abs(balance(v))/std::max(1.,std::abs(solver.initialTotals()(v)))<2e-12,
      "Species/energy budget failed through coarse focusing/reflection.");
    if(previousFinal>0)require(std::abs(late.outward-previousFinal)<4*p.referenceRadius/(n/2),"Two coarse reflected front positions disagree excessively.");
    previousFinal=late.outward;
  }
}
std::shared_ptr<si::Reference> table(si::Parameters p) {
  auto t=std::make_shared<si::Reference>();t->parameters=p;t->version=2;t->times={0,p.endTime};
  si::RadialMixtureSolver solver(p,64);t->radii=solver.radii();t->mixtureValues=solver.primitives();
  solver.advanceTo(p.endTime,.2,.08);const auto final=solver.primitives();t->mixtureValues.insert(t->mixtureValues.end(),final.begin(),final.end());
  t->shockRadii={0,0};t->coarseShockRadii={0,0};t->inwardRadii={0,0};t->outwardRadii={0,0};return t;
}
void mpiNS(const MPIEnvironment& mpi) {
  auto p=constant();p.referenceRadius=.3048;p.problem="smooth-mixture";p.compositionAmplitude=.1;p.temperatureAmplitude=.05;p.endTime=2e-7;
  const auto t=table(p);const double start=p.endTime*.25;const si::Problem problem(t,.1016,start);
  const OrthonormalLegendre3D ref(2);const int k=4;
  const auto mesh=[&](int rank,int ranks){return buildStaticLocalCartesianMesh3D(-.1016,.1016,-.1016,.1016,-.1016,.1016,k,k,k,ref,StaticElementPartition3D(k,k,k,rank,ranks));};
  const auto local=mesh(mpi.rank(),mpi.size()),whole=mesh(0,1);const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  const auto s=si::makeSystem(ref,local,problem),serial=si::makeSystem(ref,whole,problem);
  require(bool(s.br1)&&bool(s.coupled),"Physical transport did not enable BR1.");
  auto u=s.spatial->sample([&](double x,double y,double z)->Eigen::VectorXd{return problem.initial({x,y,z});});
  auto all=serial.spatial->sample([&](double x,double y,double z)->Eigen::VectorXd{return problem.initial({x,y,z});});
  const auto initial=s.spatial->sample([&](double x,double y,double z)->Eigen::VectorXd{return problem.background({x,y,z},start);});
  for(int v=0;v<7;++v)require((u.var(v)-initial.var(v)).isZero(0),"Pre-evolved full state is not the initial state.");
  const auto rhs=s.coupled->computeRHSWithMPIInterfaceFaces(u,start,local,exchange),srhs=serial.coupled->computeRHS(all,start);
  double difference=0;
  for(int v=0;v<7;++v)for(int e=0;e<u.numElements();++e)difference=std::max(difference,
    (rhs.var(v).col(e)-srhs.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff()/std::max(1.,srhs.var(v).cwiseAbs().maxCoeff()));
  require(mpiAllReduceMax(difference,mpi.communicator())<3e-11,"Spherical full NS serial/MPI RHS mismatch.");
  const auto d=si::analyze(problem,s,u,start,si::blending(s,u,local,exchange),local,exchange);
  require(d.rms.maxCoeff()<1e-9 && d.yRms<1e-14 && d.thetaRms<1e-14 && d.coreVolume>0 &&
    std::abs(d.corePressure-d.referenceCorePressure)<1e-8,"Reference offset/composition/theta/core diagnostics inconsistent.");
  for(int v:{3,4,5})require(std::abs(d.rate(v)+d.outward(v))/std::max({1.,std::abs(d.rate(v)),std::abs(d.outward(v))})<1e-11,
    "Full NS open mass/energy flux budget failed.");
  auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>();
  DGHyperbolicParabolicSolver3D solver(*s.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
  DGHyperbolicParabolicSolver3D serialSolver(*serial.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
  require(std::isfinite(solver.estimateGlobalParabolicDt(u,.1,mpi.communicator())),"Parabolic CFL inactive.");
  solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,start,1e-9,local,exchange);serialSolver.advanceOneStepWithRetry(all,start,1e-9);
  difference=0;
  for(int v=0;v<7;++v)for(int e=0;e<u.numElements();++e)difference=std::max(difference,
    (u.var(v).col(e)-all.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff()/std::max(1.,all.var(v).cwiseAbs().maxCoeff()));
  require(mpiAllReduceMax(difference,mpi.communicator())<3e-13,"Full NS serial/MPI RK mismatch.");
}
} // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try{tensorAgreement();sphericalTransport();thetaAndBalance();coarseReflection();mpiNS(mpi);
    if(mpi.isRoot())std::cout<<"Spherical mixture NS stress/curvature/conduction/diffusion/enthalpy/theta/MPI checks passed.\n";return 0;
  }catch(const std::exception& e){std::cerr<<"Spherical NS regression: "<<e.what()<<'\n';return 1;}
}
