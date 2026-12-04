#include "examples/3d/navier_stokes/concentric_shock_bubble_3d.hpp"
#include "tests/common/test_utils_3d.hpp"
#include <iostream>

namespace {
using namespace dgsem;using dgsem::test::require;
namespace si=dgsem::examples::spherical_implosion;
si::Parameters parameters() {
  si::Parameters p;p.problem="concentric-bubble";p.referenceRadius=.4064;p.endTime=2e-6;return p;
}
void perturbationGeometry() {
  si::BubblePerturbationOptions options;options.enabled=true;
  for(int degree:{2,4,8,40,64}) {
    options.degree=degree;
    const si::SphericalBubblePerturbation shape(.0254,options),same(.0254,options);
    require(shape.coefficients()==same.coefficients(),"Seed does not reproduce spherical-harmonic coefficients.");
    double mean=0,square=0,cube=0,weight=0;Eigen::Vector3d center=Eigen::Vector3d::Zero();
    for(const auto& q:shape.angularQuadrature()) {
      const double f=shape.field(q.direction),r=shape.radius(q.direction)/.0254;
      mean+=q.weight*f;square+=q.weight*f*f;cube+=q.weight*r*r*r;weight+=q.weight;
      center+=q.weight*std::pow(r,4)*q.direction;
      require(std::abs(f-shape.field(-q.direction))<2e-12,"Perturbation breaks central inversion symmetry.");
      require(std::abs(f)<=shape.fieldBound()*(1+1e-12),"Spherical-harmonic radius bound is invalid.");
    }
    require(std::abs(weight-1)<2e-13 && std::abs(mean)<2e-13 && std::abs(square-1)<2e-12,
      "Spherical-harmonic mean/RMS normalization is incorrect.");
    require(std::abs(cube-1)<2e-12 && center.norm()<2e-12,
      "Perturbation changes exact initial bubble volume or centroid.");
  }
  options.degree=4;const si::SphericalBubblePerturbation shape(.0254,options);
  ++options.seed;const si::SphericalBubblePerturbation different(.0254,options);
  require(shape.coefficients()!=different.coefficients(),"Different perturbation seeds give identical geometry.");
  options.amplitude=0;const si::SphericalBubblePerturbation zero(.0254,options);
  require(!zero.active() && zero.radius(Eigen::Vector3d::UnitX())==.0254,"Zero perturbation does not recover a sphere.");
}
void radialInitialization() {
  auto p=parameters();p.mach=1;const si::MixturePhysics physics(p);
  // Non-aligned cuts exercise exact shell volume averaging at both interfaces.
  p.bubbleRadius=.02617;
  for(int cells:{37,64}) {
    si::RadialMixtureSolver solver(p,cells);
    require(std::abs(solver.totals()(3)/si::analyticHeliumMass(p)-1)<2e-14,"Radial bubble initialization loses helium mass.");
    for(const auto& w:solver.primitives()) {
      require(std::abs(w(2)/p.pressure-1)<5e-15 && std::abs(si::mixtureTemperature(p,w)/p.temperature-1)<5e-15,
        "Cut shells do not preserve initial pressure and temperature.");
    }
    const auto before=solver.states();solver.advanceTo(2e-6);
    for(std::size_t i=0;i<before.size();++i)require((solver.states()[i]-before[i]).norm()<1e-8,
      "Inviscid resting spherical contact is not stationary.");
  }
  p.transport="chapman-enskog";
  si::RadialMixtureSolver transport(p,64);transport.advanceTo(2e-7);
  const auto balance=(transport.totals()-transport.initialTotals()+transport.integratedOutwardFlux()).eval();
  for(int v:{1,2,3})require(std::abs(balance(v))/std::max(1.,std::abs(transport.initialTotals()(v)))<2e-12,
    "Pure-platform spherical NS reference loses species or total energy.");
  require(transport.rejected()==0,"Small pure-platform reference unexpectedly needs retries.");
  auto bad=p;bad.bubbleRadius=p.shockRadius;bool rejected=false;
  try{bad.validate();}catch(const std::invalid_argument&){rejected=true;}
  require(rejected,"Bubble overlapping initial shock was accepted.");
}
void waveClassification() {
  auto p=parameters();si::MixturePhysics physics(p);std::vector<double> r;std::vector<si::MixturePrimitive> w;
  for(int i=0;i<1000;++i){r.push_back((i+.5)*.0001);w.push_back(physics.initial(r.back()));}
  const auto b=si::bubbleProfile(p,r,w);
  require(b.hasInterface && std::abs(b.radius-p.bubbleRadius)<.0001 && std::abs(b.incident-p.shockRadius)<.0001 &&
    std::abs(b.incidentMach-p.mach)<1e-12 && b.transmitted==0 && b.outward==0,"Initial incident/material candidates confused.");
  auto he=p;he.problem="implosion";he.heliumFraction=1;const si::MixturePhysics helium(he);
  for(std::size_t i=0;i<r.size();++i) {
    w[i]=r[i]<.015?helium.upstream():r[i]<p.bubbleRadius?helium.downstream():physics.upstream();
    if(r[i]>=p.bubbleRadius){w[i](1)=helium.downstream()(1);w[i](2)=helium.downstream()(2);}
  }
  const auto transmitted=si::bubbleProfile(p,r,w);
  require(std::abs(transmitted.transmitted-.015)<.0001 && transmitted.incident==0,
    "Helium transmitted shock was assigned to the incident air branch.");
  p.mach=1;physics=si::MixturePhysics(p);for(std::size_t i=0;i<r.size();++i)w[i]=physics.initial(r[i]);
  const auto stationary=si::bubbleProfile(p,r,w);
  require(stationary.incident==0 && stationary.transmitted==0 && stationary.outward==0,
    "A pressure-balanced material interface was classified as a shock.");
}
std::shared_ptr<si::Reference> table(si::Parameters p) {
  auto t=std::make_shared<si::Reference>();t->parameters=p;t->version=3;t->times={0,p.endTime};
  si::RadialMixtureSolver solver(p,64);t->radii=solver.radii();t->mixtureValues=solver.primitives();
  solver.advanceTo(p.endTime);const auto final=solver.primitives();t->mixtureValues.insert(t->mixtureValues.end(),final.begin(),final.end());
  for(auto* v:{&t->shockRadii,&t->coarseShockRadii,&t->inwardRadii,&t->outwardRadii,&t->coarseInwardRadii,&t->coarseOutwardRadii})*v={p.shockRadius,p.shockRadius};
  return t;
}
void perturbedThreeDimensional(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(3);const int k=6;const double half=.1016;
  const auto mesh=[&](int rank,int size){return buildStaticLocalCartesianMesh3D(-half,half,-half,half,-half,half,
      k,k,k,ref,StaticElementPartition3D(k,k,k,rank,size));};
  const auto local=mesh(mpi.rank(),mpi.size()),whole=mesh(0,1);
  const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  si::BubblePerturbationOptions options;options.enabled=true;
  for(bool viscous:{false,true}) {
    auto p=parameters();p.transport=viscous?"chapman-enskog":"inviscid";p.mach=viscous?1.68:1;
    const auto t=table(p);const si::Problem problem(t,half,-1,.0127,options),sphere(t,half,-1);
    auto u=si::sampleConcentricBubble(problem,ref,local.mesh()),all=si::sampleConcentricBubble(problem,ref,whole.mesh());
    auto spherical=si::sampleConcentricBubble(sphere,ref,local.mesh());
    auto offOptions=options;offOptions.enabled=false;
    const si::Problem disabled(t,half,-1,.0127,offOptions);
    const auto off=si::sampleConcentricBubble(disabled,ref,local.mesh());
    double altered=0,mass=0;Eigen::Vector3d center=Eigen::Vector3d::Zero();
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const double weight=ref.weights()(q)*local.mesh().jacobians()(q,e);const auto state=si::stateAt(u,q,e);
      mass+=weight*state(5);center+=weight*state(5)*Eigen::Vector3d(local.mesh().x()(q,e),local.mesh().y()(q,e),local.mesh().z()(q,e));
      altered=std::max(altered,std::abs(state(5)-spherical.var(5)(q,e)));
      for(int v=0;v<7;++v)require(off.var(v)(q,e)==spherical.var(v)(q,e),"Perturbation off changed the legacy initial state.");
      if(!viscous)require(std::abs(problem.equation().pressure(state)/p.pressure-1)<3e-14 &&
          std::abs(problem.equation().temperature(state)/p.temperature-1)<3e-14,"Perturbed cut subcells lose pressure/temperature equilibrium.");
    }
    mass=mpiAllReduceSum(mass,mpi.communicator());
    for(int v=0;v<3;++v)center(v)=mpiAllReduceSum(center(v),mpi.communicator());
    require(mpiAllReduceMax(altered,mpi.communicator())>1e-6,"Interface perturbation was erased during initial projection.");
    require(std::abs(mass/si::analyticHeliumMass(p)-1)<.01 && center.norm()/mass<1e-14,
      "Perturbed coarse projection has excessive helium mass error or an off-centre bubble.");
    auto s=si::makeSystem(ref,local,problem),serial=si::makeSystem(ref,whole,problem);
    const auto rhs=s.coupled?s.coupled->computeRHSWithMPIInterfaceFaces(u,0,local,exchange):
        s.spatial->computeHyperbolicRHSWithMPIInterfaceFaces(u,0,local,exchange);
    const auto srhs=serial.coupled?serial.coupled->computeRHS(all,0):serial.spatial->computeHyperbolicRHS(all,0);
    double difference=0;
    for(int v=0;v<7;++v)for(int e=0;e<u.numElements();++e)difference=std::max(difference,
      (rhs.var(v).col(e)-srhs.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff()/std::max(1.,srhs.var(v).cwiseAbs().maxCoeff()));
    require(mpiAllReduceMax(difference,mpi.communicator())<3e-11,"Perturbed NS/Euler RHS differs between serial and MPI.");
    if(!viscous) {
      const double speed=std::sqrt(p.gammaHelium*p.gasConstantHelium*p.temperature),rho=p.density();
      const double scale[]={rho*speed,rho*speed,rho*speed,p.pressure*p.mixtureTheta(0),rho,rho,p.mixtureTheta(0)};
      for(int v=0;v<7;++v)require(rhs.var(v).cwiseAbs().maxCoeff()*(2*half/k)/(scale[v]*speed)<3e-12,
        "Resting perturbed contact is not stationary in Cartesian DGSEM.");
    }
    auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,1e-7);
    if(viscous) {
      DGHyperbolicParabolicSolver3D solver(*s.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
      solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,0,1e-9,local,exchange);
    } else {
      DGSolver3D solver(*s.spatial,std::make_shared<SSPRK3Integrator3D>(),hook);
      solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,1e-9,local,exchange);
    }
    const auto alpha=si::blending(s,u,local,exchange);const auto d=si::analyze(problem,s,u,1e-9,alpha,local,exchange);
    require(d.minimum.minCoeff()>0 && std::abs(d.integral(5)/mass-1)<3e-11,"Perturbed stage lost positivity or helium mass.");
    bool rejected=false;
    try{const si::Problem invalid(t,half,p.endTime*.25,.0127,options);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected,"A pre-evolved spherical reference silently erased the perturbation.");
  }
}
void threeDimensional(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(3);const int k=4;const double half=.1016;
  const auto mesh=[&](int rank,int size){return buildStaticLocalCartesianMesh3D(-half,half,-half,half,-half,half,k,k,k,ref,StaticElementPartition3D(k,k,k,rank,size));};
  const auto local=mesh(mpi.rank(),mpi.size()),whole=mesh(0,1);const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  for(const bool viscous:{false,true}) {
    auto p=parameters();p.mach=viscous?1.68:1;p.transport=viscous?"chapman-enskog":"inviscid";
    const auto t=table(p);const si::Problem problem(t,half,-1);
    if(!viscous)for(int i=0;i<100;++i) {
      const auto w=t->evaluateMixture(p.bubbleRadius*(.8+.4*i/99),p.endTime*.5);
      require(std::abs(w(2)/p.pressure-1)<2e-14 && std::abs(si::mixtureTemperature(p,w)/p.temperature-1)<2e-14,
        "Reference interpolation creates a fictitious temperature/pressure disturbance at a stationary contact.");
    }
    auto s=si::makeSystem(ref,local,problem),serial=si::makeSystem(ref,whole,problem);
    auto u=si::sampleConcentricBubble(problem,ref,local.mesh()),all=si::sampleConcentricBubble(problem,ref,whole.mesh());
    const auto rhs=s.coupled?s.coupled->computeRHSWithMPIInterfaceFaces(u,0,local,exchange):s.spatial->computeHyperbolicRHSWithMPIInterfaceFaces(u,0,local,exchange);
    const auto srhs=serial.coupled?serial.coupled->computeRHS(all,0):serial.spatial->computeHyperbolicRHS(all,0);
    double difference=0,mass=0;Eigen::Vector3d center=Eigen::Vector3d::Zero();
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const auto state=si::stateAt(u,q,e);const double w=ref.weights()(q)*local.mesh().jacobians()(q,e);
      mass+=w*state(5);center+=w*state(5)*Eigen::Vector3d(local.mesh().x()(q,e),local.mesh().y()(q,e),local.mesh().z()(q,e));
      if(!viscous)require(std::abs(problem.equation().pressure(state)/p.pressure-1)<1e-14 &&
        std::abs(problem.equation().temperature(state)/p.temperature-1)<1e-14,"3D cut subcells lose pressure/temperature equilibrium.");
    }
    for(int v=0;v<7;++v)for(int e=0;e<u.numElements();++e)difference=std::max(difference,
      (rhs.var(v).col(e)-srhs.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff()/std::max(1.,srhs.var(v).cwiseAbs().maxCoeff()));
    require(mpiAllReduceMax(difference,mpi.communicator())<2e-11,"Concentric full NS RHS differs between serial and MPI.");
    mass=mpiAllReduceSum(mass,mpi.communicator());for(int v=0;v<3;++v)center(v)=mpiAllReduceSum(center(v),mpi.communicator());
    require(std::abs(mass/si::analyticHeliumMass(p)-1)<.002 && center.norm()/mass<1e-15,
      "Coarse spherical projection loses excessive helium mass or reflection symmetry.");
    if(!viscous) {
      const double speed=std::sqrt(p.gammaHelium*p.gasConstantHelium*p.temperature),rho=p.density();
      const double scale[]={rho*speed,rho*speed,rho*speed,p.pressure*p.mixtureTheta(0),rho,rho,p.mixtureTheta(0)};
      for(int v=0;v<7;++v)require(rhs.var(v).cwiseAbs().maxCoeff()*(2*half/k)/(scale[v]*speed)<1e-12,
        "DG resting spherical contact RHS exceeds roundoff relative to its acoustic scale.");
    }
    auto hook=std::make_shared<PressureEquilibriumPositivityHook3D>(0,1e-12,1e-12,1e-12,1e-7);
    if(viscous) {
      DGHyperbolicParabolicSolver3D solver(*s.coupled,std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),hook);
      solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u,0,1e-9,local,exchange);
    } else {
      DGSolver3D solver(*s.spatial,std::make_shared<SSPRK3Integrator3D>(),hook);
      solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(u,0,1e-9,local,exchange);
    }
    const auto alpha=si::blending(s,u,local,exchange);const auto d=si::analyze(problem,s,u,1e-9,alpha,local,exchange);
    const auto rays=si::sampleRays(problem,u,ref,local,k,129,mpi);
    const auto b=si::analyzeBubble(problem,u,alpha,ref,local,rays,d,1e-9,mpi);
    require(b.validRays==26 && b.yMin>=0 && b.yMax<=1 && std::abs(b.referenceHeliumMass/si::analyticHeliumMass(p)-1)<1e-12,
      "Bubble composition/interface/reference-mass diagnostics are inconsistent.");
    for(int v:{3,4,5})require(std::abs(d.rate(v)+d.outward(v))/std::max({1.,std::abs(d.rate(v)),std::abs(d.outward(v))})<3e-11,
      "Concentric species/energy open-boundary instantaneous budget failed.");
    require(std::abs(d.integral(5)/mass-1)<1e-10,"Stage positivity lost global helium mass.");
    // Pre-evolved mapping preserves the independently evolved theta instead of
    // reimposing theta(Y), including states intentionally out of closure.
    auto independent=*t;for(auto& w:independent.mixtureValues)w(4)*=1.001;
    const si::Problem pre(std::make_shared<si::Reference>(independent),half,p.endTime*.25);
    const auto preState=si::sampleConcentricBubble(pre,ref,local.mesh());
    for(int e=0;e<preState.numElements();++e)for(int q=0;q<ref.numNodes();++q)
      require(preState.var(6)(q,e)>=1.001*p.mixtureTheta(1)*(1-1e-14),"Reference projection reset independent theta.");
  }
}
} // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try{perturbationGeometry();radialInitialization();waveClassification();threeDimensional(mpi);perturbedThreeDimensional(mpi);
    if(mpi.isRoot())std::cout<<"Concentric shell mass / pressure balance / wave classification / switchable spherical perturbation / full NS MPI checks passed.\n";return 0;
  }catch(const std::exception& e){std::cerr<<"Concentric bubble regression: "<<e.what()<<'\n';return 1;}
}
