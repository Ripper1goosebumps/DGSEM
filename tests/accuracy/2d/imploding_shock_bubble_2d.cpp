#include "examples/2d/navier_stokes/imploding_shock_bubble_output_2d.hpp"
#include "tests/common/test_utils_2d.hpp"
#include <iostream>

namespace ib=dgsem::examples::imploding_bubble_2d;
using dgsem::test::require;

namespace {
void initialPhysics() {
  ib::Parameters p;ib::Problem problem(p);const auto& eq=problem.equation();
  for(int a=0;a<101;++a) {
    const double phi=2*ib::pi*a/101;
    for(double dr:{-.004,0.,.004}) {
      const double r=problem.interfaceRadius(phi)+dr;const auto u=problem.initial(r*std::cos(phi),r*std::sin(phi));
      require(std::abs(eq.pressure(u)/p.pressure-1)<3e-15,"Material layer is not pressure balanced.");
      require(std::abs(eq.temperature(u)/p.temperature-1)<3e-15,"Material layer is not temperature balanced.");
      require(u(3)>=0&&u(4)>=0,"Initial partial densities are negative.");
      if(dr==0)require(std::abs(problem.moleFraction(u)-.5)<2e-14,"Prescribed perturbed interface is not XHe=0.5.");
    }
    const double r=.08;const auto u=problem.initial(r*std::cos(phi),r*std::sin(phi));
    const double ur=eq.velocityX(u)*std::cos(phi)+eq.velocityY(u)*std::sin(phi);
    const double ut=-eq.velocityX(u)*std::sin(phi)+eq.velocityY(u)*std::cos(phi);
    require(ur<0&&std::abs(ut)<1e-12,"Initial shock flow is not purely inward.");
  }
  // Rankine-Hugoniot conservation in the shock-attached frame.
  const double d=problem.shockSpeed(),rho0=problem.airDensity(),rho1=problem.postDensity();
  const double w0=-d,w1=problem.postVelocity()-d,p1=problem.postPressure();
  require(std::abs(rho0*w0/(rho1*w1)-1)<5e-15,"Initial shock violates mass RH relation.");
  require(std::abs((p.pressure+rho0*w0*w0)/(p1+rho1*w1*w1)-1)<5e-15,"Initial shock violates momentum RH relation.");
  require(std::abs((p.gammaAir/(p.gammaAir-1)*p.pressure/rho0+.5*w0*w0)/
      (p.gammaAir/(p.gammaAir-1)*p1/rho1+.5*w1*w1)-1)<5e-15,"Initial shock violates energy RH relation.");
  ib::RadialReservoirBoundary boundary(problem);
  for(const Eigen::Vector2d point:{Eigen::Vector2d(.15,.04),Eigen::Vector2d(-.15,.04),Eigen::Vector2d(.04,-.15)}) {
    dgsem::HyperbolicFaceGeometry2D face;face.coordinate=point;
    face.outwardNormal=std::abs(point.x())>.1?Eigen::Vector2d(std::copysign(1.,point.x()),0):Eigen::Vector2d(0,-1);
    const auto u=problem.reservoir(point.x(),point.y());const auto exterior=boundary.exteriorState(eq,face,u,0.);
    require((exterior-u).norm()/u.norm()<2e-14,"Radial reservoir does not preserve its matching state.");
  }
  auto bad=p;bad.shockRadius=bad.bubbleRadius;bool caught=false;
  try{ib::Problem rejected(bad);}catch(const std::invalid_argument&){caught=true;}
  require(caught,"Overlapping initial bubble and shock were accepted.");
}

void distributedPhysics(const dgsem::MPIEnvironment& mpi) {
  for(const std::string transport:{"inviscid","chapman-enskog"}) {
    ib::Parameters p;p.nx=12;p.ny=12;p.angles=32;p.radialSamples=64;p.transport=transport;
    ib::System system(p,mpi.communicator()),serial(p,MPI_COMM_SELF);
    auto state=system.initialState(),whole=serial.initialState();
    const auto rhs=system.rhs(state,0),reference=serial.rhs(whole,0);
    double difference=0;
    for(const auto& leaf:state.directory().localRecords())for(int v=0;v<6;++v) {
      const double scale=std::max(1.,reference.var(v).cwiseAbs().maxCoeff());
      difference=std::max(difference,(rhs.var(v).col(leaf.ownerLocalIndex)-reference.var(v).col(leaf.cell.rootId())).cwiseAbs().maxCoeff()/scale);
    }
    require(dgsem::mpiAllReduceMax(difference,mpi.communicator())<2e-11,"Cartesian implosion RHS differs between MPI and serial.");
    const auto initial=ib::analyze(system,state,ib::nodalData(system,state));
    double dt=1e-9;system.advance(state,0.,dt,1);
    const auto final=ib::analyze(system,state,ib::nodalData(system,state));
    require(final.minimum[0]>0&&final.minimum[1]>0&&final.minimum[2]>0,"Implosion stage loses positivity.");
    require(final.yMin>=-1e-14&&final.yMax<=1+1e-14,"Implosion stage loses species bounds.");
    require(std::abs(final.integrals(4)/initial.integrals(4)-1)<2e-12,"A step loses helium mass despite zero helium at the farfield.");
    require(std::hypot(final.heliumX,final.heliumY)<1e-12,"Symmetric implosion develops a spurious helium centroid shift.");
    if(transport=="inviscid") {
      const auto before=state.localSolution();double impossibleDt=1000.;bool rejected=false;
      try{system.advance(state,dt,impossibleDt,2);}catch(const std::runtime_error&){rejected=true;}
      require(rejected,"An impossible time step was silently accepted.");
      for(int v=0;v<6;++v)require((state.localSolution().var(v)-before.var(v)).norm()==0,
        "A rejected whole step modified the accepted solution.");
    }
  }
  // With no incident shock, the arbitrary curved, perturbed contact must be
  // stationary in Cartesian Euler. This catches spurious geometry sources.
  ib::Parameters p;p.nx=16;p.ny=16;p.mach=1.;p.transport="inviscid";
  ib::System system(p,mpi.communicator());auto state=system.initialState();const auto rhs=system.rhs(state,0.);
  const double c=std::sqrt(p.gammaHe*p.gasHe*p.temperature),h=2*p.halfWidth/p.nx;
  const double scales[]={system.problem.airDensity()*c,system.problem.airDensity()*c,
    p.pressure/(p.gammaAir-1),system.problem.airDensity(),system.problem.airDensity(),1/(p.gammaAir-1)};
  double error=0;
  for(int v=0;v<6;++v)if(rhs.numElements()>0)error=std::max(error,rhs.var(v).cwiseAbs().maxCoeff()*h/(scales[v]*c));
  require(dgsem::mpiAllReduceMax(error,mpi.communicator())<2e-12,"Resting perturbed Cartesian contact has a nonzero acoustic-scale RHS.");
}

void interfaceAnalysis(const dgsem::MPIEnvironment& mpi) {
  ib::Parameters p;p.nx=48;p.ny=48;p.angles=128;p.radialSamples=384;p.transport="inviscid";
  ib::System system(p,mpi.communicator());auto state=system.initialState();ib::RaySampler sampler(system,state);
  auto data=ib::nodalData(system,state);
  // A smooth synthetic level-set diagnostic exercises the Fourier extraction
  // independently of under-resolved tanh layers and shock capturing.
  const auto& g=state.localMesh().ownedGeometry();
  for(int e=0;e<state.localSolution().numElements();++e)for(int q=0;q<system.reference.numNodes();++q) {
    const double phi=std::atan2(g.y(q,e),g.x(q,e)),r=std::hypot(g.x(q,e),g.y(q,e));
    data.values[ib::kX](q,e)=.5+5*(system.problem.interfaceRadius(phi)-r);
  }
  auto shape=sampler.interface(sampler.sample(data));
  require(shape.valid==p.angles&&shape.multiple==0,"Single-valued interface was not detected on all rays.");
  require(std::abs(shape.mean-p.bubbleRadius)<2e-5&&std::abs(shape.cosine-p.amplitude)<2e-5&&std::abs(shape.sine)<2e-5,
    "Interface mean, signed modal amplitude or phase is incorrect.");
  data.values[ib::kX].array()=1-data.values[ib::kX].array();
  shape=sampler.interface(sampler.sample(data));
  require(shape.valid==0&&std::isnan(shape.cosine),"A missing outward bubble boundary fabricated a modal amplitude.");
}
}

int main(int argc,char** argv) {
  dgsem::MPIEnvironment mpi(argc,argv);
  try {
    initialPhysics();distributedPhysics(mpi);interfaceAnalysis(mpi);
    if(mpi.isRoot())std::cout<<"Cartesian implosion initialization, RH, stationary contact, NS/MPI, positivity and interface analysis passed.\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
