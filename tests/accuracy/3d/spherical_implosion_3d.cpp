#include "examples/3d/euler/spherical_implosion_output_3d.hpp"
#include "tests/common/test_utils_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace si = dgsem::examples::spherical_implosion;

std::shared_ptr<si::Reference> reference(bool uniform = false) {
  auto r = std::make_shared<si::Reference>();
  if (uniform) r->parameters.mach = 1;
  r->parameters.endTime = 2e-6;
  r->times = {0,r->parameters.endTime};
  si::RadialSolver solver(r->parameters,64);
  r->radii = solver.radii();
  auto initial = solver.primitives();
  r->values = initial;
  r->shockRadii.push_back(si::shockRadius(r->radii,initial,r->parameters.shockRadius));
  solver.advanceTo(r->parameters.endTime,.25);
  const auto final = solver.primitives();
  r->values.insert(r->values.end(),final.begin(),final.end());
  r->shockRadii.push_back(si::shockRadius(r->radii,final,r->parameters.shockRadius));
  r->coarseShockRadii = r->shockRadii;
  return r;
}
StaticLocalMesh3D mesh(const OrthonormalLegendre3D& ref, int k, int rank, int ranks) {
  return buildStaticLocalCartesianMesh3D(-.1016,.1016,-.1016,.1016,-.1016,.1016,k,k,k,ref,
      StaticElementPartition3D(k,k,k,rank,ranks));
}
void physics() {
  si::Parameters p;
  const auto a = p.upstream(), b = p.downstream();
  const auto fa = si::radialFlux(si::primitive(a,p.gamma),p.gamma), fb = si::radialFlux(si::primitive(b,p.gamma),p.gamma);
  const si::RadialState residual = fb-fa-p.initialShockSpeed()*(b-a);
  for (int v = 0; v < 3; ++v)
    require(std::abs(residual(v))/std::max({1.,std::abs(fa(v)),std::abs(fb(v))}) < 3e-14,"Inward RH jump incorrect.");
  require(si::primitive(b,p.gamma)(1) < 0 && p.initialShockSpeed() < 0,"Shock must propagate inward.");
  const auto table = reference(); const si::Problem problem(table);
  const auto x = Eigen::Vector3d(.08,.02,-.01).eval();
  const auto q = problem.initial(x); const auto& eq = problem.equation();
  require(eq.velocity(q).dot(x) < 0 && problem.tangential(q,x) < 1e-12,"Radial inward map incorrect.");
  require(q(5) == 0 && std::abs(eq.theta(q)-1/(p.gamma-1)) < 1e-14,"Absent helium/theta changed.");
  require(eq.velocity(problem.initial(Eigen::Vector3d::Zero())).isZero(0),"Origin is not regular.");
  require(table->evaluate(0,1e-6)(1) == 0,"Reference velocity is not odd at origin.");
  const auto v0 = table->evaluate(.09,0), v1 = table->evaluate(.09,p.endTime > 2e-6 ? 2e-6 : p.endTime);
  require((table->evaluate(.09,1e-6)-.5*(v0+v1)).norm() < 1e-10,"Reference stage time interpolation incorrect.");
  si::RadialSolver solver(p,128); solver.advanceTo(8e-6,.25);
  const si::RadialState balance = solver.totals()-solver.initialTotals()+solver.integratedOutwardFlux();
  require(std::abs(balance(0)) < 3e-15 && std::abs(balance(2)) < 2e-9,"Shell FV mass/energy balance incorrect.");
  const double radius = si::shockRadius(solver.radii(),solver.primitives(),p.shockRadius);
  require(radius < p.shockRadius && radius > .06,"Reference shock did not move inward.");
  si::RadialSolver radialBackground(p,128);
  const auto before = radialBackground.primitives();
  radialBackground.advanceTo(1e-10,.25);
  const auto after = radialBackground.primitives();
  const int cell = 64; const double r = radialBackground.radii()[cell];
  const double rhoRate = -2*before[cell](0)*before[cell](1)/r;
  const double pressureRate = -2*p.gamma*before[cell](2)*before[cell](1)/r;
  require(std::abs((after[cell](0)-before[cell](0))/1e-10/rhoRate-1) < 2e-4 &&
      std::abs((after[cell](2)-before[cell](2))/1e-10/pressureRate-1) < 2e-4,
      "Spherical downstream background does not evolve with the correct geometric divergence.");
  p.mach = 1;
  si::RadialSolver equilibrium(p,32); equilibrium.advanceTo(2e-6,.25);
  for (const auto& state : equilibrium.states())
    require(std::abs(si::primitive(state,p.gamma)(1)) < 1e-10 && std::abs(state(0)-p.density()) < 1e-14,
        "Spherical geometric source fails constant-pressure equilibrium.");
  bool rejected = false;
  try { (void)table->evaluate(.1,3e-6); } catch(const std::invalid_argument&) { rejected = true; }
  require(rejected,"Reference time extrapolation accepted.");
}
void distributed(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D ref(2); const int k = 4;
  const si::Problem problem(reference());
  auto local = mesh(ref,k,mpi.rank(),mpi.size()); const MPIInterfaceExchangeCache3D exchange(local,ref,mpi.communicator());
  const auto system = si::makeSystem(ref,local,problem);
  auto state = system.spatial->sample([&](double x,double y,double z) -> Eigen::VectorXd { return problem.initial({x,y,z}); });
  auto whole = mesh(ref,k,0,1); const auto serial = si::makeSystem(ref,whole,problem);
  auto serialState = serial.spatial->sample([&](double x,double y,double z) -> Eigen::VectorXd { return problem.initial({x,y,z}); });
  const auto rhs = system.spatial->computeHyperbolicRHSWithMPIInterfaceFaces(state,0,local,exchange);
  const auto serialRhs = serial.spatial->computeHyperbolicRHS(serialState,0);
  double difference = 0;
  for (int v = 0; v < 7; ++v) for (int e = 0; e < state.numElements(); ++e)
    difference = std::max(difference,(rhs.var(v).col(e)-serialRhs.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff() /
        std::max(1.,serialRhs.var(v).cwiseAbs().maxCoeff()));
  require(mpiAllReduceMax(difference,mpi.communicator()) < 3e-12,"Serial/MPI spherical RHS mismatch.");
  const auto alpha = si::blending(system,state,local,exchange);
  const auto diagnostics = si::analyze(problem,system,state,0,alpha,local,exchange);
  const si::Budget balance = diagnostics.rate+diagnostics.outward;
  require(std::abs(balance(4))/std::max(1.,std::abs(diagnostics.outward(4))) < 2e-13 &&
      std::abs(balance(3))/std::max(1.,std::abs(diagnostics.outward(3))) < 2e-13,"MPI physical-boundary budget incorrect.");
  const auto rays = si::sampleRays(problem,state,ref,local,k,65,mpi);
  require(rays.profiles.size() == si::directions().size()*65 && rays.minimum > .05 && rays.maximum < .09,"Ray ownership or radius invalid.");
  auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>();
  DGSolver3D solver(*system.spatial,std::make_shared<SSPRK3Integrator3D>(),hook);
  DGSolver3D serialSolver(*serial.spatial,std::make_shared<SSPRK3Integrator3D>(),std::make_shared<PressureEquilibriumPositivityHook3D>());
  solver.advanceOneStepHyperbolicWithMPIInterfaceFacesAndRetry(state,0,2e-8,local,exchange);
  serialSolver.advanceOneStepHyperbolicWithRetry(serialState,0,2e-8);
  difference = 0;
  for (int v = 0; v < 7; ++v) for (int e = 0; e < state.numElements(); ++e)
    difference = std::max(difference,(state.var(v).col(e)-serialState.var(v).col(local.globalElement(e))).cwiseAbs().maxCoeff() /
        std::max(1.,serialState.var(v).cwiseAbs().maxCoeff()));
  require(mpiAllReduceMax(difference,mpi.communicator()) < 2e-13,"Serial/MPI spherical RK step mismatch.");
  const si::Problem uniform(reference(true));
  const auto uniformSystem = si::makeSystem(ref,local,uniform);
  const auto uniformState = uniformSystem.spatial->sample([&](double x,double y,double z) -> Eigen::VectorXd { return uniform.initial({x,y,z}); });
  const auto uniformRhs = uniformSystem.spatial->computeHyperbolicRHSWithMPIInterfaceFaces(uniformState,1e-6,local,exchange);
  // Scale the dimensional RHS by acoustic state/time units. Scaling a zero
  // momentum by 1 would make an arbitrary SI pressure unit set the tolerance.
  const auto& p = uniform.parameters();
  const double a = p.soundSpeed(), rho = p.density(), acousticRate = a/(2*.1016/k);
  si::State scales; scales << rho*a,rho*a,rho*a,p.pressure/(p.gamma-1),rho,rho,1/(p.gamma-1);
  double residual = 0;
  for (int v = 0; v < 7; ++v) residual = std::max(residual,uniformRhs.var(v).cwiseAbs().maxCoeff() /
      (scales(v)*acousticRate));
  require(mpiAllReduceMax(residual,mpi.communicator()) < 5e-13,
      "Uniform six-face characteristic flow lost equilibrium.");
}
} // namespace
int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    physics(); distributed(mpi);
    if (mpi.isRoot()) std::cout << "Spherical RH/source/center/budget/rays and serial-MPI RK checks passed.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Spherical implosion regression: " << error.what() << '\n'; return 1;
  }
}
