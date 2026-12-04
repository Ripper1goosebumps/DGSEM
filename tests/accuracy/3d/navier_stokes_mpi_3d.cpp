#include "tests/common/test_utils_3d.hpp"
#include "tests/common/3d/affine_hex_pair.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include "examples/3d/navier_stokes/manufactured_solution_3d.hpp"
#include "examples/3d/navier_stokes/curvilinear_mms_mesh_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;

double difference(const Field3D& local,const Field3D& global,const StaticLocalMesh3D& mesh) {
  double error=0;
  for (int v=0; v<local.numVars(); ++v) {
    require(local.var(v).allFinite(),"Non-finite MPI result.");
    for (int e=0; e<local.numElements(); ++e)
      error=std::max(error,(local.var(v).col(e)-global.var(v).col(mesh.globalElement(e))).cwiseAbs().maxCoeff());
  }
  return error;
}
Field3D initial(const Mesh3D& mesh) {
  const EulerEquation3D equation(1.4);
  Field3D state(5,mesh.numNodesPerElement(),mesh.numElements());
  for (int e=0; e<mesh.numElements(); ++e) for (int q=0; q<mesh.numNodesPerElement(); ++q) {
    const double x=mesh.x()(q,e),y=mesh.y()(q,e),z=mesh.z()(q,e);
    const double rho=2+.1*std::sin(1.3*x-.7*y+.9*z)+.01*e;
    const auto u=equation.primitiveToConservative(rho,.3+.05*std::sin(y)+.01*e,
        -.2+.03*std::cos(z),.1+.04*std::sin(x+y),rho*(1+.1*std::cos(x-y+z)));
    for (int v=0; v<5; ++v) state.var(v)(q,e)=u(v);
  }
  return state;
}
std::shared_ptr<HyperbolicBoundaryRegistry3D> hyperBoundary(bool periodic) {
  auto registry=std::make_shared<HyperbolicBoundaryRegistry3D>();
  if (!periodic) for (const char* name : {"left","right","bottom","top","back","front","outer"})
    registry->registerBoundary(name,std::make_shared<SupersonicOutflowEulerBoundary3D>());
  return registry;
}
DGSpatialOperator3D hyper(const OrthonormalLegendre3D& reference,std::shared_ptr<Mesh3D> mesh,
    bool split,bool periodic,SourceTermFunction3D source={}) {
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  return {reference,mesh,std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),
      hyperBoundary(periodic),volume,source};
}
std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion(double mu=.05) {
  return std::make_shared<CompressibleNavierStokesDiffusion3D>(EulerEquation3D(1.4),mu,.72);
}

template <class Function> void collectiveFailure(Function&& function,MPI_Comm comm) {
  bool caught=false;
  try { function(); } catch (const std::exception&) { caught=true; }
  require(mpiAllReduceMin(caught ? 1.0 : 0.0,comm)==1,"A one-rank failure did not reach every rank.");
}
class FailingHook final : public HyperbolicStageHook3D {
 public:
  explicit FailingHook(bool fail) : fail_(fail) {}
  std::string name() const override { return "TestOneRankHookFailure"; }
  void apply(const DGSpatialOperator3D&,Field3D& u) const override {
    if (fail_) { u.var(0).setConstant(123); throw std::runtime_error("Intentional one-rank failure."); }
  }
 private: bool fail_;
};
class FailingFlux final : public CompressibleViscousDiffusionModel3D {
 public:
  explicit FailingFlux(bool fail) : fail_(fail),model_(EulerEquation3D(1.4),.05,.72) {}
  int numVars() const noexcept override { return 5; }
  int numGradientVars() const noexcept override { return 5; }
  std::string name() const override { return "TestOneRankFluxFailure"; }
  int velocityXGradientIndex() const noexcept override { return 1; }
  int velocityYGradientIndex() const noexcept override { return 2; }
  int velocityZGradientIndex() const noexcept override { return 3; }
  int temperatureGradientIndex() const noexcept override { return 4; }
  Eigen::VectorXd gradientVariables(const Eigen::VectorXd& u) const override { return model_.gradientVariables(u); }
  Eigen::VectorXd viscousFluxX(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const override {
    if (fail_) throw std::runtime_error("Intentional viscous-flux failure after gradient exchange.");
    return model_.viscousFluxX(w,x,y,z);
  }
  Eigen::VectorXd viscousFluxY(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const override { return model_.viscousFluxY(w,x,y,z); }
  Eigen::VectorXd viscousFluxZ(const Eigen::VectorXd& w,const Eigen::VectorXd& x,const Eigen::VectorXd& y,const Eigen::VectorXd& z) const override { return model_.viscousFluxZ(w,x,y,z); }
  double maxDiffusivity(const Eigen::VectorXd& u) const override { return model_.maxDiffusivity(u); }
  void validateForEquation(const HyperbolicEquation3D& e) const override { model_.validateForEquation(e); }
 private: bool fail_; CompressibleNavierStokesDiffusion3D model_;
};

void cartesianTests(const MPIEnvironment& mpi) {
  const OrthonormalLegendre3D reference(3);
  auto mesh=std::make_shared<CartesianHexMesh3D>(-1,1,-1.5,1.5,0,4,4,3,2,reference,CartesianPeriodicFaces3D{true,true,true});
  const StaticElementPartition3D partition(4,3,2,mpi.rank(),mpi.size());
  const auto local=buildStaticLocalCartesianMesh3D(-1,1,-1.5,1.5,0,4,4,3,2,reference,partition,{true,true,true});
  const MPIInterfaceExchangeCache3D exchange(local,reference,mpi.communicator());
  const auto global=initial(*mesh), state=extractLocalField3D(global,local);
  auto serialBR1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,diffusion());
  auto localBR1=std::make_shared<BR1ParabolicOperator3D>(reference,local,diffusion());
  const auto serialGradient=serialBR1->computeGradient(global,.17);
  const auto gradient=localBR1->computeGradientWithMPIInterfaceFaces(state,.17,local,exchange);
  for (const auto pair : {std::make_pair(&gradient.dWdx(),&serialGradient.dWdx()),
                         std::make_pair(&gradient.dWdy(),&serialGradient.dWdy()),
                         std::make_pair(&gradient.dWdz(),&serialGradient.dWdz())})
    require(mpiAllReduceMax(difference(*pair.first,*pair.second,local))<3e-12,"MPI BR1 gradient differs from serial.");
  const auto rhs=localBR1->computeParabolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
  require(mpiAllReduceMax(difference(rhs,serialBR1->computeParabolicRHS(global,.17),local))<1e-10,"MPI viscous RHS differs from serial.");
  for (int v=0; v<5; ++v) {
    double integral=0;
    for (int e=0; e<local.numLocalElements(); ++e)
      integral+=(reference.weights().array()*local.mesh().jacobians().col(e).array()*rhs.var(v).col(e).array()).sum();
    require(std::abs(mpiAllReduceSum(integral))<2e-11,"Periodic MPI viscous RHS is not conservative.");
  }
  const auto ghosts=exchange.exchangeFaceStates(state); // copy: cache storage is reusable
  std::vector<Eigen::MatrixXd> faces(exchange.numInterfaces());
  for (int f=0; f<exchange.numInterfaces(); ++f) {
    const auto& face=local.mpiInterfaceFaces()[f];
    faces[f].resize(reference.numFaceNodes(),5);
    for (int a=0; a<reference.numFaceNodes(); ++a) for (int v=0; v<5; ++v)
      faces[f](a,v)=state.var(v)(reference.faceNodeIndices()(face.localFaceInElement,a),face.localElement);
  }
  const auto& faceGhosts=exchange.exchangeFaceData(5,faces);
  for (int f=0; f<exchange.numInterfaces(); ++f)
    require((faceGhosts[f]-ghosts[f]).isZero(0),"Face-only exchange changed ordering.");
  for (auto& face : faces) face=face.col(2).eval();
  const auto& scalarGhosts=exchange.exchangeFaceData(1,faces);
  for (int f=0; f<exchange.numInterfaces(); ++f)
    require((scalarGhosts[f].col(0)-ghosts[f].col(2)).isZero(0),"Face exchange variable-count reuse failed.");

  for (bool split : {false,true}) {
    const SourceTermFunction3D source=[](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d& x,double time) {
      Eigen::VectorXd s(5); s<<.1+time,.2*x(0),-.3*x(1),.4*x(2),1+2*time; return s;
    };
    DGHyperbolicParabolicOperator3D serial(hyper(reference,mesh,split,true,source),serialBR1);
    DGHyperbolicParabolicOperator3D distributed(hyper(reference,local.meshPtr(),split,true,source),localBR1);
    const auto zeroHyper=hyper(reference,local.meshPtr(),split,true,source);
    DGHyperbolicParabolicOperator3D zero(zeroHyper,
        std::make_shared<BR1ParabolicOperator3D>(reference,local,diffusion(0)));
    const auto zeroResult=zero.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange);
    const auto eulerResult=zeroHyper.computeHyperbolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
    for (int v=0; v<5; ++v) require((zeroResult.var(v)-eulerResult.var(v)).isZero(0),
                                  "Zero viscosity must recover existing Euler MPI RHS exactly.");
    require(mpiAllReduceMax(difference(distributed.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange),serial.computeRHS(global,.17),local))<2e-10,
            "Full MPI NS RHS/source differs from serial.");
    const double globalDt=distributed.estimateGlobalHyperbolicParabolicDt(state,.15,.2);
    require(std::abs(globalDt-serial.estimateHyperbolicParabolicDt(global,.15,.2))<2e-17,"Global combined CFL differs from serial.");
    for (auto integrator : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
        std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
        std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
      DGHyperbolicParabolicSolver3D serialSolver(serial,integrator), mpiSolver(distributed,integrator);
      auto expected=global, actual=state;
      serialSolver.advanceOneStep(expected,.17,.0003);
      mpiSolver.advanceOneStepWithMPIInterfaceFaces(actual,.17,.0003,local,exchange);
      require(mpiAllReduceMax(difference(actual,expected,local))<2e-12,"MPI NS time step differs from serial.");
      auto positivity=std::make_shared<EulerPositivityPreservingHook3D>();
      DGHyperbolicParabolicSolver3D limited(distributed,integrator,positivity);
      auto positiveState=state;
      limited.advanceOneStepWithMPIInterfaceFaces(positiveState,.17,.0003,local,exchange);
      require(mpiAllReduceMax(difference(positiveState,expected,local))<2e-12,"MPI positivity hook changed an admissible NS step.");
      const int stages=integrator->order()==3 ? 3 :
          (integrator->name().find("2N54")!=std::string::npos ? 5 : 4);
      require(positivity->cumulativeStatistics().stageApplications==stages,"MPI NS positivity stage count mismatch.");
      auto hook=std::make_shared<FailingHook>(mpi.rank()==0);
      DGHyperbolicParabolicSolver3D failed(distributed,integrator,hook);
      actual=state;
      collectiveFailure([&] { failed.advanceOneStepWithMPIInterfaceFaces(actual,.17,.0001,local,exchange); },mpi.communicator());
      for (int v=0; v<5; ++v) require((actual.var(v)-state.var(v)).isZero(0),"Failed MPI step did not roll back on every rank.");
      auto sequence=std::make_shared<SequentialHyperbolicStageHook3D>();
      sequence->append(hook);
      sequence->append(std::make_shared<EulerPositivityPreservingHook3D>());
      DGHyperbolicParabolicSolver3D sequenceFailure(distributed,integrator,sequence);
      collectiveFailure([&] { sequenceFailure.advanceOneStepWithMPIInterfaceFaces(actual,.17,.0001,local,exchange); },mpi.communicator());
      for (int v=0; v<5; ++v) require((actual.var(v)-state.var(v)).isZero(0),"Sequential MPI hook failure did not roll back.");
    }
    auto bad=state;
    if (mpi.rank()==0) bad.var(0)(0,0)=-1;
    collectiveFailure([&] { distributed.computeRHSWithMPIInterfaceFaces(bad,.17,local,exchange); },mpi.communicator());
    collectiveFailure([&] { distributed.estimateGlobalParabolicDt(state,mpi.rank()==0 ? -1 : .2); },mpi.communicator());
    collectiveFailure([&] { RK4HyperbolicParabolicIntegrator3D().stepWithMPIInterfaceFaces(distributed,bad,.17,mpi.rank()==0 ? .0001 : .0002,local,exchange); },mpi.communicator());
    DGHyperbolicParabolicSolver3D solver(distributed,std::make_shared<RK4HyperbolicParabolicIntegrator3D>());
    const auto solved=solver.solveWithMPIInterfaceFaces(state,.17,.1705,.0003,local,mpi.communicator());
    DGHyperbolicParabolicSolver3D serialSolver(serial,std::make_shared<RK4HyperbolicParabolicIntegrator3D>());
    require(mpiAllReduceMax(difference(solved,serialSolver.solve(global,.17,.1705,.0003),local))<2e-12,
            "MPI fixed-step solve/final clipping differs from serial.");
    const auto cflSolved=solver.solveWithGlobalCflAndMPIInterfaceFaces(state,.17,.1705,.15,.2,local,mpi.communicator());
    require(mpiAllReduceMax(difference(cflSolved,serialSolver.solveWithCfl(global,.17,.1705,.15,.2),local))<2e-12,
            "MPI global-CFL solve differs from serial.");
  }
  const SourceTermFunction3D badSource=[&](const HyperbolicEquation3D&,const Eigen::VectorXd&,
      const Eigen::Vector3d&,double) {
    if (mpi.rank()==0) throw std::runtime_error("Intentional one-rank source failure.");
    return Eigen::VectorXd(Eigen::VectorXd::Zero(5));
  };
  DGHyperbolicParabolicOperator3D sourceFailure(hyper(reference,local.meshPtr(),true,true,badSource),localBR1);
  collectiveFailure([&] { sourceFailure.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange); },mpi.communicator());
  auto faulty=std::make_shared<BR1ParabolicOperator3D>(reference,local,std::make_shared<FailingFlux>(mpi.rank()==0));
  collectiveFailure([&] { faulty->computeParabolicRHSWithMPIInterfaceFaces(state,.17,local,exchange); },mpi.communicator());
  require(!exchange.exchangeInProgress(),"Failed viscous computation left an active exchange.");
  (void)localBR1->computeParabolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
  bool serialRejected=false;
  try { localBR1->computeParabolicRHS(state); } catch (const std::exception&) { serialRejected=true; }
  require(serialRejected,"Serial call must reject MPI partition faces.");
}

void curvedTests(const MPIEnvironment& mpi) {
  namespace ns = dgsem::examples::ns3d;
  const auto comm=mpi.communicator();
  const ns::ManufacturedSolution3D exact;
  const OrthonormalLegendre3D reference(3);
  // Uneven partition; each of the x/y/z metric components varies.
  for (int geometryDegree : {2,3,4}) {
    const OrthonormalLegendre3D geometryReference(geometryDegree);
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(3,2,2,reference,geometryReference,
        ns::periodicMmsMapping3D(),CartesianPeriodicFaces3D{true,true,true});
    const StaticElementPartition3D partition(3,2,2,mpi.rank(),mpi.size());
    const auto local=buildStaticLocalCurvilinearHexMesh3D(3,2,2,reference,geometryReference,
        partition,ns::periodicMmsMapping3D(),{true,true,true});
    const MPIInterfaceExchangeCache3D exchange(local,reference,comm);
    auto serialBR1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,diffusion(.01));
    auto localBR1=std::make_shared<BR1ParabolicOperator3D>(reference,local,diffusion(.01));
    auto sampler=hyper(reference,mesh,true,true);
    auto global=sampler.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},.17); });
    // Include jumps on both local and MPI interfaces.
    for (int e=0; e<mesh->numElements(); ++e) global.var(4).col(e).array()+=.01*(e%3);
    const auto state=extractLocalField3D(global,local);
    const auto gs=serialBR1->computeGradient(global,.17);
    const auto gm=localBR1->computeGradientWithMPIInterfaceFaces(state,.17,local,exchange);
    for (const auto pair : {std::make_pair(&gm.dWdx(),&gs.dWdx()),std::make_pair(&gm.dWdy(),&gs.dWdy()),
                           std::make_pair(&gm.dWdz(),&gs.dWdz())})
      require(mpiAllReduceMax(difference(*pair.first,*pair.second,local),comm)<3e-12,"Curved MPI gradient differs from serial.");
    const auto rv=localBR1->computeParabolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
    require(mpiAllReduceMax(difference(rv,serialBR1->computeParabolicRHS(global,.17),local),comm)<1e-10,
            "Curved MPI viscous RHS differs from serial.");
    for (int v=0; v<5; ++v) {
      double integral=0;
      for (int e=0; e<local.numLocalElements(); ++e)
        integral+=(reference.weights().array()*local.mesh().jacobians().col(e).array()*rv.var(v).col(e).array()).sum();
      require(std::abs(mpiAllReduceSum(integral,comm))<2e-12,"Curved MPI viscous RHS is not conservative.");
    }
    auto thermal=sampler.sample([](double x,double y,double z) {
      const double temperature=1+.05*std::sin(2*ns::kPi*x)*std::cos(2*ns::kPi*y)*std::sin(2*ns::kPi*z);
      return EulerEquation3D(1.4).primitiveToConservative(2,0,0,0,2*temperature);
    });
    for (int e=0; e<mesh->numElements(); ++e) thermal.var(4).col(e).array()+=.02*(e%3);
    thermal=extractLocalField3D(thermal,local);
    const auto tg=localBR1->computeGradientWithMPIInterfaceFaces(thermal,0,local,exchange);
    const auto tr=localBR1->computeParabolicRHSWithMPIInterfaceFaces(thermal,0,local,exchange);
    const auto tw=localBR1->computeGradientVariables(thermal);
    double pairing=0,norm=0;
    for (int e=0; e<local.numLocalElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      const double weight=reference.weights()(q)*local.mesh().jacobians()(q,e);
      pairing+=weight*tw.var(4)(q,e)*tr.var(4)(q,e);
      norm+=weight*(std::pow(tg.dWdx().var(4)(q,e),2)+std::pow(tg.dWdy().var(4)(q,e),2)+std::pow(tg.dWdz().var(4)(q,e),2));
    }
    pairing=mpiAllReduceSum(pairing,comm); norm=mpiAllReduceSum(norm,comm);
    const double kappa=CompressibleNavierStokesDiffusion3D(EulerEquation3D(1.4),.01,.72).thermalConductivity();
    require(pairing<0 && norm>0 && std::abs(pairing+kappa*norm)<3e-12,"Curved MPI heat SBP adjoint identity failed.");
    for (bool split : {false,true}) {
      const SourceTermFunction3D source=[&](const HyperbolicEquation3D&,const Eigen::VectorXd&,
          const Eigen::Vector3d& x,double t) { return exact.source(x,t); };
      const auto hs=hyper(reference,mesh,split,true,source), hm=hyper(reference,local.meshPtr(),split,true,source);
      DGHyperbolicParabolicOperator3D serial(hs,serialBR1), distributed(hm,localBR1);
      require(mpiAllReduceMax(difference(distributed.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange),
          serial.computeRHS(global,.17),local),comm)<2e-10,"Curved MPI full NS/source differs from serial.");
      const double dt=distributed.estimateGlobalHyperbolicParabolicDt(state,.15,.15,comm);
      require(std::abs(dt-serial.estimateHyperbolicParabolicDt(global,.15,.15))<2e-16,"Curved MPI global CFL differs.");
      DGHyperbolicParabolicOperator3D zero(hm,std::make_shared<BR1ParabolicOperator3D>(reference,local,diffusion(0)));
      const auto eulerRhs=hm.computeHyperbolicRHSWithMPIInterfaceFaces(state,.17,local,exchange);
      const auto zeroRhs=zero.computeRHSWithMPIInterfaceFaces(state,.17,local,exchange);
      for (int v=0; v<5; ++v) require((zeroRhs.var(v)-eulerRhs.var(v)).isZero(0),"Curved MPI mu=0 is not exact Euler.");
      for (auto rk : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
          std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
          std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
        auto expected=global,actual=state;
        DGHyperbolicParabolicSolver3D(serial,rk).advanceOneStep(expected,.17,.0001);
        DGHyperbolicParabolicSolver3D(distributed,rk).advanceOneStepWithMPIInterfaceFaces(actual,.17,.0001,local,exchange);
        require(mpiAllReduceMax(difference(actual,expected,local),comm)<3e-12,"Curved MPI NS RK step differs from serial.");
      }
      const auto se=ns::errors(serial,global,exact,.17);
      const auto me=ns::errors(distributed,state,exact,.17);
      const double volume=mpiAllReduceSum(me.volume,comm);
      require(std::abs(volume-se.volume)<3e-14 && std::abs(volume-1)<3e-14,"Curved MPI analysis volume differs.");
      for (int v=0; v<5; ++v) {
        const double l2=std::sqrt(mpiAllReduceSum(me.volume*me.rmsL2(v)*me.rmsL2(v),comm)/volume);
        require(std::abs(l2-se.rmsL2(v))<3e-14 && std::abs(mpiAllReduceMax(me.linf(v),comm)-se.linf(v))<1e-13,
                "Curved MPI RMS/Linf analysis differs from serial.");
      }
      // Source-free free stream also exercises canonical MPI face normals.
      DGHyperbolicParabolicOperator3D free(hyper(reference,local.meshPtr(),split,true),localBR1);
      const auto constant=hm.sample([](double,double,double) { return EulerEquation3D(1.4).primitiveToConservative(2,.3,-.2,.1,2); });
      const auto freeRhs=free.computeRHSWithMPIInterfaceFaces(constant,0,local,exchange);
      for (int v=0; v<5; ++v) require(freeRhs.var(v).allFinite() && freeRhs.var(v).cwiseAbs().maxCoeff()<3e-11,"Curved MPI free stream failed.");
      auto final=constant;
      DGHyperbolicParabolicSolver3D(free,std::make_shared<RK4HyperbolicParabolicIntegrator3D>())
          .advanceOneStepWithMPIInterfaceFaces(final,0,.0001,local,exchange);
      for (int v=0; v<5; ++v) require((final.var(v)-constant.var(v)).cwiseAbs().maxCoeff()<1e-13,"Curved MPI RK free stream failed.");
    }
  }
}

void permutations(const MPIEnvironment& mpi) {
#if DGSEM_USE_MPI
  MPI_Comm pair;
  MPI_Comm_split(mpi.communicator(),mpi.rank()/2,mpi.rank(),&pair);
  int rank=0; MPI_Comm_rank(pair,&rank);
  const OrthonormalLegendre3D reference(3);
  for (bool curved : {false,true})
   for (int swap=0; swap<2; ++swap) for (int u=0; u<2; ++u) for (int v=0; v<2; ++v) {
    auto mesh=dgsem::test::makeAffineHexPairTest(reference,swap,u,v);
    if (curved) {
      const auto warp=[](double x,double y,double z) { return Eigen::Vector3d(x+.04*y*z,y+.03*x*z,z+.02*x*y); };
      auto topology=mesh->topology();
      for (int q=0; q<topology.numGlobalNodes; ++q) {
        const auto x=warp(topology.nodeX(q),topology.nodeY(q),topology.nodeZ(q));
        topology.nodeX(q)=x.x(); topology.nodeY(q)=x.y(); topology.nodeZ(q)=x.z();
      }
      Eigen::MatrixXd x=mesh->x(),y=mesh->y(),z=mesh->z();
      for (int e=0; e<2; ++e) for (int q=0; q<reference.numNodes(); ++q) {
        const auto position=warp(x(q,e),y(q,e),z(q,e));
        x(q,e)=position.x(); y(q,e)=position.y(); z(q,e)=position.z();
      }
      mesh=std::make_shared<UnstructuredHexMesh3D>(std::move(topology),x,y,z,reference,reference);
    }
    const StaticElementPartition3D partition(2,rank,2);
    const auto local=buildStaticLocalMesh3D(*mesh,partition,reference);
    const MPIInterfaceExchangeCache3D exchange(local,reference,pair);
    auto bc=std::make_shared<ExtrapolateParabolicBoundary3D>();
    BR1ParabolicOperator3D serial(reference,mesh,diffusion(),bc), distributed(reference,local,diffusion(),bc);
    const auto global=initial(*mesh), state=extractLocalField3D(global,local);
    const auto gradient=distributed.computeGradientWithMPIInterfaceFaces(state,.12,local,exchange);
    const auto exact=serial.computeGradient(global,.12);
    require(mpiAllReduceMax(difference(gradient.dWdx(),exact.dWdx(),local),pair)<3e-12,"Permuted MPI gradient differs from serial.");
    require(mpiAllReduceMax(difference(gradient.dWdy(),exact.dWdy(),local),pair)<3e-12,"Permuted MPI y gradient differs.");
    require(mpiAllReduceMax(difference(gradient.dWdz(),exact.dWdz(),local),pair)<3e-12,"Permuted MPI z gradient differs.");
    require(mpiAllReduceMax(difference(distributed.computeParabolicRHSWithMPIInterfaceFaces(state,.12,local,exchange),serial.computeParabolicRHS(global,.12),local),pair)<1e-10,
            "Permuted MPI viscous flux differs from serial.");
  }
  MPI_Comm_free(&pair);
#endif
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);
  try {
    require(mpi.size()==4,"Run this test with four ranks.");
    cartesianTests(mpi); curvedTests(mpi); permutations(mpi);
    if (mpi.isRoot()) std::cout << "3D NS MPI gradients/fluxes/CFL/RK/failure/permutation tests passed\n";
  } catch (const std::exception& error) {
    std::cerr << "rank " << mpi.rank() << ": " << error.what() << '\n';
#if DGSEM_USE_MPI
    MPI_Abort(mpi.communicator(),1);
#endif
    return 1;
  }
}
