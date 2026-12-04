#include "tests/common/test_utils_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;

Eigen::Vector3d warp(double x,double y,double z) {
  const double b=std::sin(2*3.141592653589793*x)*std::sin(2*3.141592653589793*y)*std::sin(2*3.141592653589793*z);
  return {x+.025*b,y-.018*b,z+.012*b};
}
DGSpatialOperator3D spatial(const OrthonormalLegendre3D& ref,std::shared_ptr<Mesh3D> mesh) {
  auto equation=std::make_shared<Equation>(Eigen::Vector2d(1.4,5./3),Eigen::Vector2d(287,2077));
  auto volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(
      std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>()),
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  return {ref,mesh,equation,std::make_shared<PressureEquilibriumHLLCFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),volume};
}
Eigen::VectorXd integral(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u) {
  Eigen::VectorXd value=Eigen::VectorXd::Zero(7);
  for(int e=0;e<u.numElements();++e)for(int v=0;v<7;++v)
    value(v)+=(ref.weights().array()*mesh.jacobians().col(e).array()*u.var(v).col(e).array()).sum();
  return value;
}
double difference(const Field3D& a,const Field3D& b) {
  double error=0;
  for(int v=0;v<7;++v)error=std::max(error,(a.var(v)-b.var(v)).cwiseAbs().maxCoeff()/std::max(1.,b.var(v).cwiseAbs().maxCoeff()));
  return error;
}
template<class F> void fails(F&& f,MPI_Comm comm,bool positivity=true) {
  int kind=0;
  try { f(); }catch(const PressureEquilibriumPositivityFailure3D&) {kind=2;}catch(const std::exception&) {kind=1;}
  require(mpiAllReduceMin(double(kind),comm)>0,"Mean-repair failure did not reach every rank.");
  if(positivity)require(mpiAllReduceMin(double(kind),comm)==2,"Mean repair erased the retryable positivity exception.");
}

void exercise(const MPIEnvironment& mpi,bool curved) {
  const auto comm=mpi.communicator(); const OrthonormalLegendre3D ref(3);
  const Equation eq(Eigen::Vector2d(1.4,5./3),Eigen::Vector2d(287,2077));
  const CartesianPeriodicFaces3D periodic{true,true,true};
  const StaticElementPartition3D partition(4,2,2,mpi.rank(),mpi.size());
  std::shared_ptr<Mesh3D> global;
  if(curved)global=std::make_shared<CurvilinearHexMesh3D>(4,2,2,ref,warp,periodic);
  else global=std::make_shared<CartesianHexMesh3D>(0,1,0,1,0,1,4,2,2,ref,periodic);
  const auto local=curved ? buildStaticLocalCurvilinearHexMesh3D(4,2,2,ref,partition,warp,periodic) :
      buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,partition,periodic);
  const auto serial=spatial(ref,global),distributed=spatial(ref,local.meshPtr());
  const auto seed=[&](int variant,double magnitude) {
    Field3D all(7,ref.numNodes(),global->numElements());
    for(int e=0;e<all.numElements();++e) {
      // With MPI, every element on rank 0 lacks the component to be borrowed;
      // donors must come from other ranks. The serial case retains donors too.
      const bool target=mpi.size()>1 ? partition.ownerOf(e)==0 : e==0;
      const auto base=eq.primitiveToConservativeWithTheta(10,-2,3,101325,Eigen::Vector2d(.7,.3),2.2);
      for(int q=0;q<ref.numNodes();++q) {
        Eigen::VectorXd u=base;
        if((variant==0 && target) || (variant==2 && e==0) || variant==3) {u(4)=1+magnitude;u(5)=-magnitude;}
        if((variant==1 && target) || (variant==2 && e==all.numElements()-1)) {u(4)=-magnitude;u(5)=1+magnitude;}
        for(int v=0;v<7;++v)all.var(v)(q,e)=u(v);
      }
    }
    return all;
  };
  for(int variant:{0,1,2}) {
    const auto all=seed(variant,1e-9); const auto before=extractLocalField3D(all,local);
    auto actual=before,expected=all;
    PressureEquilibriumPositivityHook3D hook(0,1e-12,1e-12,1e-12,1e-7),reference(0,1e-12,1e-12,1e-12,1e-7);
    hook.applyWithMPI(distributed,actual,comm);reference.apply(serial,expected);
    require(mpiAllReduceMax(difference(actual,extractLocalField3D(expected,local)),comm)<3e-14,
        "Mean repair depends on MPI partition or ignores curved integration weights.");
    auto mass=integral(ref,local.mesh(),actual);const auto originalMass=integral(ref,*global,all);
    for(int v=0;v<6;++v)require(std::abs(mpiAllReduceSum(mass(v),comm)-originalMass(v))<3e-13*std::max(1.,std::abs(originalMass(v))),
        "Mean repair failed global conservative integrals.");
    for(int e=0;e<actual.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const double rho0=before.var(4)(q,e)+before.var(5)(q,e),rho=actual.var(4)(q,e)+actual.var(5)(q,e);
      require(std::abs(rho-rho0)<3e-15,"Binary mean transfer changed nodal total density.");
      for(int v:{0,1,2,3,6})require(actual.var(v)(q,e)==before.var(v)(q,e),"Mean repair changed momentum/energy/independent theta.");
      Eigen::VectorXd u(7);for(int v=0;v<7;++v)u(v)=actual.var(v)(q,e);
      require(eq.isAdmissible(u,0,1e-12,1e-12),"Mean repair left an inadmissible node.");
      require(std::abs(eq.pressure(u)/101325-1)<3e-15,"Mean repair changed pressure theta.");
      require(std::abs(eq.theta(u)-eq.thermodynamicTheta(eq.partialDensities(u)))>.01,"Mean repair reset theta to composition.");
    }
    const auto stats=hook.globalCumulativeStatistics(comm);const auto serialStats=reference.cumulativeStatistics();
    require(stats.meanRepairedElements>0 && stats.maximumMeanRepair>0 && stats.redistributedSpeciesMass>0,
        "Conservative mean repair statistics did not record the transfer.");
    require(stats.meanRepairedElements==serialStats.meanRepairedElements &&
        std::abs(stats.redistributedSpeciesMass-serialStats.redistributedSpeciesMass)<1e-20,
        "MPI mean repair statistics use the wrong reduction.");
    if(variant!=2 && mpi.size()>1)require(hook.cumulativeStatistics().meanCompensatedElements==0 || mpi.rank()!=0,
        "Mean repair incorrectly found donor mass on the pure target rank.");
    hook.resetStatistics();require(hook.globalCumulativeStatistics(comm).redistributedSpeciesMass==0,"Mean repair statistics did not reset.");
  }
  for(int failure:{0,1,2}) {
    const auto all=seed(failure==2 ? 3:0,failure==1 ? 1e-3:1e-9);
    auto u=extractLocalField3D(all,local);const auto before=u;
    PressureEquilibriumPositivityHook3D hook(0,1e-12,1e-12,1e-12,failure==0 ? 0:1e-7);
    fails([&] {hook.applyWithMPI(distributed,u,comm);},comm);
    require(difference(u,before)==0,"Failed mean-repair plan partially modified nodal state.");
    require(hook.globalCumulativeStatistics(comm).meanRepairedElements==0,"Failed mean-repair plan was recorded as committed.");
  }
  if(mpi.size()>1) {
    auto u=extractLocalField3D(seed(0,1e-9),local);const auto before=u;
    PressureEquilibriumPositivityHook3D mismatch(0,1e-12,1e-12,1e-12,mpi.rank()==0 ? 0:1e-7);
    fails([&] {mismatch.applyWithMPI(distributed,u,comm);},comm,false);
    require(difference(u,before)==0,"Inconsistent MPI mean-repair settings changed state.");
  }
  auto good=extractLocalField3D(seed(0,-.2),local);const auto before=good;
  PressureEquilibriumPositivityHook3D enabled(0,1e-12,1e-12,1e-12,1e-7);
  enabled.applyWithMPI(distributed,good,comm);
  require(difference(good,before)==0 && enabled.globalCumulativeStatistics(comm).meanRepairedElements==0,
      "Mean repair changed an already admissible state.");
}
} // namespace

int main(int argc,char** argv) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    exercise(mpi,false);exercise(mpi,true);
    if(mpi.isRoot())std::cout<<"3D binary mean repair: conservative MPI redistribution, pressure/theta, curved weights and atomic rejection verified.\n";
    return 0;
  }catch(const std::exception& e) {std::cerr<<"Rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
