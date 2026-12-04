#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace dgsem;
void require(bool condition,const char* message) { if(!condition) throw std::runtime_error(message); }
Eigen::VectorXd node(const Field3D& field,int q,int e) {
  Eigen::VectorXd result(field.numVars());
  for(int v=0;v<field.numVars();++v) result(v)=field.var(v)(q,e);
  return result;
}
Eigen::VectorXd totals(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& state) {
  Eigen::VectorXd result=Eigen::VectorXd::Zero(state.numVars());
  for(int e=0;e<state.numElements();++e) for(int v=0;v<state.numVars();++v)
    result(v)+=(ref.weights().array()*mesh.jacobians().col(e).array()*state.var(v).col(e).array()).sum();
  return result;
}
}  // namespace

int main(int argc,char** argv) {
  const MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  try {
    require(mpi.size()==4,"Pressure-equilibrium equation MPI regression requires four ranks.");
    const PressureEquilibriumMulticomponentEulerEquation3D eq(Eigen::Vector2d(1.4,5.0/3.0),Eigen::Vector2d(287,2077));
    const OrthonormalLegendre3D ref(2);const CartesianPeriodicFaces3D periodic{true,true,true};
    const CartesianHexMesh3D mesh(0,1,0,1,0,1,4,2,2,ref,periodic);
    const auto local=buildStaticLocalCartesianMesh3D(0,1,0,1,0,1,4,2,2,ref,StaticElementPartition3D(4,2,2,mpi.rank(),mpi.size()),periodic);
    const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
    Field3D global(7,ref.numNodes(),mesh.numElements());
    mpiCollectiveTry(comm,"PE3D test initialization",[&] {
      for(int e=0;e<mesh.numElements();++e) for(int q=0;q<ref.numNodes();++q) {
        const double x=mesh.x()(q,e),y=mesh.y()(q,e),z=mesh.z()(q,e);
        const Eigen::Vector2d partial=e%2==0 ? Eigen::Vector2d(1+.01*e,0):Eigen::Vector2d(0,.15+.001*e);
        const double theta=eq.thermodynamicTheta(partial)*(1+.03*std::cos(e+.7*x));
        const auto value=eq.primitiveToConservativeWithTheta(.2+.01*e,-.1+.02*y,.3+.03*z,
            2+.05*std::sin(x+y+z),partial,theta);
        for(int v=0;v<7;++v) global.var(v)(q,e)=value(v);
      }
    });
    const auto state=extractLocalField3D(global,local);
    const auto& ghosts=exchange.exchangeFaceStates(state);
    mpiCollectiveTry(comm,"PE3D seven-variable ghost check",[&] {
      require(ghosts.size()==local.mpiInterfaceFaces().size() && !ghosts.empty(),"Seven-variable exchange did not exercise interfaces.");
      for(int f=0;f<exchange.numInterfaces();++f) {
        const auto& face=local.mpiInterfaceFaces()[f];
        require(ghosts[f].rows()==ref.numFaceNodes() && ghosts[f].cols()==7,"Incorrect pressure-equilibrium MPI payload shape.");
        for(int a=0;a<ref.numFaceNodes();++a) {
          const int matched=face.matchedNeighborNode(a%ref.numNodes1D(),a/ref.numNodes1D(),ref.numNodes1D());
          const int remoteNode=ref.faceNodeIndices()(face.neighborLocalFaceInElement,matched);
          const auto expected=node(global,remoteNode,face.neighborGlobalElement);
          const Eigen::VectorXd actual=ghosts[f].row(a).transpose();
          require((actual-expected).isZero(0),"MPI lost a momentum/energy/species/theta value.");
          require(eq.isAdmissible(actual,0,1e-12),"MPI rejected a pure medium with exactly absent component.");
          require(actual(4)==0 || actual(5)==0,"Exchange introduced trace contamination of missing species.");
          require(eq.theta(actual)==expected(6),"MPI reset transported theta from composition.");
          require(std::abs(eq.pressure(actual)-eq.pressure(expected))<1e-14 &&
              std::abs(eq.temperature(actual)-eq.temperature(expected))<1e-14 &&
              std::abs(eq.pressureClosureMismatch(actual)-eq.pressureClosureMismatch(expected))<1e-14,
              "MPI thermodynamic/closure diagnostic mismatch.");
          const int q=ref.faceNodeIndices()(face.localFaceInElement,a),row=face.localFaceInElement*ref.numFaceNodes()+a;
          const auto minus=node(state,q,face.localElement);
          const Eigen::Vector3d normal(local.mesh().faceNormalsX()(row,face.localElement),
              local.mesh().faceNormalsY()(row,face.localElement),local.mesh().faceNormalsZ()(row,face.localElement));
          require((eq.nonconservativeInterfaceFluctuation(minus,actual,normal)-
              eq.nonconservativeInterfaceFluctuation(minus,expected,normal)).isZero(0),"MPI theta interface-product input mismatch.");
        }
      }
    });
    const auto localTotals=totals(ref,local.mesh(),state),expectedTotals=totals(ref,mesh,global);
    for(int v=0;v<7;++v)
      require(std::abs(mpiAllReduceSum(localTotals(v),comm)-expectedTotals(v))<2e-13,"Distributed seven-field integral differs from serial.");
    auto bad=state;
    if(mpi.rank()==0) bad.var(eq.thetaIndex())(0,0)=0;
    bool caught=false;
    try {
      mpiCollectiveTry(comm,"PE3D intentional one-rank inadmissible state",[&] {
        for(int e=0;e<bad.numElements();++e) for(int q=0;q<ref.numNodes();++q)
          if(!eq.isAdmissible(node(bad,q,e),0,1e-12)) throw std::invalid_argument("theta must be positive.");
      });
    } catch(const std::runtime_error&) { caught=true; }
    require(mpiAllReduceMin(caught ? 1.:0.,comm)==1,"Invalid theta did not fail collectively.");
    const auto& again=exchange.exchangeFaceStates(state);
    mpiCollectiveTry(comm,"PE3D cache recovery",[&] {
      for(const auto& face:again) require(face.cols()==7 && face.allFinite(),"Seven-variable cache reuse failed.");
    });
    if(mpi.isRoot()) std::cout<<"Pressure-equilibrium Euler3D equation MPI regression passed: degree=2, ranks=4, mesh=4x2x2, variables=7, dofs=3024; no time evolution.\n";
    return 0;
  } catch(const std::exception& error) { std::cerr<<error.what()<<'\n';return 1; }
}
