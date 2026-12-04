#include "dgsem/operators/3d/pressure_equilibrium_volume_integral_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/fluxes/3d/pressure_equilibrium_numerical_flux_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
const Equation& requireEquation(const HyperbolicEquation3D& generic) {
  const auto* eq=dynamic_cast<const Equation*>(&generic);
  if(!eq) throw std::invalid_argument("Pressure-equilibrium volume requires PressureEquilibriumMulticomponentEulerEquation3D.");
  return *eq;
}
Eigen::VectorXd node(const Field3D& u,int q,int e) {
  Eigen::VectorXd value(u.numVars());for(int v=0;v<u.numVars();++v) value(v)=u.var(v)(q,e);return value;
}
Eigen::Vector3d metric(const Mesh3D& m,int d,int q,int e) {
  if(d==0) return {m.ja1x()(q,e),m.ja1y()(q,e),m.ja1z()(q,e)};
  if(d==1) return {m.ja2x()(q,e),m.ja2y()(q,e),m.ja2z()(q,e)};
  return {m.ja3x()(q,e),m.ja3y()(q,e),m.ja3z()(q,e)};
}
bool pairedFlux(const HyperbolicNumericalFlux3D& f) {
  return dynamic_cast<const PressureEquilibriumHLLCFlux3D*>(&f) || dynamic_cast<const PressureEquilibriumRusanovFlux3D*>(&f);
}
void checkDG(const VolumeIntegral3D& volume,PressureEquilibriumThetaVolumeForm3D form) {
  if(dynamic_cast<const StandardVolumeIntegral3D*>(&volume) && form==PressureEquilibriumThetaVolumeForm3D::kStandardAdvective) return;
  if(const auto* fd=dynamic_cast<const FluxDifferencingVolumeIntegral3D*>(&volume))
    if(dynamic_cast<const PressureEquilibriumSplitVolumeFlux3D*>(&fd->volumeFlux()) && form==PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit) return;
  throw std::invalid_argument("Pressure-equilibrium volume: pair Standard with advective theta or pressure-equilibrium split FD with split theta.");
}
Eigen::VectorXd split(const HyperbolicEquation3D& generic,const Eigen::VectorXd& a,const Eigen::VectorXd& b,int d) {
  const auto& eq=requireEquation(generic);
  const Eigen::Vector3d ua=eq.velocity(a),ub=eq.velocity(b),um=.5*ua+.5*ub;
  const double pa=eq.pressure(a),pb=eq.pressure(b),pm=.5*pa+.5*pb;
  Eigen::VectorXd flux=Eigen::VectorXd::Zero(eq.numVars());
  flux.segment(4,eq.numComponents())=(.5*eq.partialDensities(a)+.5*eq.partialDensities(b))*um(d);
  const double mass=flux.segment(4,eq.numComponents()).sum();
  flux.head<3>()=mass*um;flux(d)+=pm;
  flux(3)=mass*.5*ua.dot(ub)+(.5*pa*eq.theta(a)+.5*pb*eq.theta(b))*um(d)+.5*(pa*ub(d)+pb*ua(d));
  if(!flux.allFinite()) throw std::runtime_error("Nonfinite pressure-equilibrium split flux.");
  return flux;
}
}  // namespace

Eigen::VectorXd PressureEquilibriumSplitVolumeFlux3D::fluxX(const HyperbolicEquation3D& e,const Eigen::VectorXd& a,const Eigen::VectorXd& b) const { return split(e,a,b,0); }
Eigen::VectorXd PressureEquilibriumSplitVolumeFlux3D::fluxY(const HyperbolicEquation3D& e,const Eigen::VectorXd& a,const Eigen::VectorXd& b) const { return split(e,a,b,1); }
Eigen::VectorXd PressureEquilibriumSplitVolumeFlux3D::fluxZ(const HyperbolicEquation3D& e,const Eigen::VectorXd& a,const Eigen::VectorXd& b) const { return split(e,a,b,2); }

PressureEquilibriumVolumeIntegral3D::PressureEquilibriumVolumeIntegral3D(
    std::shared_ptr<VolumeIntegral3D> conservative,PressureEquilibriumThetaVolumeForm3D form)
    : conservative_(std::move(conservative)),form_(form) {
  if(!conservative_) throw std::invalid_argument("Pressure-equilibrium volume requires a nonnull strategy.");
  if(form_!=PressureEquilibriumThetaVolumeForm3D::kStandardAdvective && form_!=PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit)
    throw std::invalid_argument("Unknown pressure-equilibrium theta volume form.");
  if(const auto* hg=dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(conservative_.get())) {
    checkDG(hg->defaultVolumeIntegral(),form_);checkDG(hg->highOrderVolumeIntegral(),form_);
    if(!pairedFlux(hg->lowOrderFlux()) || hg->lowOrderReconstruction()!=SubcellFiniteVolumeReconstruction3D::kFirstOrder)
      throw std::invalid_argument("Pressure-equilibrium HG requires a paired flux and first-order subcells.");
  } else if(const auto* fv=dynamic_cast<const SubcellFiniteVolumeIntegral3D*>(conservative_.get())) {
    if(!pairedFlux(fv->numericalFlux()) || fv->reconstruction()!=SubcellFiniteVolumeReconstruction3D::kFirstOrder)
      throw std::invalid_argument("Pressure-equilibrium FV requires a paired flux and first-order subcells.");
  } else checkDG(*conservative_,form_);
}
std::string PressureEquilibriumVolumeIntegral3D::name() const {
  return "PressureEquilibriumVolumeIntegral3D("+conservative_->name()+", theta="+
      (form_==PressureEquilibriumThetaVolumeForm3D::kStandardAdvective ? "advective":"split")+")";
}
bool PressureEquilibriumVolumeIntegral3D::supportsNonconservativeEquation(const HyperbolicEquation3D& e) const { return dynamic_cast<const Equation*>(&e)!=nullptr; }

void PressureEquilibriumVolumeIntegral3D::addTheta(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,
    const HyperbolicEquation3D& generic,const Field3D& u,const Eigen::VectorXd& alpha,Field3D& rhs) const {
  const auto& eq=requireEquation(generic);const int n=ref.numNodes1D();
  if(u.numVars()!=eq.numVars() || u.numNodesPerElement()!=ref.numNodes() || u.numElements()!=mesh.numElements() ||
      alpha.size()!=mesh.numElements()) throw std::invalid_argument("Pressure-equilibrium theta field/alpha shape mismatch.");
  rhs.assertCompatible(u,"pressure-equilibrium theta RHS");
  const auto& derivative=ref.differentiationMatrix1D();
  for(int e=0;e<mesh.numElements();++e) {
    if(!std::isfinite(alpha(e)) || alpha(e)<0 || alpha(e)>1) throw std::invalid_argument("Invalid pressure-equilibrium alpha.");
    if(alpha(e)==1) continue;
    Eigen::Matrix<double,Eigen::Dynamic,3> velocity(ref.numNodes(),3);
    for(int q=0;q<ref.numNodes();++q) velocity.row(q)=eq.velocity(node(u,q,e)).transpose();
    for(int k=0;k<n;++k) for(int j=0;j<n;++j) for(int i=0;i<n;++i) {
      const int q=ref.volumeNodeIndex(i,j,k);const double jac=mesh.jacobians()(q,e);
      if(!std::isfinite(jac) || !(jac>0)) throw std::invalid_argument("Invalid theta volume Jacobian.");
      double value=0;
      for(int d=0;d<3;++d) for(int a=0;a<n;++a) {
        const int other=ref.volumeNodeIndex(d==0 ? a:i,d==1 ? a:j,d==2 ? a:k);
        const int index=d==0 ? i:(d==1 ? j:k);
        const double jump=u.var(eq.thetaIndex())(other,e)-u.var(eq.thetaIndex())(q,e);
        const Eigen::Vector3d v=form_==PressureEquilibriumThetaVolumeForm3D::kStandardAdvective ?
            Eigen::Vector3d(velocity.row(q).transpose()):Eigen::Vector3d((.5*velocity.row(q)+.5*velocity.row(other)).transpose());
        // On curved meshes the advective product must use the same metric
        // placement as D(Ja*F). Writing D(Ja*theta)-theta*D(Ja) is consistent
        // by the metric identities and preserves a constant-pressure contact
        // without assuming a discrete Leibniz rule for Ja and theta.
        const Eigen::Vector3d g=form_==PressureEquilibriumThetaVolumeForm3D::kStandardAdvective ?
            metric(mesh,d,other,e):.5*(metric(mesh,d,q,e)+metric(mesh,d,other,e));
        value+=derivative(index,a)*v.dot(g)*jump;
      }
      rhs.var(eq.thetaIndex())(q,e)-=(1-alpha(e))*value/jac;
    }
  }
}
Field3D PressureEquilibriumVolumeIntegral3D::computeVolumeRHS(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,
    const HyperbolicEquation3D& eq,const Field3D& u) const {
  requireEquation(eq);Eigen::VectorXd alpha=Eigen::VectorXd::Zero(mesh.numElements());Field3D rhs;
  if(const auto* hg=dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(conservative_.get()))
    rhs=hg->computeVolumeRHSAndBlendingWeights(ref,mesh,eq,u,alpha);
  else {
    rhs=conservative_->computeVolumeRHS(ref,mesh,eq,u);
    if(dynamic_cast<const SubcellFiniteVolumeIntegral3D*>(conservative_.get())) alpha.setOnes();
  }
  addTheta(ref,mesh,eq,u,alpha,rhs);return rhs;
}
Field3D PressureEquilibriumVolumeIntegral3D::computeVolumeRHSWithBlendingWeights(
    const OrthonormalLegendre3D& ref,const Mesh3D& mesh,
    const HyperbolicEquation3D& eq,const Field3D& u,const Eigen::VectorXd& alpha) const {
  requireEquation(eq);
  const auto* hg=dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(conservative_.get());
  if(!hg) throw std::invalid_argument("Supplied PE blending weights require an HG strategy.");
  auto rhs=hg->computeVolumeRHSWithBlendingWeights(ref,mesh,eq,u,alpha);
  addTheta(ref,mesh,eq,u,alpha,rhs);
  return rhs;
}
Field3D PressureEquilibriumVolumeIntegral3D::computeVolumeRHSWithMPIInterfaceFaces(const OrthonormalLegendre3D& ref,
    const Mesh3D& mesh,const HyperbolicEquation3D& eq,const Field3D& u,const StaticLocalMesh3D& local,MPI_Comm comm) const {
  const MPIInterfaceExchangeCache3D exchange(local,ref,comm);
  return computeVolumeRHSWithMPIInterfaceFaces(ref,mesh,eq,u,local,exchange);
}
Field3D PressureEquilibriumVolumeIntegral3D::computeVolumeRHSWithMPIInterfaceFaces(const OrthonormalLegendre3D& ref,
    const Mesh3D& mesh,const HyperbolicEquation3D& eq,const Field3D& u,const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) const {
  Eigen::VectorXd alpha;Field3D rhs;
  mpiCollectiveTry(exchange.communicator(),"PE3D volume validation",[&] {
    requireEquation(eq);exchange.validateFor(local,ref);
    if(local.meshPtr().get()!=&mesh) throw std::invalid_argument("PE3D volume mesh mismatch.");
    alpha=Eigen::VectorXd::Zero(mesh.numElements());
  });
  if(const auto* hg=dynamic_cast<const VolumeIntegralShockCapturingHG3D*>(conservative_.get()))
    rhs=hg->computeMPIVolumeRHSAndBlendingWeights(ref,mesh,eq,u,local,exchange,alpha);
  else {
    rhs=conservative_->computeVolumeRHSWithMPIInterfaceFaces(ref,mesh,eq,u,local,exchange);
    if(dynamic_cast<const SubcellFiniteVolumeIntegral3D*>(conservative_.get())) alpha.setOnes();
  }
  mpiCollectiveTry(exchange.communicator(),"PE3D theta volume",[&] { addTheta(ref,mesh,eq,u,alpha,rhs); });
  return rhs;
}

}  // namespace dgsem
