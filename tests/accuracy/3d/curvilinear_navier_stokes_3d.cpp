#include "tests/common/test_utils_3d.hpp"
#include "examples/3d/navier_stokes/manufactured_solution_3d.hpp"
#include "examples/3d/navier_stokes/curvilinear_mms_mesh_3d.hpp"

#include <iostream>

namespace {
using namespace dgsem;
using dgsem::test::require;
namespace ns = dgsem::examples::ns3d;

double maximum(const Field3D& field) {
  double result=0;
  for (int v=0; v<field.numVars(); ++v) {
    require(field.var(v).allFinite(),"Non-finite curved NS result.");
    result=std::max(result,field.var(v).cwiseAbs().maxCoeff());
  }
  return result;
}
void near(double value,double expected,double tolerance,const char* message) {
  require(std::isfinite(value) && std::isfinite(expected) && std::abs(value-expected)<tolerance,message);
}
std::shared_ptr<CompressibleNavierStokesDiffusion3D> model(double mu=.01) {
  return std::make_shared<CompressibleNavierStokesDiffusion3D>(EulerEquation3D(1.4),mu,.72);
}
DGSpatialOperator3D hyper(const OrthonormalLegendre3D& reference,std::shared_ptr<Mesh3D> mesh,bool split) {
  std::shared_ptr<VolumeIntegral3D> volume=std::make_shared<StandardVolumeIntegral3D>();
  if (split) volume=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<EulerRanochaFlux3D>());
  return {reference,mesh,std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>(),volume};
}

void freeStreamAndHeat() {
  for (int degree : {2,3,4}) for (int geometryDegree : {2,degree,degree+1}) {
    const OrthonormalLegendre3D reference(degree), geometryReference(geometryDegree);
    auto mesh=std::make_shared<CurvilinearHexMesh3D>(3,2,2,reference,geometryReference,
        ns::periodicMmsMapping3D(),CartesianPeriodicFaces3D{true,true,true});
    require(mesh->jacobians().maxCoeff()>1.05*mesh->jacobians().minCoeff(),"Test needs nonconstant J.");
    require(maxDiscreteMetricIdentityResidual3D(reference,*mesh)<2e-14,"Curved metric identity failed.");
    auto diffusion=model();
    auto br1=std::make_shared<BR1ParabolicOperator3D>(reference,mesh,diffusion);
    auto euler=hyper(reference,mesh,true);
    auto constant=euler.sample([](double,double,double) {
      return EulerEquation3D(1.4).primitiveToConservative(2,.3,-.2,.1,2);
    });
    const auto gradient=br1->computeGradient(constant);
    require(maximum(gradient.dWdx())<2e-12 && maximum(gradient.dWdy())<2e-12 &&
        maximum(gradient.dWdz())<2e-12,"Curved constant gradient is not zero.");
    require(maximum(br1->computeParabolicRHS(constant))<2e-11,"Curved viscous free stream failed.");
    // Constant Cartesian vector flux has zero conservative divergence only
    // if the discrete metric identities hold.
    ViscousFluxField3D flux{Field3D(1,reference.numNodes(),mesh->numElements()),
        Field3D(1,reference.numNodes(),mesh->numElements()),Field3D(1,reference.numNodes(),mesh->numElements())};
    flux.fluxX.var(0).setConstant(.3); flux.fluxY.var(0).setConstant(-.2); flux.fluxZ.var(0).setConstant(.7);
    require(maximum(computeViscousVolumeDivergence3D(reference,flux,*mesh))<3e-12,"Constant flux has nonzero curved divergence.");
    for (bool split : {false,true}) {
      const auto h=hyper(reference,mesh,split);
      DGHyperbolicParabolicOperator3D op(h,br1);
      require(maximum(op.computeRHS(constant))<3e-11,"Full curved NS free stream failed.");
      auto zero=DGHyperbolicParabolicOperator3D(h,std::make_shared<BR1ParabolicOperator3D>(reference,mesh,model(0)));
      const auto zeroRhs=zero.computeRHS(constant), eulerRhs=h.computeHyperbolicRHS(constant);
      require(maximum(zeroRhs-eulerRhs)==0,"Curved mu=0 did not exactly recover Euler.");
      for (auto rk : std::vector<std::shared_ptr<HyperbolicParabolicTimeIntegrator3D>>{
          std::make_shared<RK4HyperbolicParabolicIntegrator3D>(),std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>(),
          std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>()}) {
        auto state=constant;
        DGHyperbolicParabolicSolver3D(op,rk).advanceOneStep(state,0,1e-5);
        require(maximum(state-constant)<1e-13,"Curved RK did not preserve free stream.");
      }
    }
    // Pure thermal conduction instantaneously isolates the adjoint pairing
    // of BR1 gradient and conservative divergence, including discontinuities.
    auto state=euler.sample([](double x,double y,double z) {
      const double temperature=1+.05*std::sin(2*ns::kPi*x)*std::cos(2*ns::kPi*y)*std::sin(2*ns::kPi*z);
      return EulerEquation3D(1.4).primitiveToConservative(2,0,0,0,2*temperature);
    });
    for (int e=0; e<mesh->numElements(); ++e) state.var(4).col(e).array()+=.03*(e%3);
    const auto rhs=br1->computeParabolicRHS(state);
    const auto g=br1->computeGradient(state);
    const auto w=br1->computeGradientVariables(state);
    double pairing=0,norm=0;
    for (int v=0; v<5; ++v) {
      double integral=0;
      for (int e=0; e<mesh->numElements(); ++e)
        integral+=(reference.weights().array()*mesh->jacobians().col(e).array()*rhs.var(v).col(e).array()).sum();
      near(integral,0,3e-12,"Curved periodic viscous RHS is not conservative.");
    }
    for (int e=0; e<mesh->numElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      const double weight=reference.weights()(q)*mesh->jacobians()(q,e);
      pairing+=weight*w.var(4)(q,e)*rhs.var(4)(q,e);
      norm+=weight*(std::pow(g.dWdx().var(4)(q,e),2)+std::pow(g.dWdy().var(4)(q,e),2)+std::pow(g.dWdz().var(4)(q,e),2));
    }
    require(pairing<0 && norm>0,"Curved heat conduction has incorrect sign.");
    near(pairing,-diffusion->thermalConductivity()*norm,3e-12,"Curved BR1 SBP adjoint identity failed.");
    // Independent reconstruction of the pointwise conservative CFL bound.
    double rate=0;
    for (int e=0; e<mesh->numElements(); ++e) for (int q=0; q<reference.numNodes(); ++q) {
      Eigen::Matrix3d b;
      b << mesh->rx()(q,e),mesh->ry()(q,e),mesh->rz()(q,e),mesh->sx()(q,e),mesh->sy()(q,e),mesh->sz()(q,e),
           mesh->tx()(q,e),mesh->ty()(q,e),mesh->tz()(q,e);
      rate=std::max(rate,.25*diffusion->maxDiffusivity(EulerEquation3D(1.4).primitiveToConservative(2,0,0,0,2))*
          (b*b.transpose()).cwiseAbs().sum()*std::pow(reference.numNodes1D(),4));
    }
    near(br1->estimateParabolicDt(state,.15),.15/rate,1e-15,"Curved parabolic CFL bound is inconsistent.");
  }
}

void polynomialGradientAndAnalysis() {
  const OrthonormalLegendre3D reference(3);
  auto mesh=std::make_shared<CurvilinearHexMesh3D>(2,2,2,reference,[](double r,double s,double t) {
    return Eigen::Vector3d(r+.08*s*t,s+.06*r*t,t+.05*r*s);
  });
  BR1ParabolicOperator3D br1(reference,mesh,model(),std::make_shared<ExtrapolateParabolicBoundary3D>());
  DGSpatialOperator3D sampler(reference,mesh,std::make_shared<EulerEquation3D>(1.4),std::make_shared<RusanovFlux3D>(),
      std::make_shared<HyperbolicBoundaryRegistry3D>());
  const auto state=sampler.sample([](double x,double y,double z) {
    const double rho=2+.1*x,temperature=1+.1*x+.02*y+.03*z;
    return EulerEquation3D(1.4).primitiveToConservative(rho,.3+.1*y,-.2+.1*z,.1+.1*x,rho*temperature);
  });
  const auto gradient=br1.computeGradient(state);
  Eigen::Matrix<double,5,3> expected;
  expected << .1,0,0, 0,.1,0, 0,0,.1, .1,0,0, .1,.02,.03;
  const Field3D* components[] = {&gradient.dWdx(),&gradient.dWdy(),&gradient.dWdz()};
  for (int d=0; d<3; ++d) for (int v=0; v<5; ++v)
    require((components[d]->var(v).array()-expected(v,d)).abs().maxCoeff()<3e-13,"Curved representable physical gradient is not exact.");
  // Non-affine J with a known integral. The old J(0,e) path is incorrect.
  auto volumeMesh=std::make_shared<CurvilinearHexMesh3D>(2,2,2,reference,[](double r,double s,double t) {
    return Eigen::Vector3d(.5*(r+1)+.03*(r*r*r-r),.5*(s+1),.5*(t+1));
  },CartesianPeriodicFaces3D{true,true,true});
  auto h=hyper(reference,volumeMesh,true);
  DGHyperbolicParabolicOperator3D op(h,std::make_shared<BR1ParabolicOperator3D>(reference,volumeMesh,model()));
  const ns::ManufacturedSolution3D exact;
  const auto initial=h.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},0); });
  const auto error=ns::errors(op,initial,exact,0);
  near(error.volume,1,3e-14,"Curved analysis did not integrate the coordinate determinant.");
  require(error.rmsL2.allFinite() && error.combinedRmsL2>0,"Invalid curved MMS analysis.");
  // A Q3 geometry whose determinant contains r^6*s^6*t^6. LGL N=3
  // integrates only through degree 5, so even interpolating nodal J aliases
  // its volume. The exact determinant integral is known independently.
  auto highDeterminant=std::make_shared<CurvilinearHexMesh3D>(1,1,1,reference,[](double r,double s,double t) {
    const double product=r*r*s*s*t*t;
    return Eigen::Vector3d(.5*(r+1)+.04*r*product,
        .5*(s+1)+.03*s*product,.5*(t+1)+.02*t*product);
  });
  auto hh=hyper(reference,highDeterminant,true);
  DGHyperbolicParabolicOperator3D highOp(hh,std::make_shared<BR1ParabolicOperator3D>(reference,
      highDeterminant,model(),std::make_shared<ExtrapolateParabolicBoundary3D>()));
  const auto highState=hh.sample([&](double x,double y,double z) { return exact.conservative({x,y,z},0); });
  const auto highError=ns::errors(highOp,highState,exact,0);
  const double exactVolume=1+(2.0/9)*(.04+.03+.02)+(4.0/25)*(.04*.03+.03*.02+.02*.04)+
      (8.0/49)*.04*.03*.02;
  near(highError.volume,exactVolume,4e-14,"Analysis determinant was aliased by nodal-J interpolation.");
  const double nodalVolume=(reference.weights().array()*highDeterminant->jacobians().col(0).array()).sum();
  require(std::abs(nodalVolume-exactVolume)>1e-8,"High-degree determinant test did not expose nodal-J aliasing.");
  const auto p=Eigen::MatrixXd::Identity(reference.numNodes1D(),reference.numNodes1D());
  const Eigen::VectorXd values=Eigen::VectorXd::LinSpaced(reference.numNodes(),0,1);
  require((ns::interpolate(values,p)-values).isZero(0),"Tensor analysis interpolation changed identity data.");
}

void invalidGeometry() {
  const OrthonormalLegendre3D reference(3);
  auto mesh=std::make_shared<CurvilinearHexMesh3D>(3,2,2,reference,ns::periodicMmsMapping3D(),
      CartesianPeriodicFaces3D{true,true,true});
  const auto rejected=[&] {
    bool caught=false;
    try { BR1ParabolicOperator3D bad(reference,mesh,model()); }
    catch (const std::invalid_argument&) { caught=true; }
    return caught;
  };
  // Test-only corruption of genuinely non-const storage, restored immediately.
  auto& j=const_cast<Eigen::MatrixXd&>(mesh->jacobians());
  const double oldJ=j(0,0); j(0,0)=-oldJ;
  const bool negative=rejected(); j(0,0)=oldJ;
  require(negative,"Negative curved J was accepted.");
  auto& rx=const_cast<Eigen::MatrixXd&>(mesh->rx());
  const double oldRx=rx(0,0); rx(0,0)+=.1;
  const bool inverse=rejected(); rx(0,0)=oldRx;
  require(inverse,"Mismatched Ja/J was accepted.");
  auto& ja=const_cast<Eigen::MatrixXd&>(mesh->ja1x());
  const double oldJa=ja(21,0),oldInverse=rx(21,0); ja(21,0)+=.01; rx(21,0)=ja(21,0)/j(21,0);
  const bool identity=rejected(); ja(21,0)=oldJa; rx(21,0)=oldInverse;
  require(identity,"Broken discrete metric identity was accepted.");
  // Reverse all three pieces of the face geometry consistently: only the
  // new comparison to the volume metric trace can detect this error.
  auto& nx=const_cast<Eigen::MatrixXd&>(mesh->faceScaledNormalsX());
  auto& ny=const_cast<Eigen::MatrixXd&>(mesh->faceScaledNormalsY());
  auto& nz=const_cast<Eigen::MatrixXd&>(mesh->faceScaledNormalsZ());
  auto& ux=const_cast<Eigen::MatrixXd&>(mesh->faceNormalsX());
  auto& uy=const_cast<Eigen::MatrixXd&>(mesh->faceNormalsY());
  auto& uz=const_cast<Eigen::MatrixXd&>(mesh->faceNormalsZ());
  for (auto* a : {&nx,&ny,&nz,&ux,&uy,&uz}) (*a)(0,0)*=-1;
  const bool face=rejected();
  for (auto* a : {&nx,&ny,&nz,&ux,&uy,&uz}) (*a)(0,0)*=-1;
  require(face,"Face metric inconsistent with its volume trace was accepted.");
}
}  // namespace

int main() {
  freeStreamAndHeat(); polynomialGradientAndAnalysis(); invalidGeometry();
  std::cout << "3D curved NS metrics/free-stream/SBP/conservation/analysis tests passed\n";
}
