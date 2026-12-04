#pragma once

#include "dgsem3d.hpp"
#include "tensor_analysis_3d.hpp"

#include <array>
#include <cmath>

namespace dgsem::examples::ns3d {

constexpr double kPi = 3.141592653589793238462643383279502884;

// Analytic value, time derivative, spatial gradient and spatial Hessian.
// Only elementary product rules are used; no finite-difference source terms.
struct ScalarJet {
  double value = 0.0;
  double time = 0.0;
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
  Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
};
inline ScalarJet operator+(const ScalarJet& a, const ScalarJet& b) {
  return {a.value+b.value, a.time+b.time, a.gradient+b.gradient, a.hessian+b.hessian};
}
inline ScalarJet operator*(double a, const ScalarJet& b) {
  return {a*b.value, a*b.time, a*b.gradient, a*b.hessian};
}
inline ScalarJet operator*(const ScalarJet& a, const ScalarJet& b) {
  return {a.value*b.value, a.time*b.value+a.value*b.time,
      a.gradient*b.value+a.value*b.gradient,
      a.hessian*b.value+a.value*b.hessian+
          a.gradient*b.gradient.transpose()+b.gradient*a.gradient.transpose()};
}
inline ScalarJet wave(double mean, double amplitude, const Eigen::Vector3d& mode,
                      double frequency, const Eigen::Vector3d& x, double time,
                      double phase = 0.0) {
  const Eigen::Vector3d k = 2*kPi*mode;
  const double theta = k.dot(x)-2*kPi*frequency*time+phase;
  const double derivative = amplitude*std::cos(theta);
  return {mean+amplitude*std::sin(theta), -2*kPi*frequency*derivative,
      derivative*k, -amplitude*std::sin(theta)*(k*k.transpose())};
}

// Shared analytic conservative source for any W=(rho,u,v,w,T) jet field.
// Keep the constitutive divergence independent of the discrete BR1 operator.
inline EulerState3D navierStokesManufacturedSource3D(const std::array<ScalarJet,5>& w,
    const CompressibleNavierStokesDiffusion3D& diffusion) {
  const auto pressure=w[0]*w[4];
  const auto kinetic=.5*(w[0]*(w[1]*w[1]+w[2]*w[2]+w[3]*w[3]));
  const auto energy=(1.0/(diffusion.equation().gamma()-1))*pressure+kinetic;
  const std::array<ScalarJet,5> u{{w[0],w[0]*w[1],w[0]*w[2],w[0]*w[3],energy}};
  EulerState3D result;
  for (int v=0; v<5; ++v) result(v)=u[v].time;
  for (int d=0; d<3; ++d) {
    result(0)+=(w[0]*w[d+1]).gradient(d);
    for (int v=0; v<3; ++v) {
      auto flux=w[0]*w[v+1]*w[d+1];
      if (v==d) flux=flux+pressure;
      result(v+1)+=flux.gradient(d);
    }
    result(4)+=((energy+pressure)*w[d+1]).gradient(d);
  }
  Eigen::Matrix3d g;
  Eigen::Vector3d divStress,velocity;
  for (int i=0; i<3; ++i) {
    g.row(i)=w[i+1].gradient.transpose();
    velocity(i)=w[i+1].value;
    double gradDiv=0;
    for (int j=0; j<3; ++j) gradDiv+=w[j+1].hessian(i,j);
    divStress(i)=diffusion.dynamicViscosity()*(w[i+1].hessian.trace()+gradDiv/3.0);
  }
  const Eigen::Matrix3d stress=diffusion.dynamicViscosity()*
      (g+g.transpose()-(2.0/3.0)*g.trace()*Eigen::Matrix3d::Identity());
  result.segment<3>(1)-=divStress;
  result(4)-=velocity.dot(divStress)+stress.cwiseProduct(g).sum()+
      diffusion.thermalConductivity()*w[4].hessian.trace();
  return result; // S=U_t+div(F_inviscid)-div(F_viscous)
}

class ManufacturedSolution3D {
 public:
  ManufacturedSolution3D(double gamma = 1.4, double mu = 0.01, double prandtl = 0.72)
      : equation_(gamma), diffusion_(equation_, mu, prandtl) {}
  const EulerEquation3D& equation() const noexcept { return equation_; }
  double mu() const noexcept { return diffusion_.dynamicViscosity(); }
  double prandtl() const noexcept { return diffusion_.prandtl(); }

  // W=(rho,u,v,w,T); all variables depend on space and time. p=rho*T.
  std::array<ScalarJet,5> jets(const Eigen::Vector3d& x, double time) const {
    return {{wave(2,.10,{1,1,1},.5,x,time),
        wave(.3,.08,{1,-1,1},.7,x,time),
        wave(-.2,.07,{1,1,-1},.9,x,time,.3),
        wave(.1,.06,{-1,1,1},1.1,x,time,.7),
        wave(1,.05,{2,-1,1},.8,x,time,.5)}};
  }
  EulerState3D primitive(const Eigen::Vector3d& x, double time) const {
    const auto w = jets(x,time);
    return {w[0].value,w[1].value,w[2].value,w[3].value,w[0].value*w[4].value};
  }
  EulerState3D conservative(const Eigen::Vector3d& x, double time) const {
    const auto p = primitive(x,time);
    return equation_.primitiveToConservative(p(0),p(1),p(2),p(3),p(4));
  }
  Eigen::Matrix<double,5,3> gradient(const Eigen::Vector3d& x, double time) const {
    const auto w = jets(x,time);
    Eigen::Matrix<double,5,3> result;
    for (int v=0; v<5; ++v) result.row(v)=w[v].gradient.transpose();
    return result;
  }
  EulerState3D source(const Eigen::Vector3d& x, double time) const {
    return navierStokesManufacturedSource3D(jets(x,time),diffusion_);
  }

 private:
  EulerEquation3D equation_;
  CompressibleNavierStokesDiffusion3D diffusion_;
};

struct PrimitiveErrors {
  EulerState3D rmsL2=EulerState3D::Zero();
  EulerState3D linf=EulerState3D::Zero();
  double combinedRmsL2=0;
  double volume=0; // same overintegrated geometry measure used by the errors
  double temperatureRmsL2=0,temperatureLinf=0;
};
template<class ExactSolution>
inline PrimitiveErrors errors(const DGHyperbolicParabolicOperator3D& spatial,
    const Field3D& state, const ExactSolution& exact, double time) {
  validateParabolicMesh3D(spatial.reference(),spatial.mesh());
  if (state.numVars()!=5 || state.numNodesPerElement()!=spatial.reference().numNodes() ||
      state.numElements()!=spatial.numElements())
    throw std::invalid_argument("NS MMS analysis: incompatible state shape.");
  const OrthonormalLegendre3D analysis(2*spatial.reference().degree()+3);
  const auto& line=spatial.reference().lineReference();
  const Eigen::MatrixXd inverse=line.vandermonde().colPivHouseholderQr().solve(
      Eigen::MatrixXd::Identity(line.numNodes(),line.numNodes()));
  Eigen::MatrixXd p(analysis.numNodes1D(),line.numNodes());
  for (int q=0; q<p.rows(); ++q) p.row(q)=line.evalBasis(analysis.nodes1D()(q)).transpose()*inverse;
  PrimitiveErrors result;
  double volume=0;
  const auto& mesh=spatial.mesh();
  for (int e=0; e<mesh.numElements(); ++e) {
    const auto x=interpolate(mesh.x().col(e),p);
    const auto y=interpolate(mesh.y().col(e),p);
    const auto z=interpolate(mesh.z().col(e),p);
    // Evaluate derivatives of the actual coordinate polynomial at analysis
    // nodes, then form det(dx/dxi). Interpolating nodal J itself would alias
    // its higher polynomial degree; a single J(0,e) assumes affine cells.
    const Eigen::MatrixXd* derivatives[] = {&mesh.xr(),&mesh.xs(),&mesh.xt(),
        &mesh.yr(),&mesh.ys(),&mesh.yt(),&mesh.zr(),&mesh.zs(),&mesh.zt()};
    std::array<Eigen::VectorXd,9> geometry;
    for (int d=0; d<9; ++d) geometry[d]=interpolate(derivatives[d]->col(e),p);
    std::array<Eigen::VectorXd,5> post;
    for (int v=0; v<5; ++v) post[v]=interpolate(state.var(v).col(e),p);
    for (int q=0; q<analysis.numNodes(); ++q) {
      EulerState3D u;
      for (int v=0; v<5; ++v) u(v)=post[v](q);
      const auto numerical=exact.equation().conservativeToPrimitive(u);
      const auto analytical=exact.primitive({x(q),y(q),z(q)},time);
      const EulerState3D difference=numerical-analytical;
      const double temperatureError=numerical(4)/numerical(0)-analytical(4)/analytical(0);
      Eigen::Matrix3d derivative;
      derivative << geometry[0](q),geometry[1](q),geometry[2](q),
                    geometry[3](q),geometry[4](q),geometry[5](q),
                    geometry[6](q),geometry[7](q),geometry[8](q);
      const double jacobian=derivative.determinant();
      if (!std::isfinite(jacobian) || jacobian<=0 || !difference.allFinite())
        throw std::runtime_error("NS MMS analysis: invalid geometry or error at analysis nodes.");
      const double weight=analysis.weights()(q)*jacobian;
      volume+=weight;
      result.rmsL2.array()+=weight*difference.array().square();
      result.linf=result.linf.cwiseMax(difference.cwiseAbs());
      result.temperatureRmsL2+=weight*temperatureError*temperatureError;
      result.temperatureLinf=std::max(result.temperatureLinf,std::abs(temperatureError));
    }
  }
  if (!std::isfinite(volume) || volume<=0)
    throw std::runtime_error("NS MMS analysis: invalid integration volume.");
  result.volume=volume;
  result.rmsL2=(result.rmsL2/volume).array().sqrt().matrix();
  result.combinedRmsL2=std::sqrt(result.rmsL2.squaredNorm()/5.0);
  result.temperatureRmsL2=std::sqrt(result.temperatureRmsL2/volume);
  return result;
}

}  // namespace dgsem::examples::ns3d
