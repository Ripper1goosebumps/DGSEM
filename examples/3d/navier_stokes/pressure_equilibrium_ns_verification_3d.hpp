#pragma once
#include "manufactured_solution_3d.hpp"
#include "curvilinear_mms_mesh_3d.hpp"

namespace dgsem::examples::pe_ns3d {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
using Model=PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
using ns3d::ScalarJet;using ns3d::wave;using ns3d::interpolate;
constexpr double pi=ns3d::kPi;
inline ScalarJet constant(double value){ScalarJet j;j.value=value;return j;}
inline ScalarJet reciprocal(const ScalarJet& a){
  if(!std::isfinite(a.value) || a.value<=0)throw std::invalid_argument("PE MMS reciprocal requires positive value.");
  const double r=1/a.value;return {r,-r*r*a.time,-r*r*a.gradient,2*r*r*r*(a.gradient*a.gradient.transpose())-r*r*a.hessian};
}
// Only its value/spatial gradient are used to form div(Fv). Mixed time and
// third spatial derivatives are deliberately not needed by this source.
inline ScalarJet derivative(const ScalarJet& a,int d){ScalarJet j;j.value=a.gradient(d);j.gradient=a.hessian.row(d).transpose();return j;}

class VerificationSolution3D {
 public:
  VerificationSolution3D(std::string problem="mms",double mu=.01,double conductivity=.02,double diffusivity=.005,
      std::string transport="constant",double prandtl=.72,bool stationary=false)
      :problem_(std::move(problem)),transportName_(std::move(transport)),mu_(mu),kappa_(conductivity),d_(diffusivity),pr_(prandtl),stationary_(stationary),
       equation_(problem_=="diffusion"?Eigen::Vector2d(1.4,1.4):Eigen::Vector2d(1.4,5./3),
           transportName_=="chapman-enskog"?Eigen::Vector2d(287,2077):Eigen::Vector2d(1,2077./287)) {
    if(problem_!="mms" && problem_!="diffusion" && problem_!="uniform")throw std::invalid_argument("PE NS problem: mms, diffusion or uniform.");
    // Equal thermodynamic labels isolate an exact scalar species diffusion.
    if(problem_=="diffusion")equation_=Equation(Eigen::Vector2d(1.4,1.4),Eigen::Vector2d(1,1));
    if(transportName_=="constant")transport_=std::make_shared<ConstantMulticomponentTransport3D>(mu_,kappa_,Eigen::Vector2d::Constant(d_));
    else if(transportName_=="mu-pr"){transport_=std::make_shared<ConstantMuPrNoSpeciesDiffusion3D>(2,mu_,pr_);d_=0;}
    else if(transportName_=="chapman-enskog"){
      if(problem_!="uniform")throw std::invalid_argument("Chapman-Enskog standalone verification currently supports uniform only; MMS source assumes constant mu and D.");
      transport_=std::make_shared<BinaryChapmanEnskogTransport3D>(std::array<ChapmanEnskogSpeciesTransportData3D,2>{{{28.97,78.6,3.711,.71},{4.002602,10.2,2.551,2./3}}});
    }else throw std::invalid_argument("PE NS transport: constant, mu-pr or chapman-enskog.");
    diffusion_=std::make_shared<Model>(equation_,transport_);
  }
  const Equation& equation() const noexcept{return equation_;}
  std::shared_ptr<Model> diffusion() const noexcept{return diffusion_;}
  const std::string& problem() const noexcept{return problem_;}
  const std::string& transportName() const noexcept{return transportName_;}
  double diffusivity() const noexcept{return d_;}
  // (rho,u,v,w,T,Y_He), all periodic. theta is initialized from the caloric
  // mixture for the exact field; the numerical theta is never reset.
  std::array<ScalarJet,6> jets(const Eigen::Vector3d& x,double time) const {
    if(problem_=="mms")return {{wave(2,.1,{1,1,1},.5,x,time),wave(.3,.08,{1,-1,1},.7,x,time),
        wave(-.2,.07,{1,1,-1},.9,x,time,.3),wave(.1,.06,{-1,1,1},1.1,x,time,.7),
        wave(1,.05,{2,-1,1},.8,x,time,.5),wave(.3,.08,{-1,2,1},.6,x,time,.2)}};
    if(problem_=="uniform")return {{constant(1.2),constant(stationary_?0:.3),constant(stationary_?0:-.2),constant(stationary_?0:.1),
        constant(transportName_=="chapman-enskog"?300:1),constant(.25)}};
    auto y=wave(0,.1*std::exp(-12*pi*pi*d_*time),{1,1,1},.2,x,time);
    y.time-=12*pi*pi*d_*y.value;y.value+=.4;
    return {{constant(1),constant(.3),constant(-.2),constant(.1),constant(1),y}};
  }
  std::array<ScalarJet,7> conservativeJets(const Eigen::Vector3d& x,double t) const {
    const auto w=jets(x,t);const auto y=w[5],air=constant(1)+(-1.)*y;
    const auto cv=equation_.heatCapacitiesCv()(0)*air+equation_.heatCapacitiesCv()(1)*y;
    const auto r=equation_.gasConstants()(0)*air+equation_.gasConstants()(1)*y;
    return {{w[0]*w[1],w[0]*w[2],w[0]*w[3],w[0]*cv*w[4]+.5*w[0]*(w[1]*w[1]+w[2]*w[2]+w[3]*w[3]),
        w[0]*air,w[0]*y,cv*reciprocal(r)}};
  }
  Eigen::VectorXd conservative(const Eigen::Vector3d& x,double t) const {
    const auto u=conservativeJets(x,t);Eigen::VectorXd q(7);for(int v=0;v<7;++v)q(v)=u[v].value;return q;
  }
  Eigen::VectorXd source(const Eigen::Vector3d& x,double t) const {
    if(problem_!="mms")return Eigen::VectorXd::Zero(7);
    const auto w=jets(x,t);const auto u=conservativeJets(x,t);const auto air=constant(1)+(-1.)*w[5];
    const auto cp=equation_.heatCapacitiesCp()(0)*air+equation_.heatCapacitiesCp()(1)*w[5];
    const auto r=equation_.gasConstants()(0)*air+equation_.gasConstants()(1)*w[5];const auto pressure=w[0]*r*w[4];
    const auto conductivity=transportName_=="mu-pr"?(mu_/pr_)*cp:constant(kappa_);
    Eigen::VectorXd result(7);for(int v=0;v<6;++v)result(v)=u[v].time;
    result(6)=u[6].time;for(int d=0;d<3;++d)result(6)+=w[d+1].value*u[6].gradient(d);
    ScalarJet divergence;for(int d=0;d<3;++d)divergence=divergence+derivative(w[d+1],d);
    for(int d=0;d<3;++d){
      for(int v=0;v<3;++v){auto f=u[v]*w[d+1];if(v==d)f=f+pressure;result(v)+=f.gradient(d);}
      result(3)+=((u[3]+pressure)*w[d+1]).gradient(d);
      result(4)+=(u[4]*w[d+1]).gradient(d);result(5)+=(u[5]*w[d+1]).gradient(d);
      ScalarJet energy;
      for(int i=0;i<3;++i){auto stress=mu_*(derivative(w[i+1],d)+derivative(w[d+1],i));if(i==d)stress=stress+(-2*mu_/3)*divergence;
        result(i)-=stress.gradient(d);energy=energy+w[i+1]*stress;}
      const auto j=d_*w[0]*derivative(w[5],d);
      energy=energy+conductivity*derivative(w[4],d)+(equation_.heatCapacitiesCp()(1)-equation_.heatCapacitiesCp()(0))*w[4]*j;
      result(3)-=energy.gradient(d);result(4)+=j.gradient(d);result(5)-=j.gradient(d);
    }
    return result;
  }
  // Observables: five primitive fields, T, Y_He, theta, and two partial rho.
  Eigen::VectorXd observable(const Eigen::VectorXd& q) const {
    Eigen::VectorXd v(10);v<<equation_.density(q),equation_.velocity(q),equation_.pressure(q),equation_.temperature(q),
        equation_.massFractions(q)(1),equation_.theta(q),q(4),q(5);return v;
  }
 private:
  std::string problem_,transportName_;double mu_,kappa_,d_,pr_;bool stationary_;
  Equation equation_;std::shared_ptr<MulticomponentTransportClosure3D> transport_;std::shared_ptr<Model> diffusion_;
};
struct Errors {
  Eigen::VectorXd l2=Eigen::VectorXd::Zero(10),linf=Eigen::VectorXd::Zero(10);
  double combined=0,volume=0;
};
// Integrate raw squared errors; reduce MPI sums before taking square roots.
template<class Solution>
inline Errors localErrors(const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const Field3D& u,
    const Solution& exact,double time){
  const OrthonormalLegendre3D analysis(2*ref.degree()+3);const auto& line=ref.lineReference();
  const Eigen::MatrixXd inv=line.vandermonde().colPivHouseholderQr().solve(Eigen::MatrixXd::Identity(line.numNodes(),line.numNodes()));
  Eigen::MatrixXd p(analysis.numNodes1D(),line.numNodes());for(int q=0;q<p.rows();++q)p.row(q)=line.evalBasis(analysis.nodes1D()(q)).transpose()*inv;
  Errors e;
  for(int cell=0;cell<u.numElements();++cell){
    const auto x=interpolate(mesh.x().col(cell),p),y=interpolate(mesh.y().col(cell),p),z=interpolate(mesh.z().col(cell),p);
    std::array<Eigen::VectorXd,7> post;for(int v=0;v<7;++v)post[v]=interpolate(u.var(v).col(cell),p);
    const Eigen::MatrixXd* derivatives[]={&mesh.xr(),&mesh.xs(),&mesh.xt(),&mesh.yr(),&mesh.ys(),&mesh.yt(),&mesh.zr(),&mesh.zs(),&mesh.zt()};
    std::array<Eigen::VectorXd,9> geometry;for(int d=0;d<9;++d)geometry[d]=interpolate(derivatives[d]->col(cell),p);
    for(int q=0;q<analysis.numNodes();++q){Eigen::VectorXd v(7);for(int c=0;c<7;++c)v(c)=post[c](q);
      const auto error=(exact.observable(v)-exact.observable(exact.conservative({x(q),y(q),z(q)},time))).eval();
      Eigen::Matrix3d g;g<<geometry[0](q),geometry[1](q),geometry[2](q),geometry[3](q),geometry[4](q),geometry[5](q),geometry[6](q),geometry[7](q),geometry[8](q);
      const double jac=g.determinant();if(!std::isfinite(jac) || jac<=0 || !error.allFinite())throw std::runtime_error("PE NS analysis invalid geometry/state.");
      const double weight=analysis.weights()(q)*jac;e.volume+=weight;e.l2.array()+=weight*error.array().square();e.linf=e.linf.cwiseMax(error.cwiseAbs());
    }
  }return e;
}
}  // namespace dgsem::examples::pe_ns3d
