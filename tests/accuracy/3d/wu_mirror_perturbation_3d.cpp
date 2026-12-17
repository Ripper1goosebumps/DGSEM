#include "examples/3d/navier_stokes/adaptive_wu_air_sf6_implosion_3d.hpp"
#include <iostream>
#include <iomanip>

namespace {
using namespace dgsem;
namespace wu=examples::wu_sf6;
void check(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}

void geometryTests() {
  wu::Parameters p;const wu::Problem original(p);
  p.perturbationForm="smooth-mirror";const wu::Problem smooth(p);
  const auto* fit=smooth.smoothPerturbation();
  check(fit && fit->degree()==96 && fit->peakDegree()==44,"Smooth default bandlimit/actual spectral peak is incorrect");
  check(fit->retainedFraction()>.999 && fit->retainedFraction()<1,"Smooth fit loses the reference dominant scales");
  // Independent angular integration of radius, radius^2 and radius^3, using
  // a finer rule than the construction and the actual public geometry API.
  const auto q=wu::WuMirrorPerturbation3D::quadrature(180);
  const auto azimuth=wu::WuMirrorPerturbation3D::quadrature(256);
  std::array<double,3> old{{0,0,0}},now{{0,0,0}};
  for(std::size_t i=0;i<q.nodes.size();++i)for(std::size_t j=0;j<azimuth.nodes.size();++j) {
    const double mu=q.nodes[i],phi=azimuth.nodes[j]*wu::pi/2,s=std::sqrt(1-mu*mu);
    const Eigen::Vector3d x(s*std::cos(phi),s*std::sin(phi),mu);
    const double a=original.radiusAt(x)/p.radius,b=smooth.radiusAt(x)/p.radius,w=q.weights[i]*azimuth.weights[j];
    for(int n=0;n<3;++n){old[n]+=w*std::pow(a,n+1);now[n]+=w*std::pow(b,n+1);}
  }
  const double oldRMS=std::sqrt(old[1]-old[0]*old[0]),newRMS=std::sqrt(now[1]-now[0]*now[0]);
  check(std::abs(newRMS/oldRMS-1)<1e-8,"Independent smooth/reference RMS mismatch");
  check(std::abs(now[2]/old[2]-1)<1e-11,"Independent smooth/reference volume mismatch");
  check(std::abs(newRMS-fit->rmsRadiusRatio())<1e-11,"Smooth spherical-polynomial RMS differs from coefficient audit");
  std::cout<<std::setprecision(12)<<"Geometry: RMS original/smooth [m]="<<p.radius*oldRMS<<'/'<<p.radius*newRMS
    <<", sharp volume ratio="<<now[2]/old[2]<<", retained variance="<<fit->retainedFraction()<<", peak ell="<<fit->peakDegree()<<'\n';

  // All three separate reflections, including points near poles and edges.
  for(const Eigen::Vector3d x:{Eigen::Vector3d(.034,.051,.067),Eigen::Vector3d(0,0,.1),
      Eigen::Vector3d(1e-9,0,.1),Eigen::Vector3d(0,.1,0),Eigen::Vector3d(.1,0,0)}) {
    const double r=smooth.radiusAt(x);
    check(std::isfinite(r) && r>=smooth.interfaceRadiusBounds()[0] && r<=smooth.interfaceRadiusBounds()[1],"Smooth geometry violates finite conservative bounds");
    for(int bits=0;bits<8;++bits) {
      auto mirror=x;for(int d=0;d<3;++d)if(bits&(1<<d))mirror(d)=-mirror(d);
      check(std::abs(smooth.radiusAt(mirror)-r)<1e-15,"Smooth geometry violates a separate coordinate reflection");
    }
  }
  OrthonormalLegendre3D ref(3);const auto& D=ref.differentiationMatrix1D();
  for(int d=0;d<3;++d) {
    Eigen::Vector3d direction(.57,.43,.68);direction(d)=0;direction.normalize();
    const Eigen::Vector3d point=direction*smooth.radiusAt(direction);
    double coarse=0,fine=0;
    for(double h:{.003125,.0015625,.00078125,.000390625}) {
      double derivative=0;
      for(int i=0;i<4;++i) {
        auto at=point;at(d)=h*.5*(ref.nodes1D()(i)+1);
        const auto q=smooth.initial(at);derivative+=2/h*D(0,i)*q(5)/(q(4)+q(5));
      }
      if(h==.003125)coarse=std::abs(derivative);fine=std::abs(derivative);
      std::cout<<"Smooth one-sided dY/dn: plane="<<d<<", h="<<h<<", derivative="<<derivative<<'\n';
    }
    check(fine<.03 && (fine<.03*coarse || fine<1e-9),"Smooth normal derivative does not converge to zero");
  }
  const auto geometry=wu::initialGeometry(smooth,3);
  check(geometry.bubbleRadiusMaximum==smooth.interfaceRadiusBounds()[1] &&
        geometry.bubbleRadiusMinimum==smooth.interfaceRadiusBounds()[0],"AMR still uses the old +/-A envelope");
  for(int wave:{4,16}) {
    wu::WuMirrorPerturbation3D alternative(wave,std::max(8,3*wave),.01);
    check(alternative.retainedFraction()>.99,"Runtime wavenumber does not retune the smooth fit");
  }
  p.perturbation=false;const wu::Problem disabled(p);
  check(disabled.radiusAt({.1,.2,.3})==p.radius && !disabled.smoothPerturbation(),"Perturbation OFF does not restore the exact sphere");
  p.perturbation=true;p.amplitude=0;const wu::Problem zero(p);
  check(zero.radiusAt({.1,.2,.3})==p.radius,"Zero amplitude does not restore the exact sphere");
  bool rejected=false;try{wu::WuMirrorPerturbation3D tooLow(32,32,.03);}catch(const std::invalid_argument&){rejected=true;}
  check(rejected,"A bandlimit losing the principal scales was accepted");
  p.perturbationForm="original";p.amplitude=.03;const wu::Problem preserved(p);
  for(const Eigen::Vector3d x:{Eigen::Vector3d(.1,.2,.3),Eigen::Vector3d(-.07,.03,-.06)}) {
    const auto a=x.cwiseAbs().eval();const double theta=std::acos(a.z()/a.norm()),phi=std::atan2(a.y(),a.x());
    const double expected=p.radius*(1+p.amplitude*std::cos(p.wavenumber*theta)*std::cos(p.wavenumber*std::sin(theta)*phi));
    check(preserved.radiusAt(x)==expected,"Original geometry was changed by the new switch");
  }
}
}
int main() {try{geometryTests();std::cout<<"Wu smooth mirror perturbation tests passed.\n";return 0;}
  catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
