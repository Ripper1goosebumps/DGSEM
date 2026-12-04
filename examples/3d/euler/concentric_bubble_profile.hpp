#pragma once

#include "spherical_implosion_mixture_reference.hpp"

namespace dgsem::examples::spherical_implosion {

inline double heliumMoleFraction(const Parameters& p,double y) {
  // Mole fraction, also the geometric mixing fraction for initially isothermal,
  // pressure-balanced pure gases. It is not an independently transported VOF.
  return y*p.gasConstantHelium/p.mixtureR(y);
}
struct BubbleProfile {
  double radius=0,inner=0,outer=0,width=0;
  double incident=0,transmitted=0,outward=0,incidentMach=0,transmittedMach=0;
  bool hasInterface=false;
};
inline BubbleProfile bubbleProfile(const Parameters& p,const std::vector<double>& r,
    const std::vector<MixturePrimitive>& w,int support=2) {
  if(r.size()!=w.size() || r.size()<3 || support<1)throw std::invalid_argument("Invalid bubble radial profile.");
  BubbleProfile b;
  const auto crossing=[&](double level) {
    double result=0;
    for(std::size_t i=0;i+1<r.size();++i) {
      const double a=heliumMoleFraction(p,w[i](3)),c=heliumMoleFraction(p,w[i+1](3));
      if(a>=level && c<level)result=r[i]+(r[i+1]-r[i])*(a-level)/(a-c);
    }
    return result; // outermost decreasing crossing; 0 means absent, never a measured zero radius
  };
  b.radius=crossing(.5);b.inner=crossing(.9);b.outer=crossing(.1);
  b.hasInterface=b.radius>0;b.width=b.inner>0 && b.outer>0?b.outer-b.inner:0;
  double incidentStrength=0,transmittedStrength=0,outwardStrength=0;
  for(int i=2;i+1<int(r.size());++i) {
    if(r[i+1]>1.1*p.shockRadius)break;
    const int l=std::max(0,i-support),h=std::min(int(r.size())-1,i+1+support);
    const auto& a=w[l];const auto& c=w[h];
    const double jump=c(0)-a(0),compression=a(1)-c(1);
    if(std::abs(jump)<1e-7*std::max(a(0),c(0)) || compression<=1e-6)continue;
    const double speed=(c(0)*c(1)-a(0)*a(1))/jump;
    const double gradient=(w[i+1](2)-w[i](2))/(r[i+1]-r[i]),position=.5*(r[i]+r[i+1]);
    const auto acoustic=[&](const MixturePrimitive& q){return std::sqrt(std::max(p.mixtureGamma(q(3)),1+1/q(4))*q(2)/q(0));};
    const double machIn=(a(1)-speed)/acoustic(a),machOut=(speed-c(1))/acoustic(c);
    // Never classify the material-gradient band as a shock. A pressure jump,
    // compression and a supersonic RH-speed estimate are all required. Regions
    // separate an air-side incident candidate from a He-side transmitted one.
    const double x=heliumMoleFraction(p,.5*(w[i](3)+w[i+1](3)));
    if(gradient>0 && c(2)>1.01*a(2) && speed<0 && machIn>1.001) {
      if(x<.1 && (!b.hasInterface || position>b.outer) && gradient>incidentStrength) {
        incidentStrength=gradient;b.incident=position;b.incidentMach=machIn;
      }
      if(x>.9 && b.hasInterface && position<b.inner && gradient>transmittedStrength) {
        transmittedStrength=gradient;b.transmitted=position;b.transmittedMach=machIn;
      }
    }
    if(-gradient>outwardStrength && a(2)>1.01*c(2) && speed>0 && machOut>1.001 && (x<.1 || x>.9)) {
      outwardStrength=-gradient;b.outward=position;
    }
  }
  return b;
}
inline double heliumMassRadius(const RadialMixtureSolver& solver,double fraction) {
  const double target=fraction*solver.totals()(3);if(target<=0)return 0;
  const double dr=solver.physics().parameters().referenceRadius/solver.states().size();double mass=0;
  for(std::size_t i=0;i<solver.states().size();++i) {
    const double increment=4*pi*solver.volumes()[i]*solver.states()[i](3);
    if(increment>0 && mass+increment>=target)
      return std::cbrt(std::pow(i*dr,3)+(target-mass)/increment*(std::pow((i+1)*dr,3)-std::pow(i*dr,3)));
    mass+=increment;
  }
  return 0;
}
inline double analyticHeliumMass(const Parameters& p) {
  return 4*pi*std::pow(p.bubbleRadius,3)/3*p.pressure/(p.gasConstantHelium*p.temperature);
}
inline double referenceHeliumMass(const Reference& ref,double time) {
  auto hi=std::upper_bound(ref.times.begin(),ref.times.end(),time)-ref.times.begin();
  hi=std::clamp<decltype(hi)>(hi,1,ref.times.size()-1);
  const double a=(time-ref.times[hi-1])/(ref.times[hi]-ref.times[hi-1]);
  const double dr=ref.parameters.referenceRadius/ref.radii.size();double mass=0;
  for(std::size_t i=0;i<ref.radii.size();++i) {
    const auto& l=ref.mixtureValues[(hi-1)*ref.radii.size()+i];const auto& h=ref.mixtureValues[hi*ref.radii.size()+i];
    mass+=4*pi*(std::pow((i+1)*dr,3)-std::pow(i*dr,3))/3*((1-a)*l(0)*l(3)+a*h(0)*h(3));
  }
  return mass;
}
} // namespace dgsem::examples::spherical_implosion
