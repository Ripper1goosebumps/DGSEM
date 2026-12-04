#pragma once

#include <Eigen/Dense>
#include <array>
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

namespace dgsem::examples::pullin_implosion {
inline constexpr double pi=3.1415926535897932384626433832795;

// Orthonormal REAL harmonics: integral(Y_lm^2 dOmega)=1, Condon--Shortley phase.
// Ordering within l: m=0, cos(m=1), sin(m=1), ... . No geometric data are imported.
template<class Function>
void harmonics(const Eigen::Vector3d& direction,int maximumDegree,Function&& use) {
  if(maximumDegree<0 || maximumDegree>128)throw std::invalid_argument("Spherical harmonic degree outside [0,128].");
  static const auto diagonalNormalization=[] {
    std::array<double,129> values{};
    for(int m=0;m<=128;++m)values[m]=std::exp(.5*(std::log((2*m+1)/(4*pi))-std::lgamma(2*m+1.)));
    return values;
  }();
  const double radius=direction.norm();
  const double z=radius>0?std::clamp(direction.z()/radius,-1.,1.):1.;
  const double s=std::sqrt(std::max(0.,1-z*z)),xy=std::hypot(direction.x(),direction.y());
  const double cp=xy>0?direction.x()/xy:1.,sp=xy>0?direction.y()/xy:0.;
  double diagonal=1,cm=1,sm=0;
  for(int m=0;m<=maximumDegree;++m) {
    if(m) {diagonal*=-(2*m-1)*s;const double next=cm*cp-sm*sp;sm=sm*cp+cm*sp;cm=next;}
    // The normalization is advanced recursively to avoid lgamma in the hot path.
    double normalization=diagonalNormalization[m];
    double previous=0,value=diagonal;
    for(int l=m;l<=maximumDegree;++l) {
      if(l>m) {
        const double next=l==m+1?(2*m+1)*z*value:
            ((2*l-1)*z*value-(l+m-1)*previous)/(l-m);
        previous=value;value=next;
        normalization*=std::sqrt(double(2*l+1)/(2*l-1)*double(l-m)/(l+m));
      }
      const double y=normalization*value;
      if(m==0)use(l,0,y);else {use(l,2*m-1,std::sqrt(2.)*y*cm);use(l,2*m,std::sqrt(2.)*y*sm);}
    }
  }
}

struct AngularNode {Eigen::Vector3d direction;double weight;};
inline std::vector<AngularNode> angularGrid(int polar,int azimuthal) {
  if(polar<2 || azimuthal<4)throw std::invalid_argument("Angular grid is too small.");
  std::vector<AngularNode> nodes;nodes.reserve(polar*azimuthal);
  for(int i=0;i<polar;++i) {
    double z=std::cos(pi*(i+.75)/(polar+.5)),derivative=0;
    for(int iteration=0;iteration<30;++iteration) {
      double p0=1,p1=z;for(int l=2;l<=polar;++l){const double p=((2*l-1)*z*p1-(l-1)*p0)/l;p0=p1;p1=p;}
      derivative=polar*(z*p1-p0)/(z*z-1);const double step=p1/derivative;z-=step;
      if(std::abs(step)<4e-16)break;
    }
    double p0=1,p1=z;for(int l=2;l<=polar;++l){const double p=((2*l-1)*z*p1-(l-1)*p0)/l;p0=p1;p1=p;}
    derivative=polar*(z*p1-p0)/(z*z-1);
    const double weight=1/((1-z*z)*derivative*derivative)/azimuthal;
    for(int j=0;j<azimuthal;++j) {
      const double phi=2*pi*j/azimuthal;
      nodes.push_back({{std::sqrt(1-z*z)*std::cos(phi),std::sqrt(1-z*z)*std::sin(phi),z},weight});
    }
  }
  return nodes; // weights sum to one (spherical mean, not the solid-angle integral)
}

class PullinInterface {
 public:
  PullinInterface(double radius,bool enabled,int dominant,double relativeAmplitude,unsigned seed,bool unitPower=true)
      :radius_(radius),enabled_(enabled),dominant_(dominant),amplitude_(relativeAmplitude) {
    if(!std::isfinite(radius) || radius<=0 || dominant<2 || dominant>64 ||
        !std::isfinite(relativeAmplitude) || relativeAmplitude<0 || relativeAmplitude>.2)
      throw std::invalid_argument("Invalid Pullin radius, degree or characteristic amplitude.");
    sigma_=dominant/30.;low_=std::max(2,static_cast<int>(std::floor(dominant-6*sigma_)));
    high_=static_cast<int>(std::ceil(dominant+6*sigma_));
    coefficients_.resize(high_+1);powers_.resize(high_+1,0);
    std::mt19937 random(seed);
    for(int l=low_;l<=high_;++l) {
      const double C=std::exp(-.5*std::pow((l-dominant)/sigma_,2))/(4*(2*dominant+1)*sigma_*std::sqrt(2*pi));
      auto& values=coefficients_[l];values.resize(2*l+1);double sum=0;
      for(auto& value:values) {value=std::cos(2*pi*(double(random())+.5)/4294967296.);sum+=value*value;}
      // Pullin uses <Y_lm^2>_Omega=1 (Part 2, eq. 4.4), whereas harmonics()
      // uses integral(Y_lm^2)=1. Store coefficients in the latter basis so
      // field evaluation AND subsequent orthonormal spectral analysis agree.
      const double conversion=unitPower?4*pi:1.;
      for(auto& value:values)value*=std::sqrt(conversion*(2*l+1)*C/sum);
      powers_[l]=conversion*(2*l+1)*C;variance_+=powers_[l]/(4*pi);
      bound_+=std::sqrt((2*l+1)*powers_[l]/(4*pi));
    }
    if(amplitude_*bound_>=.9)throw std::invalid_argument("Pullin perturbation lower radius bound is unsafe.");
  }
  double field(const Eigen::Vector3d& direction) const {
    double f=0;if(!active())return f;
    harmonics(direction,high_,[&](int l,int m,double y){if(l>=low_)f+=coefficients_[l][m]*y;});return f;
  }
  double radius(const Eigen::Vector3d& direction) const {return radius_*(1-amplitude_*std::abs(field(direction)));}
  double minimumRadiusBound() const {return radius_*(1-(active()?amplitude_*bound_:0));}
  double maximumRadiusBound() const {return radius_;}
  double fieldVariance() const {return variance_;}
  double sigma() const {return sigma_;}
  int lowDegree() const {return low_;}
  int highDegree() const {return high_;}
  bool active() const {return enabled_ && amplitude_>0;}
  const std::vector<std::vector<double>>& coefficients() const {return coefficients_;}
  const std::vector<double>& degreePowers() const {return powers_;}
 private:
  double radius_,amplitude_,sigma_=0,variance_=0,bound_=0;bool enabled_;int dominant_,low_=0,high_=0;
  std::vector<std::vector<double>> coefficients_;std::vector<double> powers_;
};
}  // namespace dgsem::examples::pullin_implosion
