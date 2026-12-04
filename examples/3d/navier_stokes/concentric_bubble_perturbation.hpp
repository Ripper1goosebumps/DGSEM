#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace dgsem::examples::spherical_implosion {

struct BubblePerturbationOptions {
  bool enabled=false;
  int degree=4,seed=42,projectionDepth=3;
  double amplitude=.03; // RMS radial displacement / angular mean radius
  void validate() const {
    if(degree<2 || degree>64 || degree%2 || seed<0 || projectionDepth<0 || projectionDepth>6 ||
        !std::isfinite(amplitude) || amplitude<0 || amplitude>.2)
      throw std::invalid_argument("Perturbation requires an even degree in [2,64], nonnegative seed, RMS amplitude in [0,0.2], and projection depth in [0,6].");
  }
};

// A real, fixed-degree spherical harmonic with random coefficients. All m are
// included. Sum(c_m^2)=4*pi gives exactly zero spherical mean and unit RMS.
// An even degree guarantees inversion symmetry, so a complete centred bubble
// has zero geometric centroid. A scalar rescaling preserves its volume.
// This is a coarse-grid perturbation, not Pullin's abs(Gaussian-wavepacket).
class SphericalBubblePerturbation {
 public:
  static constexpr double kPi=3.1415926535897932384626433832795;
  explicit SphericalBubblePerturbation(double radius,BubblePerturbationOptions options={})
      : radius_(radius),options_(options) {
    options_.validate();
    if(!active())return;
    if(!std::isfinite(radius_) || radius_<=0)throw std::invalid_argument("Invalid bubble radius.");
    const int l=options_.degree;
    coefficients_.resize(2*l+1);normalization_.resize(l+1);
    std::mt19937 random(static_cast<std::uint32_t>(options_.seed));
    const auto uniform=[&](){return (double(random())+.5)/4294967296.;};
    // Explicit Box-Muller transformation avoids implementation-dependent
    // std::normal_distribution sequences between standard libraries.
    double norm=0;
    for(int m=0;m<2*l+1;++m) {
      const double u=uniform(),v=uniform();
      coefficients_[m]=std::sqrt(-2*std::log(u))*std::cos(2*kPi*v);
      norm+=coefficients_[m]*coefficients_[m];
    }
    for(double& c:coefficients_)c*=std::sqrt(4*kPi/norm);
    for(int m=0;m<=l;++m)
      normalization_[m]=std::sqrt((2*l+1)/(4*kPi)*std::exp(std::lgamma(l-m+1.)-std::lgamma(l+m+1.)));
    if(options_.amplitude*fieldBound()>=.9)
      throw std::invalid_argument("Perturbation amplitude/degree gives an unsafe lower radius bound; reduce the amplitude.");
    const auto quadrature=angularQuadrature();double cubeMean=0;
    for(const auto& q:quadrature) {
      const double r=1+options_.amplitude*field(q.direction);
      cubeMean+=q.weight*r*r*r;
    }
    volumeScale_=1/std::cbrt(cubeMean);
  }
  struct AngularPoint { Eigen::Vector3d direction;double weight; };
  const BubblePerturbationOptions& options() const {return options_;}
  bool active() const {return options_.enabled && options_.amplitude>0;}
  const std::vector<double>& coefficients() const {return coefficients_;}
  double fieldBound() const {return std::sqrt(2*options_.degree+1.);}
  double volumeScale() const {return volumeScale_;}
  double meanRadius() const {return radius_*volumeScale_;}
  double minimumRadiusBound() const {return active()?meanRadius()*(1-options_.amplitude*fieldBound()):radius_;}
  double maximumRadiusBound() const {return active()?meanRadius()*(1+options_.amplitude*fieldBound()):radius_;}
  double field(const Eigen::Vector3d& x) const {
    if(!active())return 0;
    const double r=x.norm();if(r==0)return 0;
    const double z=std::clamp(x.z()/r,-1.,1.),s=std::sqrt(std::max(0.,1-z*z));
    const double xy=std::hypot(x.x(),x.y()),cp=xy>0?x.x()/xy:1.,sp=xy>0?x.y()/xy:0.;
    double diagonal=1,cosine=1,sine=0,result=0;
    const int l=options_.degree;
    for(int m=0;m<=l;++m) {
      if(m>0) {
        diagonal*=-(2*m-1)*s;
        const double next=cosine*cp-sine*sp;sine=sine*cp+cosine*sp;cosine=next;
      }
      double previous=diagonal,value=diagonal;
      if(l>m) {
        value=(2*m+1)*z*diagonal;
        for(int n=m+2;n<=l;++n) {
          const double next=((2*n-1)*z*value-(n+m-1)*previous)/(n-m);
          previous=value;value=next;
        }
      }
      if(m==0)result=coefficients_[0]*normalization_[0]*value;
      else result+=std::sqrt(2.)*normalization_[m]*value*(coefficients_[2*m-1]*cosine+coefficients_[2*m]*sine);
    }
    return result;
  }
  double radius(const Eigen::Vector3d& direction) const {
    return meanRadius()*(1+(active()?options_.amplitude*field(direction):0.));
  }
  // Tensor GL(mu) x uniform(phi), normalized to a spherical mean. It integrates
  // the cubic radius and quadratic field moments to roundoff for this degree.
  std::vector<AngularPoint> angularQuadrature() const {
    const int n=(3*options_.degree+2)/2+1,azimuths=4*options_.degree+2;
    std::vector<AngularPoint> points;points.reserve(n*azimuths);
    for(int i=0;i<n;++i) {
      double z=std::cos(kPi*(i+.75)/(n+.5)),derivative=0;
      for(int iteration=0;iteration<30;++iteration) {
        double a=1,b=z;
        for(int j=2;j<=n;++j){const double c=((2*j-1)*z*b-(j-1)*a)/j;a=b;b=c;}
        derivative=n*(z*b-a)/(z*z-1);const double delta=b/derivative;z-=delta;
        if(std::abs(delta)<4e-16)break;
      }
      double a=1,b=z;
      for(int j=2;j<=n;++j){const double c=((2*j-1)*z*b-(j-1)*a)/j;a=b;b=c;}
      derivative=n*(z*b-a)/(z*z-1);
      const double weight=1/((1-z*z)*derivative*derivative)/azimuths;
      const double s=std::sqrt(std::max(0.,1-z*z));
      for(int j=0;j<azimuths;++j) {
        const double phi=2*kPi*j/azimuths;
        points.push_back({{s*std::cos(phi),s*std::sin(phi),z},weight});
      }
    }
    return points;
  }
  double volumeFraction(const Eigen::Vector3d& low,const Eigen::Vector3d& high) const {
    return fraction(low,high,options_.projectionDepth);
  }
 private:
  double fraction(const Eigen::Vector3d& low,const Eigen::Vector3d& high,int depth) const {
    double nearest=0,farthest=0;
    for(int d=0;d<3;++d) {
      const double a=low(d),b=high(d);nearest+=a>0?a*a:b<0?b*b:0;farthest+=std::max(a*a,b*b);
    }
    if(nearest>=maximumRadiusBound()*maximumRadiusBound())return 0;
    if(farthest<=minimumRadiusBound()*minimumRadiusBound())return 1;
    const Eigen::Vector3d mid=.5*(low+high),half=.5*(high-low);
    const double r=mid.norm(),d=half.norm();
    // Bound radius variation over the box using the spherical-harmonic
    // gradient addition theorem, then recurse only genuinely uncertain cuts.
    if(r>d) {
      const double angular=std::asin(std::min(1.,d/r));
      const double lip=meanRadius()*options_.amplitude*
          std::sqrt(options_.degree*(options_.degree+1.)*(2*options_.degree+1.));
      const double variation=d+lip*angular,level=r-radius(mid);
      if(level>variation)return 0;if(level<-variation)return 1;
    }
    double sum=0;
    if(depth==0) {
      constexpr double gauss=.57735026918962576451;
      for(int z:{-1,1})for(int y:{-1,1})for(int x:{-1,1}) {
        const Eigen::Vector3d p=mid+gauss*half.cwiseProduct(Eigen::Vector3d(x,y,z));
        sum+=p.norm()<radius(p)?1.:0.;
      }
    } else {
      for(int z=0;z<2;++z)for(int y=0;y<2;++y)for(int x=0;x<2;++x) {
        Eigen::Vector3d a,b;
        for(int d=0;d<3;++d){const bool upper=(d==0?x:d==1?y:z)!=0;a(d)=upper?mid(d):low(d);b(d)=upper?high(d):mid(d);}
        sum+=fraction(a,b,depth-1);
      }
    }
    return sum/8;
  }
  double radius_,volumeScale_=1;
  BubblePerturbationOptions options_;
  std::vector<double> coefficients_,normalization_;
};

} // namespace dgsem::examples::spherical_implosion
