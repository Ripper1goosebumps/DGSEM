#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dgsem::examples::pullin_implosion {

// Chisnell, JFM 354 (1998), Sections 3--4, spherical geometry s=3.
// This is an algebraic similarity profile, NOT a time-marched radial solution.
class ChisnellProfile {
 public:
  explicit ChisnellProfile(double gamma, double maximumXi=32, int intervals=4096)
      : gamma_(gamma), maximumXi_(maximumXi), intervals_(intervals) {
    if (!std::isfinite(gamma) || gamma<1.2 || gamma>5./3 ||
        !std::isfinite(maximumXi) || maximumXi<=1 || intervals<32)
      throw std::invalid_argument("Chisnell: require 1.2<=gamma<=5/3, maximum xi>1 and >=32 intervals.");
    // x=V0/alpha. Equation (3.11) determines alpha from x; (3.10)
    // matches the integrated profile at the sonic point and at the shock.
    bool found=false; double left=0, previous=0; bool havePrevious=false;
    const double upper=2/(gamma+1)-1e-7;
    for (int i=0;i<=2048 && !found;++i) {
      const double x=.1+(upper-.1)*i/2048.;
      const auto c=constants(gamma,x);const double value=residual(c);
      if (!std::isfinite(value)) {havePrevious=false;continue;}
      if (havePrevious && value*previous<=0) {
        double lo=left,hi=x,fl=previous;
        for(int k=0;k<70;++k) {
          const double mid=.5*(lo+hi),fm=residual(constants(gamma,mid));
          if(!std::isfinite(fm))break;
          if(fl*fm<=0)hi=mid;else {lo=mid;fl=fm;}
        }
        const auto candidate=constants(gamma,.5*(lo+hi));
        if(std::abs(residual(candidate))<1e-9 && candidate.alpha>.5 && candidate.alpha<1) {
          c_=candidate;found=true;
        }
      }
      left=x;previous=value;havePrevious=true;
    }
    if(!found)throw std::runtime_error("Chisnell similarity exponent could not be bracketed.");
    step_=std::log(maximumXi_)/intervals_;
    values_.resize(intervals_+1);derivatives_.resize(intervals_+1);
    for(int i=0;i<=intervals_;++i) {
      const double z=i*step_,v=invert(z); values_[i]=logProfiles(v,z);
      const double dzdv=-c_.alpha/v+c_.F/(v+c_.q);
      derivatives_[i]<<(-c_.eta/(c_.alpha-v)+c_.D/(v+c_.q))/dzdv,
          1+1/(v*dzdv),2+(2/v+(c_.B+c_.D)/(v+c_.q))/dzdv;
    }
  }
  double exponent() const {return c_.alpha;}
  double criticalRatio() const {return c_.v0/c_.alpha;}
  double matchingResidual() const {return residual(c_);}
  double maximumXi() const {return maximumXi_;}
  // rho/rho_s, u/u_s, p/p_s. Positive cubic-Hermite interpolation in log(xi).
  // The table is generated from analytic formulae at startup, never read from disk.
  Eigen::Vector3d evaluate(double xi) const {
    check(xi);const double z=std::log(std::clamp(xi,1.,maximumXi_));
    const int i=std::min(intervals_-1,static_cast<int>(z/step_));
    const double f=(z-i*step_)/step_,f2=f*f,f3=f2*f;
    const Eigen::Vector3d w=(2*f3-3*f2+1)*values_[i]+(f3-2*f2+f)*step_*derivatives_[i]
        +(-2*f3+3*f2)*values_[i+1]+(f3-f2)*step_*derivatives_[i+1];
    return w.array().exp().matrix();
  }
  Eigen::Vector3d evaluateExact(double xi) const {
    check(xi);const double z=std::log(std::clamp(xi,1.,maximumXi_));
    return logProfiles(invert(z),z).array().exp().matrix();
  }
 private:
  struct Constants {double alpha,v0,vs,zs,eta,q,B,D,F;};
  static Constants constants(double g,double x) {
    Constants c{};const double k=1/(1-x)+2/(g*x);
    c.alpha=k/(2+k);c.v0=c.alpha*x;c.vs=2*c.alpha/(g+1);
    c.zs=2*g*(g-1)*c.alpha*c.alpha/((g+1)*(g+1));
    const double lambda=std::pow(1/x-1,2),den=1-3*lambda;
    c.eta=2*(1-c.alpha)/(3*c.alpha*g-2*(1-c.alpha));
    c.q=-c.alpha/(c.v0*den);
    c.B=c.eta+2*(2*lambda+g-1)/den;
    c.D=2/den-c.eta;c.F=(c.alpha-1-lambda)/den;return c;
  }
  static double residual(const Constants& c) {
    return std::log(c.zs/std::pow(c.alpha-c.v0,2))
        -c.eta*std::log((c.alpha-c.v0)/(c.alpha-c.vs))
        -2*std::log(c.vs/c.v0)-c.B*std::log((c.vs+c.q)/(c.v0+c.q));
  }
  double invert(double z) const {
    if(z==0)return c_.vs;
    double lo=std::numeric_limits<double>::min(),hi=c_.vs;
    for(int k=0;k<80;++k) {
      const double v=.5*(lo+hi);
      const double value=c_.alpha*std::log(c_.vs/v)+c_.F*std::log1p((v-c_.vs)/(c_.vs+c_.q));
      if(value>z)lo=v;else hi=v;
    }
    return .5*(lo+hi);
  }
  Eigen::Vector3d logProfiles(double v,double z) const {
    const double a=std::log((c_.alpha-v)/(c_.alpha-c_.vs));
    const double b=std::log1p((v-c_.vs)/(c_.vs+c_.q));
    const double lg=c_.eta*a+c_.D*b;
    const double lz=2*std::log(v/c_.vs)-c_.eta*a+c_.B*b;
    return {lg,z+std::log(v/c_.vs),2*z+lg+lz};
  }
  void check(double xi) const {
    if(!std::isfinite(xi) || xi<1-1e-13 || xi>maximumXi_*(1+1e-13))
      throw std::invalid_argument("Chisnell xi outside the configured analytic profile range.");
  }
  double gamma_,maximumXi_,step_=0;int intervals_;Constants c_{};
  std::vector<Eigen::Vector3d> values_,derivatives_;
};

}  // namespace dgsem::examples::pullin_implosion
