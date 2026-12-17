#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace dgsem::examples::wu_sf6 {

// Geometry only: no change of coordinates in the Cartesian flow equations.
// Angular averages below are over the unit sphere (equivalently one octant
// for these separately even functions), not over the Cartesian volume mesh.
class WuMirrorPerturbation3D {
 public:
  static constexpr double pi = 3.1415926535897932384626433832795;
  struct ReferenceMoments {
    double mean=0, second=0, third=0;
    double variance() const {return std::max(0.,second-mean*mean);}
    double volume(double a) const {return 1+3*a*mean+3*a*a*second+a*a*a*third;}
  };
  struct Quadrature {std::vector<double> nodes,weights;};

  // GL on [0,1]. Kept independent of the flow reference-element degree.
  static Quadrature quadrature(int n) {
    Quadrature q;q.nodes.resize(n);q.weights.resize(n);
    for(int i=0;i<(n+1)/2;++i) {
      double z=std::cos(pi*(i+.75)/(n+.5)),derivative=0;
      for(int iteration=0;iteration<40;++iteration) {
        double p0=1,p1=z;
        for(int l=2;l<=n;++l){const double p=((2*l-1)*z*p1-(l-1)*p0)/l;p0=p1;p1=p;}
        derivative=n*(z*p1-p0)/(z*z-1);
        const double change=p1/derivative;z-=change;
        if(std::abs(change)<3e-16)break;
      }
      double p0=1,p1=z;
      for(int l=2;l<=n;++l){const double p=((2*l-1)*z*p1-(l-1)*p0)/l;p0=p1;p1=p;}
      derivative=n*(z*p1-p0)/(z*z-1);
      const double weight=1/((1-z*z)*derivative*derivative);
      q.nodes[i]=(1-z)/2;q.nodes[n-1-i]=(1+z)/2;
      q.weights[i]=q.weights[n-1-i]=weight;
    }
    return q;
  }
  static double sinc(double x) {
    return std::abs(x)<1e-7?1-x*x/6+x*x*x*x/120:std::sin(x)/x;
  }
  static ReferenceMoments referenceMoments(int wave) {
    const auto q=quadrature(std::max(256,4*wave+32));ReferenceMoments a;
    for(std::size_t i=0;i<q.nodes.size();++i) {
      const double mu=q.nodes[i],c=std::cos(wave*std::acos(mu));
      const double x=.5*pi*wave*std::sqrt(std::max(0.,1-mu*mu)),w=q.weights[i];
      // The azimuthal integrals of cos, cos^2 and cos^3 are analytic.
      a.mean+=w*c*sinc(x);
      a.second+=w*c*c*(1+sinc(2*x))/2;
      a.third+=w*c*c*c*(3*sinc(x)+sinc(3*x))/4;
    }
    return a;
  }

  WuMirrorPerturbation3D(int wave,int degree,double amplitude)
      : degree_(checkedDegree(wave,degree,amplitude)),amplitude_(amplitude),reference_(referenceMoments(wave)),
        coefficients_((degree_+1)*(degree_+1),0),a_(coefficients_.size(),0),
        b_(coefficients_.size(),0),referencePower_(degree_+1,0) {
    for(int m=2;m<=degree_;m+=2)
      diagonalScale_[m/2]=std::sqrt((2.*m-1)*(2.*m+1)/((2.*m-2)*(2.*m)));
    const auto q=quadrature(std::max({256,4*wave+32,2*degree+32}));
    for(int m=0;m<=degree_;m+=2)for(int l=m+1;l<=degree_;++l) {
      if(l==m+1)a_[index(l,m)]=std::sqrt(2*m+3.);
      else {
        a_[index(l,m)]=std::sqrt((4.*l*l-1)/(l*l-m*m));
        b_[index(l,m)]=std::sqrt((2.*l+1)*((l-1.)*(l-1)-m*m)/((2.*l-3)*(l*l-m*m)));
      }
    }
    // B_lm = sqrt(2l+1)*P_l for m=0; for m>0 the RMS-normalised
    // real cosine harmonics have the additional sqrt(2*(l-m)!/(l+m)!).
    // Even l, even m and cosine azimuths enforce all THREE mirror planes.
    // Merely choosing even l would only enforce central inversion symmetry.
    for(std::size_t i=0;i<q.nodes.size();++i) {
      const double mu=q.nodes[i],s2=std::max(0.,1-mu*mu);
      const double frequency=wave*std::sqrt(s2),c=std::cos(wave*std::acos(mu));
      double diagonal=1;
      for(int m=0;m<=degree_;m+=2) {
        if(m)diagonal*=s2*diagonalScale_[m/2];
        const double azimuth=.5*(sinc(.5*pi*(frequency-m))+sinc(.5*pi*(frequency+m)));
        const double weight=q.weights[i]*c*azimuth*(m?std::sqrt(2.):1.);
        double previous=0,value=diagonal;
        for(int l=m;l<=degree_;++l) {
          if(l%2==0)coefficients_[index(l,m)]+=weight*value;
          if(l<degree_) {
            const double next=a_[index(l+1,m)]*mu*value-b_[index(l+1,m)]*previous;
            previous=value;value=next;
          }
        }
      }
    }
    coefficients_[0]=0; // angular mean handled independently of fluctuations
    for(int l=2;l<=degree_;l+=2)for(int m=0;m<=l;m+=2)
      referencePower_[l]+=std::pow(coefficients_[index(l,m)],2);
    double retained=0;for(double e:referencePower_)retained+=e;
    if(retained<.9*reference_.variance())
      throw std::invalid_argument("Smooth Wu bandlimit retains less than 90% of the reference variance; increase it.");
    retainedFraction_=retained/reference_.variance();
    scale_=std::sqrt(reference_.variance()/retained);
    for(double& c:coefficients_)c*=amplitude_*scale_;
    peakDegree_=int(std::max_element(referencePower_.begin(),referencePower_.end())-referencePower_.begin());

    // Integrate the cubic radius exactly for the finite spherical polynomial.
    // Match the original centered RMS and enclosed sharp-surface volume.
    // The diffuse species masses are audited by the existing mesh sampler.
    const auto moments=quadrature((3*degree_+2)/2+2);
    const int azimuths=3*degree_/2+2;
    double third=0;
    for(std::size_t i=0;i<moments.nodes.size();++i) {
      const auto modes=azimuthalModes(moments.nodes[i]);
      for(int j=0;j<azimuths;++j) {
        const double phi=(j+.5)*pi/(2*azimuths);
        const double value=azimuthalValue(modes,std::cos(2*phi),std::sin(2*phi));
        third+=moments.weights[i]*value*value*value/azimuths;
      }
    }
    meanRadiusRatio_=1+amplitude_*reference_.mean;
    const double variance=amplitude_*amplitude_*reference_.variance(),target=reference_.volume(amplitude_);
    for(int iteration=0;iteration<12;++iteration)
      meanRadiusRatio_-=(std::pow(meanRadiusRatio_,3)+3*meanRadiusRatio_*variance+third-target)/
          (3*meanRadiusRatio_*meanRadiusRatio_+3*variance);
    volumeRatio_=std::pow(meanRadiusRatio_,3)+3*meanRadiusRatio_*variance+third;
    // Conservative range, not just sampled extrema. On every great circle a
    // degree-L spherical polynomial is a trigonometric polynomial of degree
    // <=L, so Bernstein's bound gives |grad_S f| <= L*||f||_inf.
    // The uniform theta/phi grid covers the sphere within delta<=pi/(2*n).
    // Thus ||f||_inf <= max_grid|f|/(1-L*delta); apply this after centering
    // the sampled range. This bound also protects the AMR and mean-sampler
    // geometry against spectral overshoot beyond the old +/-A envelope.
    const int intervals=4*degree_;double minimum=1e300,maximum=-1e300;
    for(int i=0;i<=intervals;++i) {
      const auto modes=azimuthalModes(std::cos(i*pi/(2*intervals)));
      for(int j=0;j<=intervals;++j) {
        const double phi=j*pi/(2*intervals);
        const double value=azimuthalValue(modes,std::cos(2*phi),std::sin(2*phi));
        minimum=std::min(minimum,value);maximum=std::max(maximum,value);
      }
    }
    sampledMinimum_=meanRadiusRatio_+minimum;sampledMaximum_=meanRadiusRatio_+maximum;
    const double center=meanRadiusRatio_+.5*(minimum+maximum);
    const double halfRange=.5*(maximum-minimum)/(1-degree_*pi/(2*intervals))+2e-13;
    minimum_=center-halfRange;maximum_=center+halfRange;
    if(minimum_<=0 || !std::isfinite(maximum_))
      throw std::invalid_argument("Smooth Wu perturbation has an unsafe radius bound; reduce its amplitude.");
  }

  int degree() const {return degree_;}
  int peakDegree() const {return peakDegree_;}
  double retainedFraction() const {return retainedFraction_;}
  double matchingScale() const {return scale_;}
  double meanRadiusRatio() const {return meanRadiusRatio_;}
  double volumeRatio() const {return volumeRatio_;}
  double rmsRadiusRatio() const {return amplitude_*std::sqrt(reference_.variance());}
  double minimumRadiusRatio() const {return minimum_;}
  double maximumRadiusRatio() const {return maximum_;}
  double sampledMinimumRadiusRatio() const {return sampledMinimum_;}
  double sampledMaximumRadiusRatio() const {return sampledMaximum_;}
  const ReferenceMoments& reference() const {return reference_;}
  const std::vector<double>& referencePower() const {return referencePower_;}
  double coefficient(int l,int m) const {return l==0?meanRadiusRatio_:coefficients_[index(l,m)];}
  double radiusRatio(double x,double y,double z) const {
    const double r=std::hypot(std::hypot(x,y),z);
    if(r==0)return meanRadiusRatio_;
    const double xy2=x*x+y*y;
    const auto modes=azimuthalModes(std::clamp(std::abs(z)/r,0.,1.));
    return meanRadiusRatio_+azimuthalValue(modes,xy2?(x*x-y*y)/xy2:1.,xy2?2*x*y/xy2:0.);
  }

 private:
  static int checkedDegree(int wave,int degree,double amplitude) {
    if(wave<1 || wave>64 || degree<2 || degree>192 || degree%2 ||
        !std::isfinite(amplitude) || amplitude<0 || amplitude>=.2)
      throw std::invalid_argument("Smooth Wu perturbation: k in 1..64, even bandlimit in 2..192, amplitude in [0,0.2).");
    return degree;
  }
  int index(int l,int m) const {return m*(degree_+1)+l;}
  // For each even m, sum the normalized associated Legendre series first.
  using Modes=std::array<double,97>;
  Modes azimuthalModes(double mu) const {
    Modes modes{};double diagonal=1;
    const double s2=std::max(0.,1-mu*mu);
    for(int m=0;m<=degree_;m+=2) {
      if(m)diagonal*=s2*diagonalScale_[m/2];
      double previous=0,value=diagonal,sum=0;
      for(int l=m;l<=degree_;++l) {
        if(l%2==0)sum+=coefficients_[index(l,m)]*value;
        if(l<degree_) {
          const double next=a_[index(l+1,m)]*mu*value-b_[index(l+1,m)]*previous;
          previous=value;value=next;
        }
      }
      modes[m/2]=sum*(m?std::sqrt(2.):1.);
    }
    return modes;
  }
  double azimuthalValue(const Modes& modes,double c2,double s2) const {
    double c=1,s=0,sum=0;
    for(int j=0;j<=degree_/2;++j) {sum+=modes[j]*c;const double next=c*c2-s*s2;s=s*c2+c*s2;c=next;}
    return sum;
  }
  int degree_=0,peakDegree_=0;
  double amplitude_=0,retainedFraction_=0,scale_=1,meanRadiusRatio_=1,volumeRatio_=1;
  double minimum_=1,maximum_=1,sampledMinimum_=1,sampledMaximum_=1;
  ReferenceMoments reference_;
  std::array<double,97> diagonalScale_{};
  std::vector<double> coefficients_,a_,b_,referencePower_;
};
} // namespace dgsem::examples::wu_sf6
