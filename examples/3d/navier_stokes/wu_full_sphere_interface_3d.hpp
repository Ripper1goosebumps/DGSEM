#pragma once
#include "adaptive_wu_air_sf6_implosion_3d.hpp"
#include "pullin_spherical_interface.hpp" // real harmonic basis and angular quadrature only
#include <random>

namespace dgsem::examples::wu_sf6 {
namespace sh = dgsem::examples::pullin_implosion;

struct FullSphereSpectrum {
  int seed=42, peak=44, low=36, high=52;
  double sigma=2, rms=.0015004; // physical, centered radial RMS [m]
  void validate(double radius) const {
    if(seed<0 || low<2 || high>128 || peak<low || peak>high ||
       !std::isfinite(sigma) || sigma<=0 || !std::isfinite(rms) || rms<0 || rms>=radius)
      throw std::invalid_argument("Require seed >= 0, 2 <= ell-min <= peak <= ell-max <= 128, sigma > 0 and 0 <= rms < R0");
  }
};

// Signed real harmonics on the entire sphere, with power prescribed per degree.
// No folding of directions, phase matching across coordinate planes or l=1 translation.
class FullSphereInterface3D {
 public:
  FullSphereInterface3D(const Parameters& p,FullSphereSpectrum spectrum,MPI_Comm comm)
      : s_(spectrum),r0_(p.radius),active_(p.problem=="implosion" && p.perturbation && s_.rms>0) {
    adaptiveMPICollectiveTry3D(comm,"Wu full-sphere spectrum",[&]{
      s_.validate(r0_);
      coefficients_.resize((s_.high+1)*(s_.high+1),0.);
      if(amr_mpi3d::rank(comm)==0) {
        stats_.fill(0);
        stats_[Mean]=stats_[Min]=stats_[Max]=stats_[Lower]=stats_[Upper]=r0_;
        stats_[VolumeRatio]=1;
        if(active_)generate();
        if(!(stats_[Lower]>0 && stats_[Upper]<r0_*p.shockRatio))
          throw std::invalid_argument("Random interface bound overlaps the center or initial shock");
      }
    });
#if DGSEM_USE_MPI
    amr_mpi3d::check(MPI_Bcast(coefficients_.data(),int(coefficients_.size()),MPI_DOUBLE,0,comm),"Wu random coefficients");
    amr_mpi3d::check(MPI_Bcast(stats_.data(),int(stats_.size()),MPI_DOUBLE,0,comm),"Wu random interface moments");
#endif
  }
  double radius(const Eigen::Vector3d& direction) const {
    return active_?stats_[Mean]+displacement(direction):r0_;
  }
  std::array<double,2> bounds() const {return {{stats_[Lower],stats_[Upper]}};}
  double rms() const {return stats_[Rms];}
  double meanRadius() const {return stats_[Mean];}
  double volumeRatio() const {return stats_[VolumeRatio];}
  void write(const std::filesystem::path& directory) const {
    std::ofstream audit(directory/"interface_perturbation_audit.csv"),
      modes(directory/"interface_perturbation_coefficients.csv"),
      spectrum(directory/"interface_perturbation_spectrum.csv"),
      geometry(directory/"interface_perturbation_geometry.csv");
    audit<<"enabled,seed,ell_min,ell_peak,ell_max,sigma,requested_rms_m,selected_rms_m,mean_radius_m,sharp_volume_ratio,sampled_radius_min_m,sampled_radius_max_m,radius_lower_bound_m,radius_upper_bound_m\n"
         <<std::setprecision(17)<<active_<<','<<s_.seed<<','<<s_.low<<','<<s_.peak<<','<<s_.high<<','<<s_.sigma<<','<<s_.rms;
    for(double value:stats_)audit<<','<<value;
    audit<<'\n';
    modes<<"ell,m,mode,coefficient_m\n"<<std::setprecision(17);
    spectrum<<"ell,variance_m2,power_fraction\n"<<std::setprecision(17);
    for(int l=s_.low;l<=s_.high;++l) {
      double variance=0;
      for(int j=0;j<=2*l;++j) {
        const double a=coefficients_[l*l+j];
        modes<<l<<','<<(j+1)/2<<','<<(j==0?"zonal":j%2?"cos":"sin")<<','<<a<<'\n';
        variance+=a*a/(4*pi);
      }
      spectrum<<l<<','<<variance<<','<<(active_?variance/(s_.rms*s_.rms):0)<<'\n';
    }
    geometry<<"theta_index,phi_index,theta,phi,radius,x,y,z\n"<<std::setprecision(17);
    sampleSphere([&](int i,int j,double theta,double phi,const Eigen::Vector3d& d,double eta) {
      const double r=meanRadius()+eta;
      geometry<<i<<','<<j<<','<<theta<<','<<phi<<','<<r<<','<<r*d.x()<<','<<r*d.y()<<','<<r*d.z()<<'\n';
    });
    if(!audit || !modes || !spectrum || !geometry)throw std::runtime_error("Cannot write random-interface files");
  }
 private:
  double displacement(const Eigen::Vector3d& d) const {
    double eta=0;
    sh::harmonics(d,s_.high,[&](int l,int j,double y){if(l>=s_.low)eta+=coefficients_[l*l+j]*y;});
    return eta;
  }
  // Evaluate the associated Legendre functions only once per latitude.
  template<class F> void sampleSphere(F&& use) const {
    const int n=5*s_.high;
    for(int i=0;i<=n;++i) {
      const double theta=pi*i/n;
      std::array<double,129> a{},b{};
      sh::harmonics({std::sin(theta),0,std::cos(theta)},s_.high,[&](int l,int j,double y) {
        if(l<s_.low || (j && j%2==0))return;
        a[(j+1)/2]+=coefficients_[l*l+j]*y;
        if(j)b[(j+1)/2]+=coefficients_[l*l+j+1]*y;
      });
      for(int j=0;j<2*n;++j) {
        const double phi=pi*j/n,c=std::cos(phi),s=std::sin(phi);
        double cm=1,sm=0,eta=a[0];
        for(int m=1;m<=s_.high;++m) {
          const double next=cm*c-sm*s;sm=sm*c+cm*s;cm=next;
          eta+=a[m]*cm+b[m]*sm;
        }
        use(i,j,theta,phi,Eigen::Vector3d(std::sin(theta)*c,std::sin(theta)*s,std::cos(theta)),eta);
      }
    }
  }
  void generate() {
    std::mt19937 engine(s_.seed);
    auto uniform=[&]{return (double(engine())+.5)/4294967296.;};
    auto power=[&](int l){const double z=(l-s_.peak)/s_.sigma;return std::exp(-.5*z*z);};
    double total=0;
    for(int l=s_.low;l<=s_.high;++l)total+=power(l);
    for(int l=s_.low;l<=s_.high;++l) {
      double norm2=0;
      for(int j=0;j<=2*l;++j) {
        const double u=uniform(),v=uniform();
        const double a=std::sqrt(-2*std::log(u))*std::cos(2*pi*v);
        coefficients_[l*l+j]=a;norm2+=a*a;
      }
      const double scale=s_.rms*std::sqrt(4*pi*power(l)/(total*norm2));
      for(int j=0;j<=2*l;++j)coefficients_[l*l+j]*=scale;
    }
    // Integrate every harmonic product through degree 3*high. Adjust only
    // the constant radius so the sharp volume equals 4*pi*R0^3/3.
    double m1=0,m2=0,m3=0;
    for(const auto& node:sh::angularGrid((3*s_.high+2)/2,3*s_.high+1)) {
      const double x=displacement(node.direction)/r0_;
      m1+=node.weight*x;m2+=node.weight*x*x;m3+=node.weight*x*x*x;
    }
    auto volume=[&](double b){return b*b*b+3*b*b*m1+3*b*m2+m3;};
    double b=1;
    for(int i=0;i<10;++i)b-=(volume(b)-1)/(3*(b*b+2*b*m1+m2));
    stats_[Mean]=r0_*b;stats_[VolumeRatio]=volume(b);stats_[Rms]=r0_*std::sqrt(m2-m1*m1);
    if(!(std::abs(volume(b)-1)<1e-12 && std::abs(rms()-s_.rms)<1e-12*r0_))
      throw std::runtime_error("Random sphere normalization failed");
    double lo=0,hi=0;
    sampleSphere([&](int,int,double,double,const Eigen::Vector3d&,double eta) {
      lo=std::min(lo,eta);hi=std::max(hi,eta);
    });
    // Along a great circle, ||eta''|| <= high^2 ||eta||. The nearest
    // sample is at most pi/(5*high) away and the derivative at an extremum vanishes.
    const double a=.5*std::pow(pi/5,2),slack=std::max(-lo,hi)*a/(1-a)+1e-12*r0_;
    stats_[Min]=meanRadius()+lo;stats_[Max]=meanRadius()+hi;
    stats_[Lower]=stats_[Min]-slack;stats_[Upper]=stats_[Max]+slack;
  }
  enum {Rms,Mean,VolumeRatio,Min,Max,Lower,Upper,Count};
  FullSphereSpectrum s_;
  double r0_;
  bool active_;
  std::vector<double> coefficients_;
  std::array<double,Count> stats_{};
};

inline FullSphereGeometry fullGeometry(std::shared_ptr<const FullSphereInterface3D> surface) {
  return {[surface](const Eigen::Vector3d& x){return surface->radius(x);},surface->bounds()};
}
} // namespace dgsem::examples::wu_sf6
