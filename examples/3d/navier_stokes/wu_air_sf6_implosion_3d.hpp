#pragma once

#include "dgsem3d.hpp"
#include "dgsem/equations/3d/multicomponent_transport_3d.hpp"
#include "wu_mirror_perturbation_3d.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <string>

namespace dgsem::examples::wu_sf6 {
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using State = Eigen::Matrix<double, 7, 1>;
constexpr double pi = 3.1415926535897932384626433832795;

// Independent Wu et al. flow initialization. No Pullin, Chisnell, Ponchaut,
// radial precomputation or data files enter this case.
struct Parameters {
  double radius = .1, shockRatio = 1.4, length = .2;
  double pressure = 23000, temperature = 298, mach = 1.5;
  double gammaAir = 1.4, gammaSF6 = 1.094;
  double molarAir = 28.967, molarSF6 = 146.055;
  double amplitude = .03, interfaceWidth = .05, shockWidth = .05;
  int wavenumber = 32, projectionDepth = 3;
  bool perturbation = true, sponge = true;
  std::string perturbationForm = "original";
  int perturbationBandlimit = 0; // zero: even ceiling of max(8,3*k)
  int smoothBandlimit() const {const int l=std::max(8,3*wavenumber);return perturbationBandlimit?perturbationBandlimit:l+l%2;}
  bool stretchedBuffer = false;
  double spongeFraction = .1, spongeStrength = 4;
  // LJ data: NIST JPCRD 16 (1987), p. 508, srd.nist.gov/JPCRD/jpcrd329.pdf.
  // Constant Pr_SF6=0.90 approximates NIST low-density 300 K tabulated mu/cp/k;
  // this is a documented closure choice, not a recovered Wu transport table.
  double epsilonAir = 78.6, sigmaAir = 3.711, prAir = .71;
  double epsilonSF6 = 222.1, sigmaSF6 = 5.128, prSF6 = .90;
  std::string transport = "chapman-enskog", problem = "implosion";
  double gasAir() const {return 8314.46261815324 / molarAir;}
  double gasSF6() const {return 8314.46261815324 / molarSF6;}
  double referenceSoundSpeed() const {return std::sqrt(gammaAir * gasAir() * temperature);}
  double spongeStart() const {return length * (1 - spongeFraction);}
  double sigmaMaximum() const {
    return sponge ? 3 * spongeStrength * referenceSoundSpeed() / radius : 0;
  }
  void validate() const {
    for (double v : {radius, shockRatio, length, pressure, temperature, mach,
         molarAir, molarSF6, interfaceWidth, shockWidth, epsilonAir, sigmaAir,
         prAir, epsilonSF6, sigmaSF6, prSF6})
      if (!std::isfinite(v) || v <= 0)
        throw std::invalid_argument("Wu implosion parameters must be finite and positive.");
    if (!std::isfinite(gammaAir) || gammaAir <= 1 || gammaAir > 2 ||
        !std::isfinite(gammaSF6) || gammaSF6 <= 1 || gammaSF6 > 2 ||
        !std::isfinite(amplitude) || amplitude < 0 || amplitude >= .2 ||
        !std::isfinite(spongeFraction) || spongeFraction <= 0 || spongeFraction >= .5 ||
        !std::isfinite(spongeStrength) || spongeStrength < 0 ||
        mach <= 1 || shockRatio <= 1 + amplitude ||
        length <= radius * shockRatio + 3 * shockWidth * radius ||
        (sponge && spongeStart() <= radius * shockRatio + 3 * shockWidth * radius) ||
        interfaceWidth > .1 || shockWidth > .1 || wavenumber < 1 || wavenumber > 256 ||
        projectionDepth < 0 || projectionDepth > 6 ||
        (perturbationForm != "original" && perturbationForm != "smooth-mirror") ||
        perturbationBandlimit < 0 || perturbationBandlimit > 192 || perturbationBandlimit%2 ||
        (perturbation && amplitude>0 && perturbationForm=="smooth-mirror" &&
         (wavenumber>64 || smoothBandlimit()>192)) ||
        (transport != "chapman-enskog" && transport != "inviscid") ||
        (problem != "implosion" && problem != "uniform") || (stretchedBuffer && sponge))
      throw std::invalid_argument("Invalid Wu octant geometry, gas, sponge or sampling configuration.");
  }
};

// Signed directions and physical radii for the independent full-box case.
// An empty callback selects the existing positive-octant problem.
struct FullSphereGeometry {
  std::function<double(const Eigen::Vector3d&)> radius;
  std::array<double,2> bounds{};
};

class Problem {
 public:
  explicit Problem(Parameters p, FullSphereGeometry full={}) : p_(checked(std::move(p))),
      equation_(Eigen::Vector2d(p_.gammaAir, p_.gammaSF6),
                Eigen::Vector2d(p_.gasAir(), p_.gasSF6()),
                PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact),full_(std::move(full)) {
    const double activeAmplitude=p_.perturbation?p_.amplitude:0;
    radiusBounds_={{p_.radius*(1-activeAmplitude),p_.radius*(1+activeAmplitude)}};
    if(fullSphere()) {
      radiusBounds_=full_.bounds;
      if(!(radiusBounds_[0]>0 && radiusBounds_[0]<=radiusBounds_[1] &&
           radiusBounds_[1]<p_.radius*p_.shockRatio))
        throw std::invalid_argument("Full sphere must stay inside the initial shock");
    } else if(p_.perturbation && p_.amplitude>0 && p_.perturbationForm=="smooth-mirror") {
      smooth_=std::make_shared<WuMirrorPerturbation3D>(p_.wavenumber,p_.smoothBandlimit(),p_.amplitude);
      radiusBounds_={{p_.radius*smooth_->minimumRadiusRatio(),p_.radius*smooth_->maximumRadiusRatio()}};
      if(radiusBounds_[1]>=p_.radius*p_.shockRatio)
        throw std::invalid_argument("Smooth interface bound overlaps the initial shock; reduce amplitude or increase shock radius ratio.");
    }
    const double g = p_.gammaAir, m2 = p_.mach * p_.mach;
    const double c = (g + 1) * m2 / ((g - 1) * m2 + 2);
    const double d = 1 + 2 * g / (g + 1) * (m2 - 1);
    // Exact algebraic solution of Wu (2.7c,d), using a2/a1=sqrt(A/B).
    const double k = (g - 1) * (m2 - 1) / ((g + 1) * p_.mach);
    const double z = 1 + k * std::sqrt(c / d);
    densityRatio_ = c * std::pow(z, 2 / (g - 1));
    pressureRatio_ = d * std::pow(z, 2 * g / (g - 1));
    exterior_ = equilibrium(0, p_.pressure * pressureRatio_,
                           p_.temperature * pressureRatio_ / densityRatio_);
    if(!std::isfinite(densityRatio_) || !std::isfinite(pressureRatio_) ||
        !exterior_.allFinite() || !std::isfinite(p_.sigmaMaximum()))
      throw std::invalid_argument("Wu driver or dimensional sponge scaling overflowed.");
    std::shared_ptr<MulticomponentTransportClosure3D> closure;
    if (p_.transport == "chapman-enskog")
      closure = std::make_shared<BinaryChapmanEnskogTransport3D>(
          std::array<ChapmanEnskogSpeciesTransportData3D, 2>{{
            {p_.molarAir,p_.epsilonAir,p_.sigmaAir,p_.prAir},
            {p_.molarSF6,p_.epsilonSF6,p_.sigmaSF6,p_.prSF6}}});
    else
      closure = std::make_shared<ConstantMulticomponentTransport3D>(
          0, 0, Eigen::Vector2d::Zero());
    diffusion_ = std::make_shared<PressureEquilibriumMulticomponentNavierStokesDiffusion3D>(
        equation_, std::move(closure));
  }
  const Parameters& parameters() const {return p_;}
  bool fullSphere() const {return bool(full_.radius);}
  const Equation& equation() const {return equation_;}
  const State& exterior() const {return exterior_;}
  auto diffusion() const {return diffusion_;}
  double densityRatio() const {return densityRatio_;}
  double pressureRatio() const {return pressureRatio_;}
  const WuMirrorPerturbation3D* smoothPerturbation() const {return smooth_.get();}
  const std::array<double,2>& interfaceRadiusBounds() const {return radiusBounds_;}
  double radiusAt(const Eigen::Vector3d& x) const {
    if (!p_.perturbation || x.norm() == 0) return p_.radius;
    if(fullSphere())return full_.radius(x);
    if(smooth_)return p_.radius*smooth_->radiusRatio(x.x(),x.y(),x.z());
    // Define the paper profile on the positive octant, then mirror it. This
    // does not assert smooth normal derivatives of the continuous formula at
    // every symmetry plane; this is an explicit limitation of the extension.
    const Eigen::Vector3d a = x.cwiseAbs();
    const double theta = std::acos(std::clamp(a(2) / a.norm(), 0., 1.));
    const double phi = std::atan2(a(1), a(0));
    return p_.radius * (1 + p_.amplitude * std::cos(p_.wavenumber * theta) *
        std::cos(p_.wavenumber * std::sin(theta) * phi));
  }
  State equilibrium(double sf6, double pressure, double temperature) const {
    const double y = std::clamp(sf6, 0., 1.);
    const double gas = (1-y)*p_.gasAir()+y*p_.gasSF6();
    const double cv = (1-y)*p_.gasAir()/(p_.gammaAir-1)+y*p_.gasSF6()/(p_.gammaSF6-1);
    const double rho = pressure/(gas*temperature);
    State q = State::Zero();
    q(3)=rho*cv*temperature; q(4)=rho*(1-y); q(5)=rho*y; q(6)=cv/gas;
    return q;
  }
  State initial(const Eigen::Vector3d& x) const {
    if (p_.problem == "uniform") return exterior_;
    const double r=x.norm();
    const double y=.5*(1-std::tanh((r-radiusAt(x))/(p_.interfaceWidth*p_.radius)));
    const double s=.5*(1+std::tanh((r-p_.shockRatio*p_.radius)/(p_.shockWidth*p_.radius)));
    State q=equilibrium(y,p_.pressure,p_.temperature);
    q(4)*=1+s*(densityRatio_-1); q(5)*=1+s*(densityRatio_-1);
    q(3)=p_.pressure*(1+s*(pressureRatio_-1))*q(6);
    return q;
  }
  double sigma(const Eigen::Vector3d& x) const {
    if (!p_.sponge) return 0;
    double sum=0;
    for(int d=0;d<3;++d) {
      const double coordinate=fullSphere()?std::abs(x(d)):x(d);
      const double a=std::clamp((coordinate-p_.spongeStart())/(p_.length*p_.spongeFraction),0.,1.);
      sum+=a*a*a;
    }
    return p_.spongeStrength*p_.referenceSoundSpeed()/p_.radius*sum;
  }
  State source(const State& q,const Eigen::Vector3d& x) const {
    State s=State::Zero();s.head<6>()=-sigma(x)*(q.head<6>()-exterior_.head<6>());
    // Independent theta is not reconstructed or reset by the sponge. This
    // far-air closure is intended for windows before material reaches the layer.
    return s;
  }
  State average(const Eigen::Vector3d& lo,const Eigen::Vector3d& hi,int depth) const {
    if(p_.problem=="uniform")return exterior_;
    const double rmin=lo.cwiseMax(-hi).cwiseMax(0.).norm();
    const double rmax=lo.cwiseAbs().cwiseMax(hi.cwiseAbs()).norm(),h=(hi-lo).maxCoeff();
    const double width=p_.interfaceWidth*p_.radius,shockWidth=p_.shockWidth*p_.radius;
    const bool cut=(rmax>radiusBounds_[0]-4*width && rmin<radiusBounds_[1]+4*width) ||
        (rmax>p_.radius*p_.shockRatio-4*shockWidth && rmin<p_.radius*p_.shockRatio+4*shockWidth);
    const Eigen::Vector3d mid=.5*(lo+hi),half=.5*(hi-lo);
    if(depth>0 && cut && h>2*std::min(width,shockWidth)) {
      State total=State::Zero();
      for(int b=0;b<8;++b) {
        Eigen::Vector3d l,u;
        for(int d=0;d<3;++d){l(d)=(b&(1<<d))?mid(d):lo(d);u(d)=(b&(1<<d))?hi(d):mid(d);}
        total+=average(l,u,depth-1);
      }
      return total/8;
    }
    constexpr double nodes[4]={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
    constexpr double weights[4]={.3478548451374539,.6521451548625461,.6521451548625461,.3478548451374539};
    State total=State::Zero();
    for(int k=0;k<4;++k)for(int j=0;j<4;++j)for(int i=0;i<4;++i)
      total+=weights[i]*weights[j]*weights[k]/8 * initial(mid+half.cwiseProduct(Eigen::Vector3d(nodes[i],nodes[j],nodes[k])));
    return total;
  }
  double temperature(const State& q) const {
    const double rho=q(4)+q(5);
    const double internal=q(3)-.5*q.head<3>().squaredNorm()/rho;
    return internal/(q(4)*equation_.heatCapacitiesCv()(0)+q(5)*equation_.heatCapacitiesCv()(1));
  }
  double closureError(const State& q) const {
    return equation_.pressure(q)/((q(4)*p_.gasAir()+q(5)*p_.gasSF6())*temperature(q))-1;
  }
 private:
  static Parameters checked(Parameters p){p.validate();return p;}
  Parameters p_;Equation equation_;State exterior_;
  FullSphereGeometry full_;
  std::shared_ptr<const WuMirrorPerturbation3D> smooth_;
  std::array<double,2> radiusBounds_{};
  double densityRatio_=0,pressureRatio_=0;
  std::shared_ptr<PressureEquilibriumMulticomponentNavierStokesDiffusion3D> diffusion_;
};
} // namespace dgsem::examples::wu_sf6
