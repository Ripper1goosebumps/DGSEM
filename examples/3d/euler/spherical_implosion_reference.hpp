#pragma once

#include "dgsem/utils/mpi_collective_guard.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem::examples::spherical_implosion {

using RadialState = Eigen::Vector3d; // legacy single-gas Euler state, or rho/u_r/p observable
using MixturePrimitive = Eigen::Matrix<double,5,1>; // rho, u_r, p_theta, Y_He, independent theta
using RadialMixtureState = Eigen::Matrix<double,5,1>; // rho*u_r, E, rho_air, rho_He, theta
constexpr double pi = 3.14159265358979323846;

struct Parameters {
  double gamma = 1.399;
  double gasConstant = 8314.46261815324 / 28.967;
  double pressure = 101300;
  double temperature = 293;
  double mach = 1.68;
  double shockRadius = .0762;
  double referenceRadius = .3048;
  double endTime = .00006;
  double gammaHelium = 1.667, gasConstantHelium = 8314.46261815324/4.003;
  double heliumFraction = 0, compositionAmplitude = 0, temperatureAmplitude = 0;
  double profileLength = .0254, mu = 1.85e-5, kappa = .03, diffusivity = 7.14e-5;
  double bubbleRadius = .0254; // used only by concentric-bubble; inner pure He, outer pure air
  std::string transport = "inviscid", problem = "implosion";
  double mixtureR(double y) const { return (1-y)*gasConstant+y*gasConstantHelium; }
  double mixtureCv(double y) const { return (1-y)*gasConstant/(gamma-1)+y*gasConstantHelium/(gammaHelium-1); }
  double mixtureTheta(double y) const { return mixtureCv(y)/mixtureR(y); }
  double mixtureGamma(double y) const { return 1+1/mixtureTheta(y); }

  void validate() const {
    for (double value : {gasConstant, pressure, temperature, shockRadius, referenceRadius})
      if (!std::isfinite(value) || value <= 0) throw std::invalid_argument("Positive finite gas/domain parameters required.");
    if (!std::isfinite(gamma) || gamma <= 1 || !std::isfinite(mach) || mach < 1 ||
        referenceRadius <= shockRadius || !std::isfinite(endTime) || endTime <= 0)
      throw std::invalid_argument("Require gamma>1, Mach>=1, reference radius>shock radius and t_end>0.");
    for (double x : {gammaHelium,gasConstantHelium,heliumFraction,compositionAmplitude,temperatureAmplitude,profileLength,mu,kappa,diffusivity})
      if (!std::isfinite(x)) throw std::invalid_argument("Nonfinite mixture parameters.");
    if (gammaHelium<=1 || gasConstantHelium<=0 || heliumFraction<0 || heliumFraction>1 ||
        heliumFraction+std::min(0.,compositionAmplitude)<0 || heliumFraction+std::max(0.,compositionAmplitude)>1 ||
        std::abs(temperatureAmplitude)>=.5 || profileLength<=0 || mu<0 || kappa<0 || diffusivity<0 ||
        (transport!="inviscid" && transport!="constant" && transport!="chapman-enskog") ||
        (problem!="implosion" && problem!="uniform" && problem!="smooth-mixture" && problem!="concentric-bubble"))
      throw std::invalid_argument("Invalid mixture, transport or radial problem parameters.");
    if (problem!="smooth-mixture" && (compositionAmplitude!=0 || temperatureAmplitude!=0))
      throw std::invalid_argument("Only smooth-mixture uses composition/temperature amplitudes.");
    if (!std::isfinite(bubbleRadius) || bubbleRadius<=0 ||
        (problem=="concentric-bubble" && (bubbleRadius>=shockRadius || heliumFraction!=0)))
      throw std::invalid_argument("Concentric bubble requires 0<bubble radius<shock radius and pure-air exterior (helium-fraction=0).");
  }
  double density() const { return pressure / (gasConstant * temperature); }
  double soundSpeed() const { return std::sqrt(gamma * pressure / density()); }
  double initialShockSpeed() const { return -mach * soundSpeed(); }
  RadialState upstream() const { return {density(), 0, pressure / (gamma - 1)}; }
  RadialState downstream() const {
    const double m2 = mach * mach;
    const double ratio = (gamma + 1) * m2 / ((gamma - 1) * m2 + 2);
    const double rho = ratio * density();
    const double velocity = initialShockSpeed() * (1 - 1 / ratio);
    const double p = pressure * (1 + 2 * gamma * (m2 - 1) / (gamma + 1));
    return {rho, rho * velocity, p / (gamma - 1) + .5 * rho * velocity * velocity};
  }
};

inline std::string decimal(double value) {
  std::ostringstream stream;
  stream << std::fixed << std::setprecision(17) << value;
  auto text = stream.str();
  while (text.size() > 1 && text.back() == '0') text.pop_back();
  if (text.back() == '.') text += '0';
  return text;
}

inline RadialState primitive(const RadialState& state, double gamma) {
  const double rho = state(0);
  const double pressure = (gamma - 1) * (state(2) - .5 * state(1) * state(1) / rho);
  if (!state.allFinite() || rho <= 0 || !std::isfinite(pressure) || pressure <= 0)
    throw std::runtime_error("Inadmissible spherical reference state.");
  return {rho, state(1) / rho, pressure};
}
inline RadialState conservative(const RadialState& values, double gamma) {
  return {values(0), values(0) * values(1), values(2) / (gamma - 1) + .5 * values(0) * values(1) * values(1)};
}
inline RadialState radialFlux(const RadialState& values, double gamma) {
  const auto state = conservative(values, gamma);
  return {state(1), state(1) * values(1) + values(2), (state(2) + values(2)) * values(1)};
}
inline RadialState hllFlux(const RadialState& left, const RadialState& right, double gamma) {
  const double al = std::sqrt(gamma * left(2) / left(0));
  const double ar = std::sqrt(gamma * right(2) / right(0));
  const double sl = std::min(left(1) - al, right(1) - ar);
  const double sr = std::max(left(1) + al, right(1) + ar);
  const auto fl = radialFlux(left, gamma), fr = radialFlux(right, gamma);
  if (sl >= 0) return fl;
  if (sr <= 0) return fr;
  return (sr * fl - sl * fr + sl * sr * (conservative(right, gamma) - conservative(left, gamma))) / (sr - sl);
}
inline double minmod(double a, double b, double c) {
  if (a > 0 && b > 0 && c > 0) return std::min({a, b, c});
  if (a < 0 && b < 0 && c < 0) return std::max({a, b, c});
  return 0;
}

// This is an independent spherical finite-volume solver. It does not call the
// DGSEM RHS, its split flux, or its stage limiter. Shell volumes omit common 4pi.
class RadialSolver {
 public:
  RadialSolver(Parameters parameters, int cells) : p_(parameters) {
    p_.validate();
    if (p_.heliumFraction!=0 || p_.transport!="inviscid" || p_.problem=="concentric-bubble")
      throw std::invalid_argument("Legacy Euler control requires a pure-air background and inviscid transport.");
    if (cells < 8 || cells > 1000000) throw std::invalid_argument("Reference cells must lie in [8,1000000].");
    const double dr = p_.referenceRadius / cells;
    radius_.resize(cells); volume_.resize(cells); area_.resize(cells + 1); state_.resize(cells);
    for (int i = 0; i <= cells; ++i) area_[i] = (i * dr) * (i * dr);
    for (int i = 0; i < cells; ++i) {
      const double a = i * dr, b = (i + 1) * dr;
      volume_[i] = (b * b * b - a * a * a) / 3;
      radius_[i] = .25 * (std::pow(b, 4) - std::pow(a, 4)) / volume_[i];
      const double inner = std::clamp((std::pow(p_.shockRadius, 3) - a * a * a) /
          (b * b * b - a * a * a), 0., 1.);
      state_[i] = inner * p_.upstream() + (1 - inner) * p_.downstream();
    }
    initialTotals_ = totals();
  }
  const std::vector<double>& radii() const { return radius_; }
  const std::vector<double>& volumes() const { return volume_; }
  const std::vector<RadialState>& states() const { return state_; }
  double time() const { return time_; }
  long long steps() const { return steps_; }
  long long rejected() const { return rejected_; }
  const RadialState& integratedOutwardFlux() const { return outward_; }
  const RadialState& initialTotals() const { return initialTotals_; }
  RadialState totals() const {
    RadialState total = RadialState::Zero();
    for (std::size_t i = 0; i < state_.size(); ++i) total += 4 * pi * volume_[i] * state_[i];
    return total;
  }
  std::vector<RadialState> primitives() const {
    std::vector<RadialState> result;
    result.reserve(state_.size());
    for (const auto& value : state_) result.push_back(primitive(value, p_.gamma));
    return result;
  }
  void advanceTo(double target, double cfl) {
    if (!std::isfinite(target) || target < time_ || !std::isfinite(cfl) || cfl <= 0 || cfl > .5)
      throw std::invalid_argument("Reference target must not go backward; require 0<CFL<=0.5.");
    while (time_ < target) {
      double dt = target - time_;
      for (std::size_t i = 0; i < state_.size(); ++i) {
        const auto w = primitive(state_[i], p_.gamma);
        const double speed = std::abs(w(1)) + std::sqrt(p_.gamma * w(2) / w(0));
        dt = std::min(dt, cfl * volume_[i] / ((area_[i] + area_[i + 1]) * speed));
      }
      const auto initial = state_;
      bool accepted = false;
      for (int attempt = 0; attempt < 12; ++attempt) {
        try {
          const auto first = rhs(initial);
          auto stage = add(initial, first.values, dt);
          const auto second = rhs(stage);
          stage = blend(initial, add(stage, second.values, dt), .25);
          const auto third = rhs(stage);
          auto candidate = blend(initial, add(stage, third.values, dt), 2. / 3);
          for (const auto& value : candidate) primitive(value, p_.gamma);
          state_ = std::move(candidate);
          outward_ += 4 * pi * dt * (first.outerFlux / 6 + second.outerFlux / 6 + 2 * third.outerFlux / 3);
          accepted = true;
          break;
        } catch (const std::runtime_error&) {
          dt *= .5;
          ++rejected_;
        }
      }
      if (!accepted || !std::isfinite(dt) || time_ + dt == time_)
        throw std::runtime_error("Spherical reference exhausted step retries.");
      time_ = dt >= target - time_ ? target : time_ + dt;
      if (++steps_ > 2000000) throw std::runtime_error("Spherical reference exceeded two million steps.");
    }
  }
 private:
  struct RHS { std::vector<RadialState> values; RadialState outerFlux; };
  RHS rhs(const std::vector<RadialState>& state) const {
    const int n = static_cast<int>(state.size());
    const double dr = p_.referenceRadius / n;
    std::vector<RadialState> w(n + 2), slope(n, RadialState::Zero());
    for (int i = 0; i < n; ++i) w[i + 1] = primitive(state[i], p_.gamma);
    w[0] = w[1]; w[0](1) = -w[1](1); // Regular centre, reflected radial velocity.
    w[n + 1] = primitive(p_.downstream(), p_.gamma);
    for (int i = 0; i < n; ++i) {
      const double xl = i == 0 ? -radius_[0] : radius_[i - 1];
      const double xr = i == n - 1 ? p_.referenceRadius + .5 * dr : radius_[i + 1];
      for (int v = 0; v < 3; ++v)
        slope[i](v) = minmod(1.5 * (w[i + 1](v) - w[i](v)) / (radius_[i] - xl),
            (w[i + 2](v) - w[i](v)) / (xr - xl),
            1.5 * (w[i + 2](v) - w[i + 1](v)) / (xr - radius_[i]));
      for (double face : {i * dr, (i + 1) * dr}) {
        const RadialState edge = w[i + 1] + (face - radius_[i]) * slope[i];
        if (edge(0) <= 0 || edge(2) <= 0) { slope[i].setZero(); break; }
      }
    }
    std::vector<RadialState> flux(n + 1, RadialState::Zero());
    for (int face = 1; face <= n; ++face) {
      const double r = face * dr;
      const RadialState left = w[face] + (r - radius_[face - 1]) * slope[face - 1];
      const RadialState right = face == n ? w[n + 1] :
          RadialState(w[face + 1] + (r - radius_[face]) * slope[face]);
      flux[face] = area_[face] * hllFlux(left, right, p_.gamma);
    }
    RHS result{std::vector<RadialState>(n), flux[n]};
    for (int i = 0; i < n; ++i) {
      // Integrate 2*r*p(r), using the same reconstructed pressure. Constant
      // pressure cancels the face-area pressure difference exactly.
      const double source = w[i + 1](2) * (area_[i + 1] - area_[i]) +
          slope[i](2) * (2 * volume_[i] - radius_[i] * (area_[i + 1] - area_[i]));
      result.values[i] = (flux[i] - flux[i + 1]) / volume_[i];
      result.values[i](1) += source / volume_[i];
      if (!result.values[i].allFinite()) throw std::runtime_error("Nonfinite reference RHS.");
    }
    return result;
  }
  static std::vector<RadialState> add(const std::vector<RadialState>& a,
      const std::vector<RadialState>& rhs, double dt) {
    auto result = a;
    for (std::size_t i = 0; i < a.size(); ++i) result[i] += dt * rhs[i];
    return result;
  }
  static std::vector<RadialState> blend(const std::vector<RadialState>& a,
      const std::vector<RadialState>& b, double fraction) {
    auto result = a;
    for (std::size_t i = 0; i < a.size(); ++i) result[i] = (1 - fraction) * a[i] + fraction * b[i];
    return result;
  }
  Parameters p_;
  std::vector<double> radius_, volume_, area_;
  std::vector<RadialState> state_;
  RadialState outward_ = RadialState::Zero(), initialTotals_ = RadialState::Zero();
  double time_ = 0;
  long long steps_ = 0, rejected_ = 0;
};

inline RadialState interpolateRadius(const std::vector<double>& radius,
    const std::vector<RadialState>& values, double r) {
  if (r <= radius.front()) return values.front();
  if (r >= radius.back()) return values.back();
  const auto hi = std::upper_bound(radius.begin(), radius.end(), r) - radius.begin();
  const double fraction = (r - radius[hi - 1]) / (radius[hi] - radius[hi - 1]);
  return (1 - fraction) * values[hi - 1] + fraction * values[hi];
}

// A shock-radius proxy common to reference and ray profiles. The first two
// radial intervals are excluded to avoid interpreting a central peak as a front.
inline double shockRadius(const std::vector<double>& radius,
    const std::vector<RadialState>& values, double initialRadius) {
  double peak = 0, position = 0;
  for (std::size_t i = 2; i + 1 < radius.size(); ++i) {
    if (radius[i + 1] > 1.1 * initialRadius) break;
    const double compression = values[i](1) - values[i + 1](1);
    const double gradient = std::abs(values[i + 1](2) - values[i](2)) / (radius[i + 1] - radius[i]);
    if (compression >= 0 && gradient > peak) {
      peak = gradient;
      position = .5 * (radius[i + 1] + radius[i]);
    }
  }
  return position;
}

inline double mixtureTemperature(const Parameters& p, const MixturePrimitive& w) {
  return w(2)*w(4)/(w(0)*p.mixtureCv(w(3)));
}
inline std::vector<std::pair<const char*,double*>> parameterNumbers(Parameters& p) {
  return {{"gamma",&p.gamma},{"gas_constant",&p.gasConstant},{"pressure",&p.pressure},{"temperature",&p.temperature},
    {"mach",&p.mach},{"shock_radius",&p.shockRadius},{"reference_radius",&p.referenceRadius},{"end_time",&p.endTime},
    {"gamma_helium",&p.gammaHelium},{"gas_constant_helium",&p.gasConstantHelium},{"helium_fraction",&p.heliumFraction},
    {"composition_amplitude",&p.compositionAmplitude},{"temperature_amplitude",&p.temperatureAmplitude},
    {"profile_length",&p.profileLength},{"mu",&p.mu},{"kappa",&p.kappa},{"diffusivity",&p.diffusivity},
    {"bubble_radius",&p.bubbleRadius}};
}

struct Reference {
  Parameters parameters;
  int version = 1;
  std::vector<double> radii,times,shockRadii,coarseShockRadii,inwardRadii,outwardRadii,coarseInwardRadii,coarseOutwardRadii;
  std::vector<RadialState> values; // v1 only
  std::vector<MixturePrimitive> mixtureValues; // v2 time-major, independent theta retained
  MixturePrimitive evaluateMixture(double r,double time) const {
    const double tolerance = 128*std::numeric_limits<double>::epsilon()*std::max(parameters.endTime,1e-10);
    if (times.size()<2 || radii.size()<2 || !std::isfinite(r) || r<0 || r>parameters.referenceRadius ||
        !std::isfinite(time) || time < -tolerance || time > times.back()+tolerance)
      throw std::invalid_argument("Requested state lies outside the radial reference table.");
    auto hi = std::upper_bound(times.begin(),times.end(),time)-times.begin();
    hi = std::clamp<decltype(hi)>(hi,1,times.size()-1);
    const double a = std::clamp((time-times[hi-1])/(times[hi]-times[hi-1]),0.,1.);
    if(version>=3) {
      // A material contact must not be interpolated as independent rho/Y/p
      // primitives: that creates fictitious temperature/closure errors even
      // at common p,T,u=0. Interpolate partial densities, radial momentum,
      // total energy and independent theta together; retain v1/v2 behavior.
      const auto encode=[](const MixturePrimitive& w) -> RadialMixtureState {
        RadialMixtureState q;q<<w(0)*w(1),w(2)*w(4)+.5*w(0)*w(1)*w(1),w(0)*(1-w(3)),w(0)*w(3),w(4);return q;
      };
      const auto sample=[&](std::size_t t) -> RadialMixtureState {
        const auto at=[&](std::size_t j){return mixtureValues[t*radii.size()+j];};
        if(r<=radii.front()){auto w=at(0);w(1)*=r/radii.front();return encode(w);}
        if(r>=radii.back())return encode(at(radii.size()-1));
        const auto j=std::upper_bound(radii.begin(),radii.end(),r)-radii.begin();
        const double f=(r-radii[j-1])/(radii[j]-radii[j-1]);return (1-f)*encode(at(j-1))+f*encode(at(j));
      };
      const RadialMixtureState q=(1-a)*sample(hi-1)+a*sample(hi);const double rho=q(2)+q(3);
      MixturePrimitive w;w<<rho,q(0)/rho,(q(1)-.5*q(0)*q(0)/rho)/q(4),q(3)/rho,q(4);return w;
    }
    const auto at = [&](std::size_t t,std::size_t j) -> MixturePrimitive {
      if (!mixtureValues.empty()) return mixtureValues[t*radii.size()+j];
      MixturePrimitive w; w << values[t*radii.size()+j],0.,1/(parameters.gamma-1); return w;
    };
    const auto sample = [&](std::size_t t) -> MixturePrimitive {
      if (r<=radii.front()) { auto w=at(t,0); w(1)*=r/radii.front(); return w; }
      if (r>=radii.back()) return at(t,radii.size()-1);
      const auto j=std::upper_bound(radii.begin(),radii.end(),r)-radii.begin();
      const double f=(r-radii[j-1])/(radii[j]-radii[j-1]);
      return (1-f)*at(t,j-1)+f*at(t,j);
    };
    return (1-a)*sample(hi-1)+a*sample(hi);
  }
  RadialState evaluate(double r,double time) const { return evaluateMixture(r,time).head<3>(); }
  double interpolateTime(const std::vector<double>& v,double t) const {
    if (!std::isfinite(t) || t<0 || t>times.back()) throw std::invalid_argument("Shock-radius time outside reference coverage.");
    if (v.empty()) return 0;
    auto j=std::upper_bound(times.begin(),times.end(),t)-times.begin(); j=std::clamp<decltype(j)>(j,1,times.size()-1);
    const double a=(t-times[j-1])/(times[j]-times[j-1]); return (1-a)*v[j-1]+a*v[j];
  }
  double shockRadiusAt(double t) const { return interpolateTime(shockRadii,t); }
};

inline void writeMetadata(std::ostream& out,Parameters p,int version=0) {
  if(version==0)version=p.problem=="concentric-bubble"?3:2;
  if(version<1 || version>3 || (p.problem=="concentric-bubble" && version!=3))
    throw std::invalid_argument("Concentric bubble requires reference metadata v3.");
  out << std::setprecision(17) << "# spherical_implosion_reference_v" << version << '\n';
  auto fields=parameterNumbers(p);
  for (std::size_t i=0;i<(version==1?8:version==2?17:fields.size());++i) out << "# " << fields[i].first << '=' << *fields[i].second << '\n';
  if (version>=2) out << "# transport=" << p.transport << "\n# problem=" << p.problem << '\n';
}
inline Reference readReference(const std::filesystem::path& file) {
  std::ifstream input(file); if (!input) throw std::runtime_error("Could not open radial reference: "+file.string());
  Reference t; std::string line;
  if (!std::getline(input,line) || (line!="# spherical_implosion_reference_v1" && line!="# spherical_implosion_reference_v2" && line!="# spherical_implosion_reference_v3"))
    throw std::invalid_argument("Unsupported radial reference format.");
  t.version=line.back()-'0'; auto fields=parameterNumbers(t.parameters);
  for (std::size_t i=0;i<(t.version==1?8:t.version==2?17:fields.size());++i) {
    const auto key=std::string("# ")+fields[i].first+'=';
    if (!std::getline(input,line) || line.rfind(key,0)!=0) throw std::invalid_argument("Missing radial reference metadata.");
    std::size_t used=0; const auto value=line.substr(key.size()); *fields[i].second=std::stod(value,&used);
    if (used!=value.size()) throw std::invalid_argument("Malformed reference metadata.");
  }
  if (t.version>=2) {
    if (!std::getline(input,line) || line.rfind("# transport=",0)!=0) throw std::invalid_argument("Missing transport metadata.");
    t.parameters.transport=line.substr(12);
    if (!std::getline(input,line) || line.rfind("# problem=",0)!=0) throw std::invalid_argument("Missing problem metadata.");
    t.parameters.problem=line.substr(10);
  }
  t.parameters.validate();
  if(t.parameters.problem=="concentric-bubble" && t.version!=3)
    throw std::invalid_argument("Bubble reference is missing v3 geometry metadata.");
  const std::string v1="time,r,density,radial_velocity,pressure,temperature,coarse_density,coarse_radial_velocity,coarse_pressure,shock_radius,coarse_shock_radius";
  const std::string v2="time,r,density,radial_velocity,pressure,temperature,Y_He,theta,rho_air,rho_helium,coarse_density,coarse_radial_velocity,coarse_pressure,coarse_Y_He,coarse_theta,shock_radius,coarse_shock_radius,inward_radius,outward_radius,coarse_inward_radius,coarse_outward_radius,closure_relative";
  if (!std::getline(input,line) || line!=(t.version==1?v1:v2)) throw std::invalid_argument("Unexpected radial reference CSV columns.");
  std::size_t count=0;
  while (std::getline(input,line)) {
    if (line.empty()) continue;
    std::replace(line.begin(),line.end(),',',' '); std::istringstream in(line);
    std::vector<double> row(t.version==1?11:22);
    for (auto& x:row) {
      // Species tails can legitimately contain subnormal doubles. Formatted
      // double extraction sets failbit for ERANGE on some standard libraries;
      // strtod retains these representable values while overflow/NaN and
      // malformed tokens are still rejected. No physical state is clipped.
      std::string token;if(!(in>>token))throw std::invalid_argument("Invalid radial reference CSV row.");
      char* end=nullptr;x=std::strtod(token.c_str(),&end);
      if(end!=token.c_str()+token.size() || !std::isfinite(x))throw std::invalid_argument("Invalid radial reference CSV row.");
    }
    std::string extra; if(in>>extra) throw std::invalid_argument("Extra radial reference CSV value.");
    const int rs=t.version==1?9:15;
    if (t.times.empty() || row[0]!=t.times.back()) {
      if (!t.times.empty() && (row[0]<=t.times.back() || count!=t.radii.size())) throw std::invalid_argument("Incomplete/nonmonotone radial snapshot.");
      t.times.push_back(row[0]); t.shockRadii.push_back(row[rs]); t.coarseShockRadii.push_back(row[rs+1]);
      t.inwardRadii.push_back(t.version>=2?row[17]:row[9]); t.outwardRadii.push_back(t.version>=2?row[18]:0);
      t.coarseInwardRadii.push_back(t.version>=2?row[19]:row[10]); t.coarseOutwardRadii.push_back(t.version>=2?row[20]:0); count=0;
    }
    if(t.times.size()==1) {
      if(row[1]<=0 || (!t.radii.empty() && row[1]<=t.radii.back())) throw std::invalid_argument("Nonmonotone reference radii.");
      t.radii.push_back(row[1]);
    } else if(count>=t.radii.size() || row[1]!=t.radii[count]) throw std::invalid_argument("Different reference grids.");
    if (row[2]<=0 || row[4]<=0 || row[5]<=0 || row[rs]!=t.shockRadii.back() || row[rs+1]!=t.coarseShockRadii.back() || row[rs]<0 || row[rs+1]<0 ||
        row[rs]>t.parameters.referenceRadius || row[rs+1]>t.parameters.referenceRadius)
      throw std::invalid_argument("Invalid thermodynamic/reference shock data.");
    if(t.version==1) {
      if(row[6]<=0 || row[8]<=0) throw std::invalid_argument("Invalid coarse reference.");
      t.values.emplace_back(row[2],row[3],row[4]);
    } else {
      MixturePrimitive w; w << row[2],row[3],row[4],row[6],row[7];
      if(w(3)<0 || w(3)>1 || w(4)<=0 || row[10]<=0 || row[12]<=0 || row[13]<0 || row[13]>1 || row[14]<=0 ||
          std::abs(row[8]-w(0)*(1-w(3)))>1e-12*w(0) || std::abs(row[9]-w(0)*w(3))>1e-12*w(0) ||
          std::abs(row[5]/mixtureTemperature(t.parameters,w)-1)>1e-12 ||
          std::abs(row[21]-(w(4)/t.parameters.mixtureTheta(w(3))-1))>1e-12 ||
          row[17]!=t.inwardRadii.back() || row[18]!=t.outwardRadii.back() ||
          row[19]!=t.coarseInwardRadii.back() || row[20]!=t.coarseOutwardRadii.back()) throw std::invalid_argument("Invalid independent theta/composition/reference data.");
      t.mixtureValues.push_back(w);
    }
    if(t.times.size()>10000 || t.radii.size()>1000000 || t.values.size()+t.mixtureValues.size()>std::size_t(std::numeric_limits<int>::max()/5))
      throw std::invalid_argument("Radial reference exceeds supported table limits.");
    ++count;
  }
  if(t.times.size()<2 || t.radii.size()<8 || count!=t.radii.size() || t.times.front()!=0 || t.times.back()!=t.parameters.endTime || t.radii.back()>=t.parameters.referenceRadius)
    throw std::invalid_argument("Truncated or inconsistent radial reference.");
  return t;
}
inline Reference readReferenceWithMPI(const std::filesystem::path& file,const MPIEnvironment& mpi) {
  Reference t;
  mpiCollectiveTry(mpi.communicator(),"read spherical reference",[&]{if(mpi.isRoot()) t=readReference(file);});
#if DGSEM_USE_MPI
  const auto broadcast=[&](void* data,int count,MPI_Datatype type) {
    if(MPI_Bcast(data,count,type,0,mpi.communicator())!=MPI_SUCCESS) throw std::runtime_error("Spherical reference MPI broadcast failed.");
  };
  std::array<int,5> shape{}; std::vector<double> metadata(parameterNumbers(t.parameters).size()),packed;
  mpiCollectiveTry(mpi.communicator(),"pack spherical reference",[&] {if(mpi.isRoot()) {
    auto fields=parameterNumbers(t.parameters); for(std::size_t i=0;i<fields.size();++i)metadata[i]=*fields[i].second;
    shape={int(t.radii.size()),int(t.times.size()),t.version,t.parameters.transport=="inviscid"?0:t.parameters.transport=="constant"?1:2,
      t.parameters.problem=="implosion"?0:t.parameters.problem=="uniform"?1:t.parameters.problem=="smooth-mixture"?2:3};
  }});
  broadcast(shape.data(),5,MPI_INT); broadcast(metadata.data(),int(metadata.size()),MPI_DOUBLE);
  auto fields=parameterNumbers(t.parameters); for(std::size_t i=0;i<fields.size();++i)*fields[i].second=metadata[i];
  t.version=shape[2]; t.parameters.transport=shape[3]==0?"inviscid":shape[3]==1?"constant":"chapman-enskog";
  t.parameters.problem=shape[4]==0?"implosion":shape[4]==1?"uniform":shape[4]==2?"smooth-mixture":"concentric-bubble";
  const int width=t.version==1?3:5; const std::size_t size=std::size_t(shape[0])*shape[1];
  mpiCollectiveTry(mpi.communicator(),"allocate spherical reference",[&] {
    t.radii.resize(shape[0]); t.times.resize(shape[1]);
    for(auto* v:{&t.shockRadii,&t.coarseShockRadii,&t.inwardRadii,&t.outwardRadii,&t.coarseInwardRadii,&t.coarseOutwardRadii})v->resize(shape[1]);
    if(t.version==1)t.values.resize(size);else t.mixtureValues.resize(size); packed.resize(width*size);
  });
  broadcast(t.radii.data(),shape[0],MPI_DOUBLE); broadcast(t.times.data(),shape[1],MPI_DOUBLE);
  for(auto* v:{&t.shockRadii,&t.coarseShockRadii,&t.inwardRadii,&t.outwardRadii,&t.coarseInwardRadii,&t.coarseOutwardRadii})broadcast(v->data(),shape[1],MPI_DOUBLE);
  if(mpi.isRoot()) for(std::size_t i=0;i<size;++i)for(int v=0;v<width;++v)packed[width*i+v]=t.version==1?t.values[i](v):t.mixtureValues[i](v);
  broadcast(packed.data(),int(packed.size()),MPI_DOUBLE);
  if(!mpi.isRoot())for(std::size_t i=0;i<size;++i)for(int v=0;v<width;++v) {
    if(t.version==1)t.values[i](v)=packed[width*i+v];else t.mixtureValues[i](v)=packed[width*i+v];
  }
#endif
  return t;
}

} // namespace dgsem::examples::spherical_implosion
