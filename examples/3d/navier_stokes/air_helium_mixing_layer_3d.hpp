#pragma once

#include "dgsem3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem::examples::air_helium {

using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using Diffusion = PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
using States = Eigen::Matrix<double, 7, Eigen::Dynamic>;
constexpr double pi = 3.14159265358979323846;

inline std::string decimal(double x) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(16) << x;
  auto value = out.str();
  while (value.back() == '0') value.pop_back();
  if (value.back() == '.') value += '0';
  return value;
}

struct Parameters {
  double length = 0.001, end = 0.000002;
  double pressure = 101325, temperature = 300, temperatureAmplitude = 0;
  double yLow = 0.02, yHigh = 0.98, width = 0.04;
  double mu = 1.85e-5, kappa = 0.03, diffusivity = 7.14e-5;
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  std::string transport = "chapman-enskog", direction = "x";

  Eigen::Vector3d wavevector() const {
    if (direction == "x") return Eigen::Vector3d::UnitX();
    if (direction == "y") return Eigen::Vector3d::UnitY();
    if (direction == "z") return Eigen::Vector3d::UnitZ();
    if (direction == "diagonal") return Eigen::Vector3d::Ones();
    throw std::invalid_argument("Direction: x, y, z or diagonal.");
  }
  Eigen::Vector3d normal() const { return wavevector().normalized(); }
  double normalPeriod() const { return length / wavevector().norm(); }
  double phase(const Eigen::Vector3d& x) const {
    const double a = wavevector().dot(x) / length;
    return a - std::floor(a);
  }
  void validate() const {
    for (double x : {length, end, pressure, temperature, width})
      if (!std::isfinite(x) || x <= 0) throw std::invalid_argument("Positive finite length/time/p/T/width required.");
    if (width > 0.25 || !std::isfinite(yLow) || !std::isfinite(yHigh) ||
        yLow < 0 || yHigh > 1 || yLow >= yHigh || !velocity.allFinite() ||
        !std::isfinite(temperatureAmplitude) || std::abs(temperatureAmplitude) >= 0.5)
      throw std::invalid_argument("Invalid mixing-layer composition, width, velocity or temperature amplitude.");
    for (double x : {mu, kappa, diffusivity})
      if (!std::isfinite(x) || x < 0) throw std::invalid_argument("Nonnegative finite transport coefficients required.");
    if (transport != "constant" && transport != "chapman-enskog")
      throw std::invalid_argument("Transport: constant or chapman-enskog.");
    wavevector();
  }
  // Physical parameters only. The file reader rejects a reference for any
  // different PDE/initial condition, direction, units or final time.
  std::string signature() const {
    std::ostringstream out;
    out << std::scientific << std::setprecision(17) << "pe-air-he-v1|" << transport << '|' << direction;
    for (double x : {length, end, pressure, temperature, temperatureAmplitude,
                     yLow, yHigh, width, mu, kappa, diffusivity,
                     velocity(0), velocity(1), velocity(2)}) out << '|' << x;
    return out.str();
  }
};

class Problem {
 public:
  explicit Problem(Parameters parameters) : parameters_(std::move(parameters)),
      equation_(Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(287, 2077)) {
    parameters_.validate();
    std::shared_ptr<MulticomponentTransportClosure3D> closure;
    if (parameters_.transport == "constant") {
      closure = std::make_shared<ConstantMulticomponentTransport3D>(parameters_.mu,
          parameters_.kappa, Eigen::Vector2d::Constant(parameters_.diffusivity));
    } else {
      closure = std::make_shared<BinaryChapmanEnskogTransport3D>(
          std::array<ChapmanEnskogSpeciesTransportData3D, 2>{{
              {28.97, 78.6, 3.711, 0.71}, {4.002602, 10.2, 2.551, 2. / 3}}});
    }
    diffusion_ = std::make_shared<Diffusion>(equation_, closure);
  }
  const Parameters& parameters() const { return parameters_; }
  const Equation& equation() const { return equation_; }
  std::shared_ptr<Diffusion> diffusion() const { return diffusion_; }
  Eigen::VectorXd initial(double phase) const {
    const double y = parameters_.yLow + 0.5 * (parameters_.yHigh - parameters_.yLow) *
        (1 + std::tanh(std::cos(2 * pi * phase) / (2 * pi * parameters_.width)));
    const Eigen::Vector2d fractions(1 - y, y);
    const double temperature = parameters_.temperature *
        (1 + parameters_.temperatureAmplitude * std::sin(2 * pi * phase));
    const double rho = parameters_.pressure / (fractions.dot(equation_.gasConstants()) * temperature);
    return equation_.primitiveToConservative(parameters_.velocity(0), parameters_.velocity(1),
        parameters_.velocity(2), parameters_.pressure, rho * fractions);
  }
  Eigen::VectorXd initial(const Eigen::Vector3d& x) const { return initial(parameters_.phase(x)); }
  Eigen::VectorXd observable(const Eigen::VectorXd& q) const {
    Eigen::VectorXd value(10);
    value << equation_.density(q), equation_.velocity(q), equation_.pressure(q),
        equation_.temperature(q), equation_.massFractions(q)(1), equation_.theta(q), q(4), q(5);
    return value;
  }
 private:
  Parameters parameters_;
  Equation equation_;
  std::shared_ptr<Diffusion> diffusion_;
};

inline int periodicIndex(int i, int count) { return (i % count + count) % count; }

// Fourth-order periodic differences on POINT values, not finite-volume cell
// averages. Conservative flux divergences telescope; theta uses -u_n D(theta).
// This reference shares thermodynamics/constitutive laws, but uses neither
// DGSEM differentiation, BR1 traces nor DG Runge-Kutta assembly.
inline Eigen::MatrixXd derivative4(const Eigen::MatrixXd& values, double spacing) {
  const int count = static_cast<int>(values.cols());
  if (count < 8 || !values.allFinite() || !std::isfinite(spacing) || spacing <= 0)
    throw std::invalid_argument("Invalid periodic FD4 data/spacing.");
  Eigen::MatrixXd result(values.rows(), count);
  for (int i = 0; i < count; ++i) {
    // Subtract paired neighbors before scaling, so a large constant pressure
    // contributes exactly zero instead of cancellation noise.
    result.col(i) = (8 * (values.col(periodicIndex(i + 1, count)) -
        values.col(periodicIndex(i - 1, count))) -
        (values.col(periodicIndex(i + 2, count)) -
         values.col(periodicIndex(i - 2, count)))) / (12 * spacing);
  }
  return result;
}

inline Eigen::VectorXd interpolatePeriodic(const States& values, double phase) {
  if (values.cols() < 4 || !std::isfinite(phase)) throw std::invalid_argument("Invalid periodic interpolation grid/phase.");
  const double position = (phase - std::floor(phase)) * values.cols();
  const int i = static_cast<int>(std::floor(position));
  const double t = position - i;
  const std::array<double, 4> weights{{-t * (t - 1) * (t - 2) / 6,
      (t + 1) * (t - 1) * (t - 2) / 2,
      -(t + 1) * t * (t - 2) / 2, (t + 1) * t * (t - 1) / 6}};
  Eigen::VectorXd q = Eigen::VectorXd::Zero(7);
  for (int j = 0; j < 4; ++j) q += weights[j] * values.col(periodicIndex(i + j - 1, values.cols()));
  return q;
}

class Reference1D {
 public:
  Reference1D(std::shared_ptr<Diffusion> diffusion, Eigen::Vector3d normal, double length,
      int points, const std::function<Eigen::VectorXd(double)>& initial)
      : diffusion_(std::move(diffusion)), normal_(std::move(normal)), length_(length), values_(7, checkedPoints(points)) {
    if (!diffusion_ || points < 16 || points > 1048576 || !std::isfinite(length_) || length_ <= 0 ||
        !normal_.allFinite() || std::abs(normal_.norm() - 1) > 1e-12)
      throw std::invalid_argument("Invalid 1D reference model/grid/normal.");
    for (int i = 0; i < points; ++i) values_.col(i) = initial(double(i) / points);
    validate(values_);
  }
  const States& values() const { return values_; }
  int steps() const { return steps_; }
  int rejected() const { return rejected_; }
  double time() const { return time_; }
  States rhs(const States& q) const {
    validate(q);
    const int count = q.cols();
    Eigen::MatrixXd w(diffusion_->numGradientVars(), count);
    for (int i = 0; i < count; ++i) w.col(i) = diffusion_->gradientVariables(q.col(i));
    const auto dw = derivative4(w, length_ / count);
    States totalFlux(7, count);
    const auto& eq = diffusion_->eulerEquation();
    for (int i = 0; i < count; ++i) {
      totalFlux.col(i) = eq.normalFlux(q.col(i), normal_) - diffusion_->normalViscousFlux(
          w.col(i), normal_(0) * dw.col(i), normal_(1) * dw.col(i), normal_(2) * dw.col(i), normal_);
    }
    States result = -derivative4(totalFlux, length_ / count);
    const auto dq = derivative4(q, length_ / count);
    for (int i = 0; i < count; ++i) result(6, i) = -eq.velocity(q.col(i)).dot(normal_) * dq(6, i);
    return result;
  }
  void advance(double end, double cfl = 0.25, double cflParabolic = 0.12, int maxSteps = 1000000) {
    if (!std::isfinite(end) || end < time_ || !std::isfinite(cfl) || cfl <= 0 || cfl > 0.5 ||
        !std::isfinite(cflParabolic) || cflParabolic <= 0 || cflParabolic > 0.2 || maxSteps < 1)
      throw std::invalid_argument("Invalid FD4 final time/CFL/step limit.");
    const auto& eq = diffusion_->eulerEquation();
    while (time_ < end) {
      if (steps_ >= maxSteps) throw std::runtime_error("1D reference maximum steps reached before final time.");
      double speed = 0, nu = 0;
      for (int i = 0; i < values_.cols(); ++i) {
        const auto q = values_.col(i).eval();
        // Also bound the frozen-theta acoustic speed when the two pressure
        // closures differ. This changes the stability estimate, not the PDE.
        const double acoustic = std::max(eq.soundSpeed(q),
            std::sqrt((1 + 1 / eq.theta(q)) * eq.pressure(q) / eq.density(q)));
        speed = std::max(speed, std::abs(eq.velocity(q).dot(normal_)) + acoustic);
        nu = std::max(nu, diffusion_->maxDiffusivity(q));
      }
      const double h = length_ / values_.cols();
      double dt = std::min({end - time_, cfl * h / speed,
          nu > 0 ? cflParabolic * h * h / nu : std::numeric_limits<double>::infinity()});
      bool accepted = false;
      for (int attempt = 0; attempt < 12; ++attempt) {
        if (!(dt > 0) || !std::isfinite(dt) || time_ + dt == time_)
          throw std::runtime_error("1D reference time-step underflow.");
        try {
          const States k1 = rhs(values_);
          const States k2 = rhs((values_ + 0.5 * dt * k1).eval());
          const States k3 = rhs((values_ + 0.5 * dt * k2).eval());
          const States k4 = rhs((values_ + dt * k3).eval());
          States next = values_ + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
          validate(next);
          values_ = std::move(next);
          time_ = dt >= end - time_ ? end : time_ + dt;
          ++steps_; accepted = true; break;
        } catch (const std::domain_error&) {
          dt *= 0.5; ++rejected_;
        }
      }
      if (!accepted) throw std::runtime_error("1D reference exhausted admissibility retries.");
    }
  }
 private:
  static int checkedPoints(int points) {
    if (points < 16 || points > 1048576) throw std::invalid_argument("Invalid FD4 point count.");
    return points;
  }
  void validate(const States& q) const {
    const auto& eq = diffusion_->eulerEquation();
    if (q.rows() != 7 || q.cols() != values_.cols() || !q.allFinite())
      throw std::domain_error("Nonfinite/mismatched 1D reference state.");
    for (int i = 0; i < q.cols(); ++i)
      if (!eq.isAdmissible(q.col(i), 0, 1e-12, 1e-12, 1e-14))
        throw std::domain_error("Nonpositive 1D reference state; no composition/theta clipping is applied.");
  }
  std::shared_ptr<Diffusion> diffusion_;
  Eigen::Vector3d normal_;
  double length_, time_ = 0;
  States values_;
  int steps_ = 0, rejected_ = 0;
};

struct ReferencePair {
  States coarse, fine;
  int coarseSteps = 0, fineSteps = 0, rejected = 0;
};

inline ReferencePair computeReference(const Problem& problem, int points, double cfl,
    double cflParabolic, int maxSteps) {
  const auto& p = problem.parameters();
  if (points < 16 || points > 524288) throw std::invalid_argument("Reference coarse points must be in [16,524288].");
  const auto initial = [&](double a) { return problem.initial(a); };
  Reference1D coarse(problem.diffusion(), p.normal(), p.normalPeriod(), points, initial);
  Reference1D fine(problem.diffusion(), p.normal(), p.normalPeriod(), 2 * points, initial);
  coarse.advance(p.end, cfl, cflParabolic, maxSteps);
  fine.advance(p.end, cfl, cflParabolic, maxSteps);
  return {coarse.values(), fine.values(), coarse.steps(), fine.steps(), coarse.rejected() + fine.rejected()};
}

inline const std::array<const char*, 10> observableNames{{
    "rho", "u", "v", "w", "p", "T", "Y_He", "theta", "rho_air", "rho_helium"}};

// Extra plotting diagnostics use +div(Fv) RHS flux signs.
inline Eigen::VectorXd diagnostics(const Problem& problem, const Eigen::VectorXd& q,
    const Eigen::VectorXd& dx, const Eigen::VectorXd& dy, const Eigen::VectorXd& dz) {
  const auto model = problem.diffusion();
  const auto w = model->gradientVariables(q);
  const auto properties = model->transportProperties(w);
  const auto n = problem.parameters().normal();
  const auto flux = model->normalViscousFlux(w, dx, dy, dz, n);
  const double heat = properties.thermalConductivity * (n(0) * dx(4) + n(1) * dy(4) + n(2) * dz(4));
  const double enthalpy = w(4) * problem.equation().heatCapacitiesCp().dot(flux.segment<2>(4));
  Eigen::VectorXd values(12);
  values << problem.equation().equationOfStatePressure(q), problem.equation().pressureClosureMismatch(q),
      properties.dynamicViscosity, properties.thermalConductivity, properties.speciesDiffusivities(1),
      flux(5), heat, enthalpy, model->maxDiffusivity(q), flux(4) + flux(5), flux(6),
      problem.equation().velocity(q).dot(n);
  return values;
}

inline void writeReference(const std::filesystem::path& path, const Problem& problem, const ReferencePair& pair) {
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Cannot write 1D reference: " + path.string());
  out << "# " << problem.parameters().signature() << '\n';
  out << "# FD4 point values; independent theta advection; zero theta viscous flux; coarse/fine are numerical references\n";
  out << "level,phase,s,momentum_x,momentum_y,momentum_z,total_energy,rho_air,rho_helium,theta";
  for (const auto* name : observableNames) out << ',' << name << "_observable";
  out << ",p_EOS,closure_mismatch,mu,kappa,D_He,J_He_rhs_normal,fourier_rhs_normal,diffusion_enthalpy_rhs_normal,max_diffusivity\n";
  out << std::setprecision(17);
  for (int level = 0; level < 2; ++level) {
    const auto& q = level ? pair.fine : pair.coarse;
    Eigen::MatrixXd w(problem.diffusion()->numGradientVars(), q.cols());
    for (int i = 0; i < q.cols(); ++i) w.col(i) = problem.diffusion()->gradientVariables(q.col(i));
    const auto dw = derivative4(w, problem.parameters().normalPeriod() / q.cols());
    for (int i = 0; i < q.cols(); ++i) {
      const double phase = double(i) / q.cols(); const auto n = problem.parameters().normal();
      out << (level ? "fine" : "coarse") << ',' << phase << ',' << phase * problem.parameters().normalPeriod();
      for (int v = 0; v < 7; ++v) out << ',' << q(v, i);
      const auto observables = problem.observable(q.col(i));
      for (int v = 0; v < 10; ++v) out << ',' << observables(v);
      const auto extra = diagnostics(problem, q.col(i), n(0) * dw.col(i), n(1) * dw.col(i), n(2) * dw.col(i));
      for (int v = 0; v < 9; ++v) out << ',' << extra(v);
      out << '\n';
    }
  }
  out.flush(); if (!out) throw std::runtime_error("1D reference write failed.");
}

inline ReferencePair readReference(const std::filesystem::path& path, const Problem& problem) {
  std::ifstream in(path); std::string line;
  if (!in || !std::getline(in, line) || line != "# " + problem.parameters().signature())
    throw std::invalid_argument("Reference metadata does not match physical parameters/final time: " + path.string());
  std::array<std::vector<Eigen::VectorXd>, 2> data;
  std::array<std::vector<double>, 2> phase;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#' || line.rfind("level,", 0) == 0) continue;
    std::stringstream row(line); std::string token;
    std::getline(row, token, ','); const int level = token == "coarse" ? 0 : token == "fine" ? 1 : -1;
    if (level < 0) throw std::invalid_argument("Invalid reference level.");
    std::vector<double> numbers;
    while (std::getline(row, token, ',')) {
      std::size_t count = 0; const double value = std::stod(token, &count);
      if (count != token.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid reference number.");
      numbers.push_back(value);
    }
    if (numbers.size() != 28) throw std::invalid_argument("Invalid reference column count.");
    Eigen::VectorXd q(7); for (int v = 0; v < 7; ++v) q(v) = numbers[v + 2];
    if (!problem.equation().isAdmissible(q, 0, 1e-12, 1e-12, 1e-14)) throw std::invalid_argument("Invalid reference state.");
    if (std::abs(numbers[1] - numbers[0] * problem.parameters().normalPeriod()) > 1e-12 * problem.parameters().length)
      throw std::invalid_argument("Invalid reference normal coordinate.");
    phase[level].push_back(numbers[0]); data[level].push_back(q);
  }
  if (!in.eof() || data[0].size() < 16 || data[0].size() > 524288 || data[1].size() != 2 * data[0].size())
    throw std::invalid_argument("Incomplete 1D reference pair.");
  ReferencePair pair;
  for (int level = 0; level < 2; ++level) {
    auto& q = level ? pair.fine : pair.coarse; const int count = data[level].size(); q.resize(7, count);
    for (int i = 0; i < count; ++i) {
      if (std::abs(phase[level][i] - double(i) / count) > 2e-14)
        throw std::invalid_argument("Reference must contain ordered uniform periodic point samples.");
      q.col(i) = data[level][i];
    }
  }
  return pair;
}

inline Eigen::VectorXd tensorInterpolate(const Eigen::VectorXd& input, const Eigen::MatrixXd& p) {
  const int n = p.cols(), m = p.rows();
  Eigen::VectorXd a(m * n * n), b(m * m * n), out(m * m * m);
  for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j)
    a.segment(m * (j + n * k), m) = p * input.segment(n * (j + n * k), n);
  for (int k = 0; k < n; ++k) for (int i = 0; i < m; ++i) for (int j = 0; j < m; ++j) {
    double v = 0; for (int l = 0; l < n; ++l) v += p(j, l) * a(i + m * (l + n * k));
    b(i + m * (j + m * k)) = v;
  }
  for (int j = 0; j < m; ++j) for (int i = 0; i < m; ++i) for (int k = 0; k < m; ++k) {
    double v = 0; for (int l = 0; l < n; ++l) v += p(k, l) * b(i + m * (j + m * l));
    out(i + m * (j + m * k)) = v;
  }
  return out;
}

}  // namespace dgsem::examples::air_helium
