#pragma once

#include "dgsem3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>

namespace dgsem::examples::air_helium_shock {

using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using Diffusion = PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
using Budget = Eigen::Matrix<double, 6, 1>;

struct Parameters {
  double length = 0.01, pressure = 101325, temperature = 300, mach = 1.5;
  // Positions and material half-width are fractions of length.
  double shockPosition = 0.2, interfacePosition = 0.5, interfaceWidth = 0.02;
  double yLeft = 0.02, yRight = 0.98;
  double mu = 1.85e-5, kappa = 0.03, diffusivity = 7.14e-5;
  int axis = 0;
  std::string problem = "shock-interface", transport = "chapman-enskog";
  PressureEquilibriumThetaInterfaceSpeed3D thetaSpeed =
      PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact;

  void validate() const {
    for (double x : {length, pressure, temperature})
      if (!std::isfinite(x) || x <= 0) throw std::invalid_argument("Positive finite length/p/T required.");
    if (!std::isfinite(mach) || mach <= 1 || !std::isfinite(shockPosition) ||
        !std::isfinite(interfacePosition) || !std::isfinite(interfaceWidth) || interfaceWidth < 0 ||
        shockPosition <= 0 || shockPosition >= interfacePosition - interfaceWidth ||
        interfacePosition + interfaceWidth >= 1 || axis < 0 || axis > 2 ||
        !std::isfinite(yLeft) || !std::isfinite(yRight) || yLeft < 0 || yRight > 1 || yLeft >= yRight)
      throw std::invalid_argument("Require Mach>1 and 0<shock<interface-width<interface+width<1; direction=x/y/z.");
    if (problem != "shock-interface" && problem != "shock" && problem != "shock-mixture" &&
        problem != "contact" && problem != "uniform")
      throw std::invalid_argument("Problem: shock-interface, shock, shock-mixture, contact or uniform.");
    if (transport != "constant" && transport != "chapman-enskog" && transport != "inviscid")
      throw std::invalid_argument("Transport: constant, chapman-enskog or inviscid.");
    for (double x : {mu, kappa, diffusivity})
      if (!std::isfinite(x) || x < 0) throw std::invalid_argument("Nonnegative finite transport coefficients required.");
  }
  Eigen::Vector3d normal() const { return Eigen::Vector3d::Unit(axis); }
};

// A controlled implementation benchmark, not a reproduction of an experimental
// shock/bubble configuration. Rankine--Hugoniot sets only the incident shock;
// it is not an exact solution of the subsequent viscous material interaction.
class Problem {
 public:
  explicit Problem(Parameters p) : p_(std::move(p)),
      eq_(Eigen::Vector2d(1.4, 5. / 3), Eigen::Vector2d(287, 2077), p_.thetaSpeed) {
    p_.validate();
    std::shared_ptr<MulticomponentTransportClosure3D> closure;
    if (p_.transport == "chapman-enskog") {
      closure = std::make_shared<BinaryChapmanEnskogTransport3D>(
          std::array<ChapmanEnskogSpeciesTransportData3D, 2>{{
              {28.97, 78.6, 3.711, 0.71}, {4.002602, 10.2, 2.551, 2. / 3}}});
    } else {
      const double on = p_.transport == "inviscid" ? 0 : 1;
      closure = std::make_shared<ConstantMulticomponentTransport3D>(on * p_.mu,
          on * p_.kappa, Eigen::Vector2d::Constant(on * p_.diffusivity));
    }
    diffusion_ = std::make_shared<Diffusion>(eq_, closure);
  }
  const Parameters& parameters() const { return p_; }
  const Equation& equation() const { return eq_; }
  std::shared_ptr<Diffusion> diffusion() const { return diffusion_; }
  bool hasIncidentShock() const {
    return p_.problem == "shock-interface" || p_.problem == "shock" || p_.problem == "shock-mixture";
  }
  bool hasMaterialLayer() const { return p_.problem == "shock-interface" || p_.problem == "contact"; }
  double upstreamFraction() const { return p_.problem == "shock" ? 0 : p_.problem == "uniform" ? 0.5 : p_.yLeft; }
  double initialMaximumTemperature() const {
    return hasIncidentShock() ? std::max(p_.temperature, eq_.temperature(shockedState())) : p_.temperature;
  }
  double upstreamDensity() const { return eq_.density(ambient(upstreamFraction())); }
  double upstreamSoundSpeed() const { return eq_.soundSpeed(ambient(upstreamFraction())); }
  double shockSpeed() const { return p_.mach * upstreamSoundSpeed(); }
  double nominalImpactTime() const { return (p_.interfacePosition - p_.shockPosition) * p_.length / shockSpeed(); }
  Eigen::VectorXd ambient(double y = 0) const {
    const double rho = p_.pressure / ((287 * (1 - y) + 2077 * y) * p_.temperature);
    return eq_.primitiveToConservative(0, 0, 0, p_.pressure, rho * Eigen::Vector2d(1 - y, y));
  }
  Eigen::VectorXd shockedState() const {
    const double m2 = p_.mach * p_.mach;
    const double gamma = eq_.mixtureGamma(ambient(upstreamFraction()));
    const double compression = (gamma + 1) * m2 / ((gamma - 1) * m2 + 2);
    const double p2 = p_.pressure * (1 + 2 * gamma / (gamma + 1) * (m2 - 1));
    const Eigen::Vector3d velocity = shockSpeed() * (1 - 1 / compression) * p_.normal();
    return eq_.primitiveToConservative(velocity(0), velocity(1), velocity(2), p2,
        compression * upstreamDensity() * Eigen::Vector2d(1 - upstreamFraction(), upstreamFraction()));
  }
  double initialHelium(double fraction, double interiorFraction = std::numeric_limits<double>::quiet_NaN()) const {
    if (p_.problem == "shock") return 0;
    if (p_.problem == "shock-mixture") return p_.yLeft;
    if (p_.problem == "uniform") return 0.5;
    if (p_.interfaceWidth == 0) return strictlyLeft(fraction, p_.interfacePosition, interiorFraction) ? p_.yLeft : p_.yRight;
    const double r = (fraction - p_.interfacePosition) / p_.interfaceWidth;
    if (r <= -1) return p_.yLeft;
    if (r >= 1) return p_.yRight;
    // Compact C1 layer. Plateaus are exactly the user-specified fractions;
    // choosing 0/1 preserves exact absence without adding trace species.
    return p_.yLeft + (p_.yRight - p_.yLeft) * 0.5 * (1 + std::sin(0.5 * 3.14159265358979323846 * r));
  }
  Eigen::VectorXd initial(double fraction, double interiorFraction = std::numeric_limits<double>::quiet_NaN()) const {
    if (hasIncidentShock() && strictlyLeft(fraction, p_.shockPosition, interiorFraction))
      return shockedState();
    return ambient(initialHelium(fraction, interiorFraction));
  }
  Eigen::VectorXd initial(const Eigen::Vector3d& x) const { return initial(x(p_.axis) / p_.length); }
 private:
  static bool strictlyLeft(double fraction, double plane, double interiorFraction) {
    // Cartesian coordinates assembled from shape functions can differ by a few
    // ulps along a mathematically planar face. Give the whole discontinuity
    // plane the element's interior trace rather than seeding a patchwork of
    // shock states. Coordinate-only queries use the right trace at a tie.
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() *
        std::max({1., std::abs(fraction), std::abs(plane)});
    if (std::abs(fraction - plane) <= tolerance) return interiorFraction < plane - tolerance;
    return fraction < plane;
  }
  Parameters p_;
  Equation eq_;
  std::shared_ptr<Diffusion> diffusion_;
};

struct Scheme {
  std::string mode = "hybrid", form = "split", surface = "hllc", fv = "hllc";
  double alphaMax = 1, alphaMin = 0.001;
  bool smooth = true;
  void validate() const {
    if (mode != "hybrid" && mode != "full-fv" && mode != "dg") throw std::invalid_argument("Mode: hybrid/full-fv/dg.");
    if (form != "split" && form != "standard") throw std::invalid_argument("Volume form: split/standard.");
    if ((surface != "hllc" && surface != "rusanov") || (fv != "hllc" && fv != "rusanov"))
      throw std::invalid_argument("Surface/FV flux: hllc/rusanov.");
    HennemannGassnerShockIndicator3D(alphaMax, alphaMin, smooth);
  }
};
inline std::shared_ptr<HyperbolicNumericalFlux3D> flux(const std::string& name) {
  if (name == "hllc") return std::make_shared<PressureEquilibriumHLLCFlux3D>();
  return std::make_shared<PressureEquilibriumRusanovFlux3D>();
}
inline CartesianPeriodicFaces3D periodicFaces(int axis) { return {axis != 0, axis != 1, axis != 2}; }
inline const char* lowFace(int axis) { return axis == 0 ? "left" : axis == 1 ? "bottom" : "back"; }
inline const char* highFace(int axis) { return axis == 0 ? "right" : axis == 1 ? "top" : "front"; }

struct System {
  std::shared_ptr<BR1ParabolicOperator3D> br1;
  std::shared_ptr<DGHyperbolicParabolicOperator3D> spatial;
  std::shared_ptr<VolumeIntegralShockCapturingHG3D> hg;
};
inline System makeSystem(const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local,
    const Problem& problem, const Scheme& scheme) {
  scheme.validate();
  const auto& p = problem.parameters();
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  const auto inlet = problem.initial(0.0);
  hb->registerBoundary(lowFace(p.axis), std::make_shared<PressureEquilibriumFixedStateBoundary3D>(inlet));
  hb->registerBoundary(highFace(p.axis), std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
  pb->registerBoundary(lowFace(p.axis), std::make_shared<PressureEquilibriumDirichletParabolicBoundary3D>(
      [inlet](const Eigen::Vector3d&, double) { return inlet; }));
  pb->registerBoundary(highFace(p.axis), std::make_shared<ExtrapolateParabolicBoundary3D>());
  std::shared_ptr<VolumeIntegral3D> volume = std::make_shared<StandardVolumeIntegral3D>();
  if (scheme.form == "split") volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(
      std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  System system;
  if (scheme.mode != "dg") {
    system.hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(scheme.alphaMax, scheme.alphaMin, scheme.smooth),
        volume, flux(scheme.fv), nullptr, SubcellFiniteVolumeReconstruction3D::kFirstOrder,
        scheme.mode == "full-fv" ? HybridVolumeMode3D::kFullFiniteVolume : HybridVolumeMode3D::kIndicatorBlend);
    volume = system.hg;
  }
  volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(volume, scheme.form == "split" ?
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
  DGSpatialOperator3D hyper(ref, local.meshPtr(), std::make_shared<Equation>(problem.equation()),
      flux(scheme.surface), hb, volume);
  system.br1 = std::make_shared<BR1ParabolicOperator3D>(ref, local, problem.diffusion(), pb);
  system.spatial = std::make_shared<DGHyperbolicParabolicOperator3D>(hyper, system.br1);
  return system;
}
inline Eigen::VectorXd stateAt(const Field3D& field, int node, int element) {
  Eigen::VectorXd q(field.numVars());
  for (int v = 0; v < field.numVars(); ++v) q(v) = field.var(v)(node, element);
  return q;
}
inline Field3D sample(const Problem& problem, const OrthonormalLegendre3D& ref, const Mesh3D& mesh) {
  Field3D result(7, ref.numNodes(), mesh.numElements());
  const auto& p = problem.parameters();
  const Eigen::MatrixXd& coordinate = p.axis == 0 ? mesh.x() : p.axis == 1 ? mesh.y() : mesh.z();
  for (int e = 0; e < mesh.numElements(); ++e) {
    const double interior = 0.5 * (coordinate(0, e) + coordinate(ref.numNodes() - 1, e)) / p.length;
    for (int q = 0; q < ref.numNodes(); ++q) {
      const auto u = problem.initial(coordinate(q, e) / p.length, interior);
      for (int v = 0; v < 7; ++v) result.var(v)(q, e) = u(v);
    }
  }
  return result;
}
inline Eigen::VectorXd blending(const System& system, const Field3D& u, const StaticLocalMesh3D& local,
    const MPIInterfaceExchangeCache3D& exchange) {
  if (!system.hg) return Eigen::VectorXd::Zero(u.numElements());
  if (system.hg->mode() == HybridVolumeMode3D::kFullFiniteVolume) return Eigen::VectorXd::Ones(u.numElements());
  return system.hg->indicator().computeAlphaWithMPIInterfaceFaces(system.spatial->reference(), local.mesh(),
      system.spatial->equation(), u, local, exchange);
}

inline constexpr std::array<const char*, 24> plotNames{{"density", "velocity_x", "velocity_y", "velocity_z",
    "pressure_theta", "temperature", "Y_He", "theta", "rho_air", "rho_helium", "pressure_EOS",
    "closure_mismatch", "mu", "kappa", "D_He", "J_He_rhs_normal", "fourier_rhs_normal",
    "diffusion_enthalpy_rhs_normal", "max_diffusivity", "total_energy", "alpha", "normal_velocity",
    "normal_viscous_stress", "closure_relative"}};
inline Eigen::VectorXd plotValues(const Problem& problem, const Eigen::VectorXd& q,
    const Eigen::VectorXd& dx, const Eigen::VectorXd& dy, const Eigen::VectorXd& dz, double alpha) {
  const auto& eq = problem.equation(); const auto& diffusion = *problem.diffusion();
  const auto w = diffusion.gradientVariables(q);
  const auto properties = diffusion.transportProperties(w);
  const auto n = problem.parameters().normal();
  const auto f = diffusion.normalViscousFlux(w, dx, dy, dz, n);
  const double temperature = eq.temperature(q), p = eq.pressure(q);
  const double heat = properties.thermalConductivity * (n(0) * dx(4) + n(1) * dy(4) + n(2) * dz(4));
  const double enthalpy = temperature * eq.heatCapacitiesCp().dot(f.segment<2>(4));
  Eigen::VectorXd value(24);
  value << eq.density(q), eq.velocity(q), p, temperature, eq.massFractions(q)(1), eq.theta(q),
      q(4), q(5), eq.equationOfStatePressure(q), eq.pressureClosureMismatch(q),
      properties.dynamicViscosity, properties.thermalConductivity, properties.speciesDiffusivities(1),
      f(5), heat, enthalpy, diffusion.maxDiffusivity(q), q(3), alpha, eq.velocity(q).dot(n),
      f.head<3>().dot(n), eq.pressureClosureMismatch(q) / p;
  if (!value.allFinite()) throw std::runtime_error("Nonfinite shock/interface diagnostic.");
  return value;
}

struct Diagnostics {
  Budget integral = Budget::Zero(), rate = Budget::Zero(), netOut = Budget::Zero();
  Budget balance = Budget::Zero(), relativeBalance = Budget::Zero();
  Eigen::VectorXd minimum = Eigen::VectorXd::Constant(9, std::numeric_limits<double>::infinity());
  Eigen::VectorXd maximum = Eigen::VectorXd::Constant(9, -std::numeric_limits<double>::infinity());
  double alphaMax = 0, alphaMean = 0, activeFraction = 0, closureRelative = 0;
  double speciesFluxSum = 0, thetaFlux = 0, jHe = 0, heat = 0, enthalpy = 0, transverseVelocity = 0;
  double mixingWidth = 0, volume = 0;
  double closureMeanAbsolute = 0, closureRms = 0;
  double temperaturePeakPosition = std::numeric_limits<double>::infinity();
  double closurePeakPosition = std::numeric_limits<double>::infinity();
  double pressureAmbientDeviation = 0, initialSpeciesRangeViolation = 0;
};

inline Diagnostics analyze(const Problem& problem, const System& system, const Field3D& u, double time,
    const ParabolicGradient3D& gradient, const Eigen::VectorXd& alpha,
    const StaticLocalMesh3D& local, const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm = exchange.communicator(); const auto& ref = system.spatial->reference();
  const auto& mesh = local.mesh(); const auto& eq = problem.equation();
  const auto& h = system.spatial->hyperbolicOperator(); const auto& br1 = *system.br1;
  const auto rhs = system.spatial->computeRHSWithMPIInterfaceFaces(u, time, local, exchange);
  Diagnostics d;
  const auto& parameters = problem.parameters();
  const double yLow = problem.initialHelium(0), yHigh = problem.initialHelium(1);
  double localTemperatureMaximum = -std::numeric_limits<double>::infinity();
  mpiCollectiveTry(comm, "air/helium shock diagnostics", [&] {
    for (int e = 0; e < u.numElements(); ++e) {
      d.alphaMax = std::max(d.alphaMax, alpha(e)); d.alphaMean += alpha(e);
      d.activeFraction += alpha(e) > 0 ? 1 : 0;
      for (int q = 0; q < ref.numNodes(); ++q) {
        const auto state = stateAt(u, q, e);
        const auto dx = stateAt(gradient.dWdx(), q, e), dy = stateAt(gradient.dWdy(), q, e), dz = stateAt(gradient.dWdz(), q, e);
        const auto v = plotValues(problem, state, dx, dy, dz, alpha(e));
        Eigen::VectorXd bounds(9); bounds << v(0), v(4), v(5), v(6), v(7), v(12), v(13), v(14), v(21);
        d.minimum = d.minimum.cwiseMin(bounds); d.maximum = d.maximum.cwiseMax(bounds);
        const double weight = ref.weights()(q) * mesh.jacobians()(q, e);
        d.volume += weight; d.integral += weight * state.head<6>();
        d.rate += weight * stateAt(rhs, q, e).head<6>();
        d.mixingWidth += weight * 4 * v(6) * (1 - v(6));
        const double closure = std::abs(v(23));
        const double position = parameters.axis == 0 ? mesh.x()(q, e) :
            parameters.axis == 1 ? mesh.y()(q, e) : mesh.z()(q, e);
        if (closure > d.closureRelative) {
          d.closureRelative = closure; d.closurePeakPosition = position;
        } else if (closure == d.closureRelative) d.closurePeakPosition = std::min(d.closurePeakPosition, position);
        if (v(5) > localTemperatureMaximum) {
          localTemperatureMaximum = v(5); d.temperaturePeakPosition = position;
        } else if (v(5) == localTemperatureMaximum) d.temperaturePeakPosition = std::min(d.temperaturePeakPosition, position);
        d.closureMeanAbsolute += weight * closure;
        d.closureRms += weight * closure * closure;
        d.pressureAmbientDeviation = std::max(d.pressureAmbientDeviation, std::abs(v(4) - parameters.pressure));
        d.initialSpeciesRangeViolation = std::max({d.initialSpeciesRangeViolation, yLow - v(6), v(6) - yHigh});
        d.jHe = std::max(d.jHe, std::abs(v(15))); d.heat = std::max(d.heat, std::abs(v(16)));
        d.enthalpy = std::max(d.enthalpy, std::abs(v(17)));
        const auto velocity = eq.velocity(state); const auto n = problem.parameters().normal();
        d.transverseVelocity = std::max(d.transverseVelocity, (velocity - n * n.dot(velocity)).norm());
        const auto w = problem.diffusion()->gradientVariables(state);
        for (int axis = 0; axis < 3; ++axis) {
          const auto f = problem.diffusion()->normalViscousFlux(w, dx, dy, dz, Eigen::Vector3d::Unit(axis));
          d.speciesFluxSum = std::max(d.speciesFluxSum, std::abs(f(4) + f(5)));
          d.thetaFlux = std::max(d.thetaFlux, std::abs(f(6)));
        }
      }
    }
    const auto w = br1.computeGradientVariables(u);
    for (const auto& face : br1.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_", 0) == 0) continue;
      for (int a = 0; a < ref.numFaceNodes(); ++a) {
        const int e = face.element, q = ref.faceNodeIndices()(face.localFace, a);
        const int row = face.localFace * ref.numFaceNodes() + a;
        HyperbolicFaceGeometry3D hf; hf.boundaryName = face.boundaryName;
        hf.element = e; hf.localFace = face.localFace; hf.localNode = a;
        hf.coordinate = {mesh.faceNodeX()(row, e), mesh.faceNodeY()(row, e), mesh.faceNodeZ()(row, e)};
        hf.outwardNormal = {mesh.faceNormalsX()(row, e), mesh.faceNormalsY()(row, e), mesh.faceNormalsZ()(row, e)};
        hf.surfaceJacobian = mesh.faceJacobians()(row, e);
        ParabolicFaceGeometry3D pf; pf.boundaryName = hf.boundaryName; pf.element = e;
        pf.localFace = face.localFace; pf.localNode = a; pf.coordinate = hf.coordinate;
        pf.outwardNormal = hf.outwardNormal; pf.surfaceJacobian = hf.surfaceJacobian;
        const auto adv = h.hyperbolicBoundary().numericalFlux(eq, h.numericalFlux(), hf, stateAt(u, q, e), time);
        const auto visc = br1.parabolicBoundary().normalViscousFlux(br1.diffusion(), pf, stateAt(w, q, e),
            stateAt(gradient.dWdx(), q, e), stateAt(gradient.dWdy(), q, e), stateAt(gradient.dWdz(), q, e), time);
        d.netOut += ref.faceWeights()(a) * hf.surfaceJacobian * (adv - visc).head<6>();
      }
    }
  });
  d.volume = mpiAllReduceSum(d.volume, comm);
  d.closureMeanAbsolute = mpiAllReduceSum(d.closureMeanAbsolute, comm) / d.volume;
  d.closureRms = std::sqrt(mpiAllReduceSum(d.closureRms, comm) / d.volume);
  d.mixingWidth = problem.parameters().length * mpiAllReduceSum(d.mixingWidth, comm) / d.volume;
  for (int v = 0; v < 6; ++v) {
    d.integral(v) = mpiAllReduceSum(d.integral(v), comm);
    d.rate(v) = mpiAllReduceSum(d.rate(v), comm); d.netOut(v) = mpiAllReduceSum(d.netOut(v), comm);
  }
  d.balance = d.rate + d.netOut;
  const double rho = problem.upstreamDensity(), sound = problem.upstreamSoundSpeed();
  Budget scale; scale << rho * sound, rho * sound, rho * sound, rho * sound * sound, rho, rho;
  scale *= d.volume * sound / problem.parameters().length;
  for (int v = 0; v < 6; ++v)
    d.relativeBalance(v) = d.balance(v) / std::max(scale(v), std::abs(d.rate(v)) + std::abs(d.netOut(v)));
  for (int v = 0; v < 9; ++v) {
    d.minimum(v) = mpiAllReduceMin(d.minimum(v), comm); d.maximum(v) = mpiAllReduceMax(d.maximum(v), comm);
  }
  const double localClosureMaximum = d.closureRelative;
  for (double* x : {&d.alphaMax, &d.closureRelative, &d.speciesFluxSum, &d.thetaFlux,
                   &d.jHe, &d.heat, &d.enthalpy, &d.transverseVelocity,
                   &d.pressureAmbientDeviation, &d.initialSpeciesRangeViolation}) *x = mpiAllReduceMax(*x, comm);
  // MPI maxima are values from actual nodes. Exact equality selects the ranks
  // owning a maximum; the smallest normal coordinate breaks ties deterministically.
  d.temperaturePeakPosition = mpiAllReduceMin(localTemperatureMaximum == d.maximum(2) ?
      d.temperaturePeakPosition : std::numeric_limits<double>::infinity(), comm);
  d.closurePeakPosition = mpiAllReduceMin(localClosureMaximum == d.closureRelative ?
      d.closurePeakPosition : std::numeric_limits<double>::infinity(), comm);
  const double elements = mpiAllReduceSum(double(u.numElements()), comm);
  d.alphaMean = mpiAllReduceSum(d.alphaMean, comm) / elements;
  d.activeFraction = mpiAllReduceSum(d.activeFraction, comm) / elements;
  return d;
}
}  // namespace dgsem::examples::air_helium_shock
