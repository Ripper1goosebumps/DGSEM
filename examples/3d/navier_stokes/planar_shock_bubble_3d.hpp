#pragma once

#include "air_helium_shock_interface_3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_open_boundary_3d.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace dgsem::examples::planar_shock_bubble {

using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using Diffusion = PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
using Scheme = air_helium_shock::Scheme;
using Budget = Eigen::Matrix<double, 6, 1>;
using air_helium_shock::stateAt;

// Niederhaus et al., JFM 594 (2008), scenario 3, Table 1 and Section 4.
// Section 4.3 specifies 293 K (Table 2's caption instead says 300 K).
// Axes are relabelled so the incident shock propagates in +x. The full
// sphere and fixed axial length are adaptations of the quarter-domain study.
struct Parameters {
  Eigen::Vector3d minimum{0, -0.1016, -0.1016};
  Eigen::Vector3d maximum{0.4064, 0.1016, 0.1016};
  Eigen::Vector3d center{0.075, 0, 0};
  double radius = 0.0254, shockPosition = 0.02;
  double pressure = 101300, temperature = 293, mach = 1.68;
  double gammaAir = 1.399, gammaHelium = 1.667;
  double molarAir = 28.967, molarHelium = 4.003; // g/mol
  double referenceSpeed = 1344; // Table 1: normalization only, not gas velocity
  int interfaceSamples = 10;
  std::string transport = "inviscid", boundary = "characteristic";
  PressureEquilibriumThetaInterfaceSpeed3D thetaSpeed =
      PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact;

  void validate() const {
    if (!minimum.allFinite() || !maximum.allFinite() || !center.allFinite() ||
        (maximum.array() <= minimum.array()).any())
      throw std::invalid_argument("Finite, ordered box coordinates required.");
    for (double value : {radius, pressure, temperature, molarAir, molarHelium, referenceSpeed})
      if (!std::isfinite(value) || value <= 0) throw std::invalid_argument("Positive finite bubble/gas parameters required.");
    if (!std::isfinite(mach) || mach <= 1 || !std::isfinite(gammaAir) || gammaAir <= 1 ||
        !std::isfinite(gammaHelium) || gammaHelium <= 1 || !std::isfinite(shockPosition) ||
        shockPosition <= minimum.x() || shockPosition >= center.x() - radius ||
        ((center.array() - radius) <= minimum.array()).any() ||
        ((center.array() + radius) >= maximum.array()).any() ||
        interfaceSamples < 1 || interfaceSamples > 100)
      throw std::invalid_argument("Require Mach/gammas>1, an interior sphere and a separated upstream shock; samples=1..100.");
    if (transport != "inviscid" && transport != "chapman-enskog")
      throw std::invalid_argument("Transport: inviscid or chapman-enskog.");
    if (boundary != "extrapolate" && boundary != "characteristic")
      throw std::invalid_argument("Boundary: extrapolate or characteristic.");
  }
  Eigen::Vector2d gasConstants() const {
    constexpr double universal = 8.31446261815324;
    return {1000 * universal / molarAir, 1000 * universal / molarHelium};
  }
};

class Problem {
 public:
  explicit Problem(Parameters p) : p_(checked(std::move(p))),
      eq_(Eigen::Vector2d(p_.gammaAir, p_.gammaHelium), p_.gasConstants(), p_.thetaSpeed) {
    const auto constants = p_.gasConstants();
    const double rhoAir = p_.pressure / (constants(0) * p_.temperature);
    const double rhoHe = p_.pressure / (constants(1) * p_.temperature);
    air_ = eq_.primitiveToConservative(0, 0, 0, p_.pressure, Eigen::Vector2d(rhoAir, 0));
    helium_ = eq_.primitiveToConservative(0, 0, 0, p_.pressure, Eigen::Vector2d(0, rhoHe));
    const double m2 = p_.mach * p_.mach;
    const double compression = (p_.gammaAir + 1) * m2 / ((p_.gammaAir - 1) * m2 + 2);
    const double postPressure = p_.pressure * (1 + 2 * p_.gammaAir / (p_.gammaAir + 1) * (m2 - 1));
    shocked_ = eq_.primitiveToConservative(shockSpeed() * (1 - 1 / compression), 0, 0,
        postPressure, Eigen::Vector2d(compression * rhoAir, 0));
    std::shared_ptr<MulticomponentTransportClosure3D> closure;
    if (p_.transport == "chapman-enskog")
      closure = std::make_shared<BinaryChapmanEnskogTransport3D>(
          std::array<ChapmanEnskogSpeciesTransportData3D, 2>{{
              {p_.molarAir, 78.6, 3.711, 0.71}, {p_.molarHelium, 10.2, 2.551, 2. / 3}}});
    else closure = std::make_shared<ConstantMulticomponentTransport3D>(0, 0, Eigen::Vector2d::Zero());
    diffusion_ = std::make_shared<Diffusion>(eq_, closure);
  }
  const Parameters& parameters() const { return p_; }
  const Equation& equation() const { return eq_; }
  std::shared_ptr<Diffusion> diffusion() const { return diffusion_; }
  const Eigen::VectorXd& air() const { return air_; }
  const Eigen::VectorXd& helium() const { return helium_; }
  const Eigen::VectorXd& shocked() const { return shocked_; }
  double shockSpeed() const { return p_.mach * std::sqrt(p_.gammaAir * p_.gasConstants()(0) * p_.temperature); }
  double impactTime() const { return (p_.center.x() - p_.radius - p_.shockPosition) / shockSpeed(); }
  double characteristicTime() const { return p_.radius / p_.referenceSpeed; }
  double tau(double time) const { return (time - impactTime()) / characteristicTime(); }
  double physicalTime(double tauValue) const { return impactTime() + tauValue * characteristicTime(); }
  double analyticVolume() const { return 4 * std::acos(-1.) * std::pow(p_.radius, 3) / 3; }
  // Geometric VOF f is not the helium mass fraction. Linear mixing of these
  // resting pure states preserves common p and T, including independent theta.
  Eigen::VectorXd mixture(double f) const { return (1 - f) * air_ + f * helium_; }
  Eigen::VectorXd background(const Eigen::Vector3d& x, double time) const {
    return x.x() < p_.shockPosition + shockSpeed() * time ? shocked_ : air_;
  }
  double moleFraction(const Eigen::VectorXd& q) const {
    const double a = q(4) / p_.molarAir, h = q(5) / p_.molarHelium;
    return h / (a + h);
  }
  double sphereFraction(const Eigen::Vector3d& low, const Eigen::Vector3d& high) const {
    double nearest = 0, farthest = 0;
    for (int d = 0; d < 3; ++d) {
      const double a = low(d) - p_.center(d), b = high(d) - p_.center(d);
      nearest += a > 0 ? a * a : b < 0 ? b * b : 0;
      farthest += std::max(a * a, b * b);
    }
    const double r2 = p_.radius * p_.radius;
    if (nearest >= r2) return 0;
    if (farthest <= r2) return 1;
    int inside = 0; const int n = p_.interfaceSamples;
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const Eigen::Vector3d x = low + (high - low).cwiseProduct(
          Eigen::Vector3d((i + .5) / n, (j + .5) / n, (k + .5) / n));
      inside += (x - p_.center).squaredNorm() < r2;
    }
    return double(inside) / (n * n * n);
  }
 private:
  static Parameters checked(Parameters p) { p.validate(); return p; }
  Parameters p_;
  Equation eq_;
  Eigen::VectorXd air_, helium_, shocked_;
  std::shared_ptr<Diffusion> diffusion_;
};

inline Field3D sample(const Problem& problem, const OrthonormalLegendre3D& ref, const Mesh3D& mesh) {
  const int n = ref.numNodes1D(); const auto& p = problem.parameters();
  Eigen::VectorXd edges(n + 1); edges(0) = 0;
  for (int i = 0; i < n; ++i) edges(i + 1) = edges(i) + .5 * ref.weights1D()(i);
  edges(n) = 1;
  Field3D u(7, ref.numNodes(), mesh.numElements());
  for (int e = 0; e < mesh.numElements(); ++e) {
    const Eigen::Vector3d low(mesh.x()(0, e), mesh.y()(0, e), mesh.z()(0, e));
    const int last = ref.numNodes() - 1;
    const Eigen::Vector3d high(mesh.x()(last, e), mesh.y()(last, e), mesh.z()(last, e));
    const auto width = (high - low).eval(); const double interior = .5 * (low.x() + high.x());
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() *
        std::max({1., std::abs(p.shockPosition), std::abs(low.x()), std::abs(high.x())});
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
      const int q = i + n * (j + n * k); const double x = mesh.x()(q, e);
      // Face-aligned shock nodes use their element's interior trace.
      const bool shocked = std::abs(x - p.shockPosition) <= tolerance ?
          interior < p.shockPosition - tolerance : x < p.shockPosition;
      Eigen::VectorXd state;
      if (shocked) state = problem.shocked();
      else {
        const Eigen::Vector3d a = low + width.cwiseProduct(Eigen::Vector3d(edges(i), edges(j), edges(k)));
        const Eigen::Vector3d b = low + width.cwiseProduct(Eigen::Vector3d(edges(i + 1), edges(j + 1), edges(k + 1)));
        state = problem.mixture(problem.sphereFraction(a, b));
      }
      for (int v = 0; v < 7; ++v) u.var(v)(q, e) = state(v);
    }
  }
  return u;
}

struct System {
  std::shared_ptr<DGSpatialOperator3D> hyperbolic;
  std::shared_ptr<BR1ParabolicOperator3D> br1;
  std::shared_ptr<DGHyperbolicParabolicOperator3D> coupled;
  std::shared_ptr<VolumeIntegralShockCapturingHG3D> hg;
  std::shared_ptr<HyperbolicNumericalFlux3D> surfaceFlux, fvFlux;
};

inline System makeSystem(const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local,
    const Problem& problem, const Scheme& scheme) {
  scheme.validate(); System s;
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  for (const char* face : {"left", "right", "bottom", "top", "back", "front"}) {
    if (problem.parameters().boundary == "characteristic") {
      // The incident background includes its moving planar shock. A single
      // unshocked farfield state would contradict the initialized shocked slab.
      const auto reference = [problem](const Eigen::Vector3d& x, double t) { return problem.background(x, t); };
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(reference).registerBoundary(face, *hb, *pb);
    } else {
      hb->registerBoundary(face, std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
      pb->registerBoundary(face, std::make_shared<ExtrapolateParabolicBoundary3D>());
    }
  }
  s.surfaceFlux = air_helium_shock::flux(scheme.surface);
  s.fvFlux = air_helium_shock::flux(scheme.fv);
  std::shared_ptr<VolumeIntegral3D> volume = std::make_shared<StandardVolumeIntegral3D>();
  if (scheme.form == "split") volume = std::make_shared<FluxDifferencingVolumeIntegral3D>(
      std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  if (scheme.mode != "dg") {
    s.hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(scheme.alphaMax, scheme.alphaMin, scheme.smooth),
        volume, s.fvFlux, nullptr, SubcellFiniteVolumeReconstruction3D::kFirstOrder,
        scheme.mode == "full-fv" ? HybridVolumeMode3D::kFullFiniteVolume : HybridVolumeMode3D::kIndicatorBlend);
    volume = s.hg;
  }
  volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(volume, scheme.form == "split" ?
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
  s.hyperbolic = std::make_shared<DGSpatialOperator3D>(ref, local.meshPtr(),
      std::make_shared<Equation>(problem.equation()), s.surfaceFlux, hb, volume);
  // In inviscid runs BR1 is used only for output gradients, never in RK stages.
  s.br1 = std::make_shared<BR1ParabolicOperator3D>(ref, local, problem.diffusion(), pb);
  if (problem.parameters().transport != "inviscid")
    s.coupled = std::make_shared<DGHyperbolicParabolicOperator3D>(*s.hyperbolic, s.br1);
  return s;
}

inline Eigen::VectorXd blending(const System& s, const Field3D& u, const StaticLocalMesh3D& local,
    const MPIInterfaceExchangeCache3D& exchange) {
  if (!s.hg) return Eigen::VectorXd::Zero(u.numElements());
  if (s.hg->mode() == HybridVolumeMode3D::kFullFiniteVolume) return Eigen::VectorXd::Ones(u.numElements());
  return s.hg->indicator().computeAlphaWithMPIInterfaceFaces(s.hyperbolic->reference(), local.mesh(),
      s.hyperbolic->equation(), u, local, exchange);
}

constexpr int kPlotVariables = 22;
inline constexpr std::array<const char*, kPlotVariables> plotNames{{
    "density", "velocity_x", "velocity_y", "velocity_z", "pressure_theta", "temperature",
    "Y_He", "X_He", "theta", "rho_air", "rho_helium", "pressure_eos", "closure_relative", "alpha",
    "vorticity_x", "vorticity_y", "vorticity_z", "vorticity_magnitude", "density_gradient_magnitude",
    "mu", "kappa", "D_He"}};

inline Eigen::Matrix<double, kPlotVariables, 1> plotValues(const Problem& problem, const Eigen::VectorXd& q,
    const Eigen::VectorXd& dx, const Eigen::VectorXd& dy, const Eigen::VectorXd& dz, double alpha) {
  const auto& eq = problem.equation(); const auto velocity = eq.velocity(q);
  const Eigen::Vector3d omega(dy(3) - dz(2), dz(1) - dx(3), dx(2) - dy(1));
  const auto properties = problem.diffusion()->transportProperties(problem.diffusion()->gradientVariables(q));
  const double p = eq.pressure(q);
  Eigen::Matrix<double, kPlotVariables, 1> v;
  v << eq.density(q), velocity, p, eq.temperature(q), eq.massFractions(q)(1), problem.moleFraction(q),
      eq.theta(q), q(4), q(5), eq.equationOfStatePressure(q), eq.pressureClosureMismatch(q) / p, alpha,
      omega, omega.norm(), Eigen::Vector3d(dx(0), dy(0), dz(0)).norm(),
      properties.dynamicViscosity, properties.thermalConductivity, properties.speciesDiffusivities(1);
  return v;
}

struct TemperaturePeak {
  int globalElement = -1, node = -1;
  Eigen::Vector3d coordinate = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  double density = 0, pressure = 0, heliumMassFraction = 0;
  double alpha = 0, rhsTemperatureRate = 0;
};

struct Diagnostics {
  Budget integral = Budget::Zero(), rate = Budget::Zero(), outward = Budget::Zero();
  Budget balance = Budget::Zero(), relativeBalance = Budget::Zero();
  Eigen::Matrix<double, kPlotVariables, 1> minimum = Eigen::Matrix<double, kPlotVariables, 1>::Constant(
      std::numeric_limits<double>::infinity());
  Eigen::Matrix<double, kPlotVariables, 1> maximum = -minimum;
  Eigen::Vector3d heliumCenter = Eigen::Vector3d::Zero();
  Eigen::Vector3d bubbleMinimum = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
  Eigen::Vector3d bubbleMaximum = -bubbleMinimum;
  double volume = 0, speciesVolume = 0, closureLinf = 0, closureRms = 0;
  double alphaMean = 0, activeFraction = 0, maxSpeed = 0, fallbackCount = 0;
  bool hasBubbleContour = false;
  TemperaturePeak temperaturePeak;
};

inline Diagnostics analyze(const Problem& problem, const System& system, const Field3D& u, double time,
    const ParabolicGradient3D& gradient, const Eigen::VectorXd& alpha,
    const StaticLocalMesh3D& local, const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm = exchange.communicator(); const auto& h = *system.hyperbolic;
  const auto& br1 = *system.br1; const auto& ref = h.reference(); const auto& mesh = local.mesh();
  const auto& eq = problem.equation(); const auto& p = problem.parameters();
  const auto rhs = system.coupled ? system.coupled->computeRHSWithMPIInterfaceFaces(u, time, local, exchange) :
      h.computeHyperbolicRHSWithMPIInterfaceFaces(u, time, local, exchange);
  Diagnostics d; double contourNodes = 0;
  int hotElement = -1, hotNode = -1;
  mpiCollectiveTry(comm, "shock/bubble diagnostics", [&] {
    for (int e = 0; e < u.numElements(); ++e) {
      d.alphaMean += alpha(e); d.activeFraction += alpha(e) > 0;
      for (int q = 0; q < ref.numNodes(); ++q) {
        const auto state = stateAt(u, q, e);
        const auto values = plotValues(problem, state, stateAt(gradient.dWdx(), q, e),
            stateAt(gradient.dWdy(), q, e), stateAt(gradient.dWdz(), q, e), alpha(e));
        const double w = ref.weights()(q) * mesh.jacobians()(q, e);
        const Eigen::Vector3d x(mesh.x()(q, e), mesh.y()(q, e), mesh.z()(q, e));
        if (values(5) > d.maximum(5) ||
            (values(5) == d.maximum(5) &&
             local.globalElement(e) < local.globalElement(hotElement))) {
          hotElement = e;
          hotNode = q;
        }
        d.minimum = d.minimum.cwiseMin(values); d.maximum = d.maximum.cwiseMax(values);
        d.integral += w * state.head<6>(); d.rate += w * stateAt(rhs, q, e).head<6>();
        d.volume += w; d.speciesVolume += w * values(7); d.heliumCenter += w * state(5) * x;
        d.closureLinf = std::max(d.closureLinf, std::abs(values(12)));
        d.closureRms += w * values(12) * values(12);
        d.maxSpeed = std::max(d.maxSpeed, values.segment<3>(1).norm());
        if (values(7) >= .5) {
          ++contourNodes; d.bubbleMinimum = d.bubbleMinimum.cwiseMin(x); d.bubbleMaximum = d.bubbleMaximum.cwiseMax(x);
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
        const auto adv = h.hyperbolicBoundary().numericalFlux(eq, h.numericalFlux(), hf, stateAt(u, q, e), time);
        Eigen::VectorXd visc = Eigen::VectorXd::Zero(7);
        if (system.coupled) {
          ParabolicFaceGeometry3D pf; pf.boundaryName = hf.boundaryName; pf.element = e;
          pf.localFace = face.localFace; pf.localNode = a; pf.coordinate = hf.coordinate;
          pf.outwardNormal = hf.outwardNormal; pf.surfaceJacobian = hf.surfaceJacobian;
          visc = br1.parabolicBoundary().normalViscousFluxWithState(br1.diffusion(), pf, stateAt(u, q, e),
              stateAt(w, q, e), stateAt(gradient.dWdx(), q, e), stateAt(gradient.dWdy(), q, e),
              stateAt(gradient.dWdz(), q, e), time);
        }
        d.outward += ref.faceWeights()(a) * hf.surfaceJacobian * (adv - visc).head<6>();
      }
    }
  });
  d.volume = mpiAllReduceSum(d.volume, comm); d.speciesVolume = mpiAllReduceSum(d.speciesVolume, comm);
  d.closureLinf = mpiAllReduceMax(d.closureLinf, comm);
  d.closureRms = std::sqrt(mpiAllReduceSum(d.closureRms, comm) / d.volume);
  for (int v = 0; v < 6; ++v) {
    d.integral(v) = mpiAllReduceSum(d.integral(v), comm);
    d.rate(v) = mpiAllReduceSum(d.rate(v), comm); d.outward(v) = mpiAllReduceSum(d.outward(v), comm);
  }
  const double localTemperatureMax = d.maximum(5);
  for (int v = 0; v < kPlotVariables; ++v) {
    d.minimum(v) = mpiAllReduceMin(d.minimum(v), comm); d.maximum(v) = mpiAllReduceMax(d.maximum(v), comm);
  }
  // Resolve ties by global element ID, then by the first node in that element.
  const double localHotId = hotElement >= 0 && localTemperatureMax == d.maximum(5)
      ? local.globalElement(hotElement) : std::numeric_limits<double>::infinity();
  const int hotId = static_cast<int>(mpiAllReduceMin(localHotId, comm));
  const int hotRank = local.partition().ownerOf(hotId);
  Eigen::Matrix<double, 12, 1> peakData;
  mpiCollectiveTry(comm, "shock/bubble temperature peak", [&] {
    if (local.partition().rank() != hotRank) return;
    const auto state = stateAt(u, hotNode, hotElement);
    const auto rate = stateAt(rhs, hotNode, hotElement);
    const auto velocity = eq.velocity(state);
    const auto speciesRate = rate.segment<2>(Equation::kFirstPartialDensityIndex);
    const double rho = eq.density(state);
    const double heatCapacity = state.segment<2>(Equation::kFirstPartialDensityIndex).dot(eq.heatCapacitiesCv());
    // Differentiate T = (rho E - |momentum|^2 / (2 rho)) / sum_i(rho_i cv_i).
    const double internalEnergyRate = rate(Equation::kEnergyIndex) -
        velocity.dot(rate.head<3>()) + 0.5 * velocity.squaredNorm() * speciesRate.sum();
    const double temperatureRate = (internalEnergyRate -
        localTemperatureMax * speciesRate.dot(eq.heatCapacitiesCv())) / heatCapacity;
    peakData << hotNode, mesh.x()(hotNode, hotElement), mesh.y()(hotNode, hotElement),
        mesh.z()(hotNode, hotElement), velocity, rho, eq.pressure(state),
        state(5) / rho, alpha(hotElement), temperatureRate;
    if (!peakData.allFinite()) throw std::runtime_error("Nonfinite temperature peak diagnostics.");
  });
#if DGSEM_USE_MPI
  if (MPI_Bcast(peakData.data(), static_cast<int>(peakData.size()), MPI_DOUBLE, hotRank, comm) != MPI_SUCCESS)
    throw std::runtime_error("Could not broadcast the temperature peak.");
#endif
  d.temperaturePeak = {hotId, static_cast<int>(peakData(0)), peakData.segment<3>(1),
      peakData.segment<3>(4), peakData(7), peakData(8), peakData(9), peakData(10), peakData(11)};
  if (!(d.integral(5) > 0)) throw std::runtime_error("No resolved helium mass; increase mesh or geometric sampling.");
  d.hasBubbleContour = mpiAllReduceSum(contourNodes, comm) > 0;
  for (int v = 0; v < 3; ++v) {
    d.heliumCenter(v) = mpiAllReduceSum(d.heliumCenter(v), comm) / d.integral(5);
    d.bubbleMinimum(v) = mpiAllReduceMin(d.bubbleMinimum(v), comm);
    d.bubbleMaximum(v) = mpiAllReduceMax(d.bubbleMaximum(v), comm);
  }
  if (!d.hasBubbleContour) { d.bubbleMinimum.setZero(); d.bubbleMaximum.setZero(); }
  const double elements = mpiAllReduceSum(double(u.numElements()), comm);
  d.alphaMean = mpiAllReduceSum(d.alphaMean, comm) / elements;
  d.activeFraction = mpiAllReduceSum(d.activeFraction, comm) / elements;
  d.maxSpeed = mpiAllReduceMax(d.maxSpeed, comm);
  for (const auto& f : {system.surfaceFlux, system.fvFlux})
    if (const auto* hllc = dynamic_cast<const PressureEquilibriumHLLCFlux3D*>(f.get())) d.fallbackCount += hllc->fallbackCount();
  d.fallbackCount = mpiAllReduceSum(d.fallbackCount, comm);
  d.balance = d.rate + d.outward;
  const double rho = eq.density(problem.air()), sound = problem.shockSpeed() / p.mach;
  Budget scale; scale << rho * sound, rho * sound, rho * sound, rho * sound * sound, rho, rho;
  scale *= d.volume * sound / (p.maximum.x() - p.minimum.x());
  for (int v = 0; v < 6; ++v)
    d.relativeBalance(v) = d.balance(v) / std::max(scale(v), std::abs(d.rate(v)) + std::abs(d.outward(v)));
  return d;
}

}  // namespace dgsem::examples::planar_shock_bubble
