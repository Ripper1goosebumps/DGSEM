#pragma once

#include "spherical_implosion_mixture_reference.hpp"
#include "dgsem3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_open_boundary_3d.hpp"
#include "../navier_stokes/concentric_bubble_perturbation.hpp"

#include <memory>

namespace dgsem::examples::spherical_implosion {

using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using State = Eigen::Matrix<double, 7, 1>;
using Budget = Eigen::Matrix<double, 6, 1>;

inline State stateAt(const Field3D& u, int q, int e) {
  State value;
  for (int v = 0; v < 7; ++v) value(v) = u.var(v)(q, e);
  return value;
}

class Problem {
 public:
  explicit Problem(std::shared_ptr<const Reference> reference, double halfWidth = .1016, double referenceStart = -1, double coreRadius = .0127,
      BubblePerturbationOptions perturbation={})
      : table_(std::move(reference)), half_(halfWidth),
        start_(referenceStart), core_(coreRadius), physics_(table_->parameters),
        eq_(Eigen::Vector2d(table_->parameters.gamma, table_->parameters.gammaHelium),
            Eigen::Vector2d(table_->parameters.gasConstant, table_->parameters.gasConstantHelium),
            PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact),
        perturbation_(table_->parameters.bubbleRadius,perturbation) {
    table_->parameters.validate();
    if (!std::isfinite(start_) || (start_<0 && start_!=-1) || (start_>=0 && start_>=table_->times.back()) ||
        !std::isfinite(core_) || core_<=0 || core_>=half_) throw std::invalid_argument("Invalid reference start/core radius.");
    if (!std::isfinite(half_) || half_ <= table_->parameters.shockRadius ||
        std::sqrt(3.) * half_ >= table_->parameters.referenceRadius)
      throw std::invalid_argument("Require shock radius < box half-width and reference radius > cube corner radius.");
    if(perturbation.enabled && (parameters().problem!="concentric-bubble" || start_>0))
      throw std::invalid_argument("Interface perturbation is only supported by the bubble case at physical time zero.");
    if(perturbed() && perturbation_.maximumRadiusBound()>=parameters().shockRadius)
      throw std::invalid_argument("Perturbed bubble radius bound overlaps the initial shock; reduce perturbation amplitude/degree.");
  }
  const Parameters& parameters() const { return table_->parameters; }
  const Equation& equation() const { return eq_; }
  const Reference& reference() const { return *table_; }
  double halfWidth() const { return half_; }
  double startTime() const { return std::max(0.,start_); }
  double coreRadius() const { return core_; }
  const MixturePhysics& physics() const { return physics_; }
  bool viscous() const { return parameters().transport!="inviscid"; }
  bool perturbed() const {return perturbation_.active();}
  const SphericalBubblePerturbation& perturbation() const {return perturbation_;}
  double referenceTime(double time) const { return time; } // all callbacks use absolute reference time
  State map(const MixturePrimitive& primitive, const Eigen::Vector3d& x) const {
    const double r=x.norm();const Eigen::Vector3d velocity=r>0?Eigen::Vector3d(primitive(1)*x/r):Eigen::Vector3d::Zero();
    return eq_.primitiveToConservativeWithTheta(velocity.x(),velocity.y(),velocity.z(),primitive(2),
        Eigen::Vector2d(primitive(0)*(1-primitive(3)),primitive(0)*primitive(3)),primitive(4));
  }
  State map(const RadialState& w, const Eigen::Vector3d& x) const {
    MixturePrimitive v;v<<w,parameters().heliumFraction,parameters().mixtureTheta(parameters().heliumFraction);return map(v,x);
  }
  State initial(const Eigen::Vector3d& x) const {
    if(perturbed())return map(x.norm()<perturbation_.radius(x)?physics_.helium():
        x.norm()<parameters().shockRadius?physics_.upstream():physics_.downstream(),x);
    return start_>=0 ? background(x,start_) : map(physics_.initial(x.norm()),x);
  }
  State background(const Eigen::Vector3d& x,double time) const { return map(table_->evaluateMixture(x.norm(),time),x); }
  RadialState radial(const State& q, const Eigen::Vector3d& x) const {
    const double r = x.norm();
    return {eq_.density(q), r > 0 ? eq_.velocity(q).dot(x / r) : 0., eq_.pressure(q)};
  }
  double tangential(const State& q, const Eigen::Vector3d& x) const {
    const double r = x.norm(); const auto u = eq_.velocity(q);
    return r > 0 ? (u - u.dot(x / r) * x / r).norm() : u.norm();
  }
 private:
  std::shared_ptr<const Reference> table_;
  double half_,start_,core_;
  MixturePhysics physics_;
  Equation eq_;
  SphericalBubblePerturbation perturbation_;
};

struct System {
  std::shared_ptr<DGSpatialOperator3D> spatial;
  std::shared_ptr<BR1ParabolicOperator3D> br1;
  std::shared_ptr<DGHyperbolicParabolicOperator3D> coupled;
  std::shared_ptr<VolumeIntegralShockCapturingHG3D> hg;
  std::shared_ptr<PressureEquilibriumHLLCFlux3D> flux;
};
inline System makeSystem(const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local,
    const Problem& problem, bool fullFV = false) {
  System s;
  auto hb = std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb = std::make_shared<ParabolicBoundaryRegistry3D>();
  const auto background = [problem](const Eigen::Vector3d& x, double time) -> Eigen::VectorXd {
    return problem.background(x, time);
  };
  for (const char* name : {"left", "right", "bottom", "top", "back", "front"})
    makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(background).registerBoundary(name, *hb, *pb);
  s.flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto dg = std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  s.hg = std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(1, .001, true),
      dg, s.flux, nullptr, SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      fullFV ? HybridVolumeMode3D::kFullFiniteVolume : HybridVolumeMode3D::kIndicatorBlend);
  auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(s.hg,
      PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  s.spatial = std::make_shared<DGSpatialOperator3D>(ref, local.meshPtr(),
      std::make_shared<Equation>(problem.equation()), s.flux, hb, volume);
  if(problem.viscous()) {
    auto diffusion=std::make_shared<PressureEquilibriumMulticomponentNavierStokesDiffusion3D>(problem.equation(),problem.physics().closure());
    s.br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,diffusion,pb);
    s.coupled=std::make_shared<DGHyperbolicParabolicOperator3D>(*s.spatial,s.br1);
  }
  return s;
}
inline Eigen::VectorXd blending(const System& s, const Field3D& u, const StaticLocalMesh3D& local,
    const MPIInterfaceExchangeCache3D& exchange) {
  if (s.hg->mode() == HybridVolumeMode3D::kFullFiniteVolume) return Eigen::VectorXd::Ones(u.numElements());
  return s.hg->indicator().computeAlphaWithMPIInterfaceFaces(s.spatial->reference(), local.mesh(),
      s.spatial->equation(), u, local, exchange);
}

struct Diagnostics {
  Budget integral = Budget::Zero(), rate = Budget::Zero(), outward = Budget::Zero();
  RadialState rms = RadialState::Zero(), minimum = RadialState::Constant(std::numeric_limits<double>::infinity()),
      maximum = RadialState::Constant(-std::numeric_limits<double>::infinity()); // rho, pressure, T
  double tangentialRms = 0, tangentialMax = 0, closureMax = 0, heliumMax = 0;
  double alphaMean = 0, alphaMax = 0, activeFraction = 0, analysisVolume = 0;
  double yRms=0,thetaRms=0,temperatureRms=0;
  double coreVolume=0,corePressure=0,coreEnergy=0,coreInternal=0,referenceCorePressure=0,referenceCoreEnergy=0;
  double coreNodes=0;
};
inline Diagnostics analyze(const Problem& problem, const System& system, const Field3D& u, double time,
    const Eigen::VectorXd& alpha, const StaticLocalMesh3D& local, const MPIInterfaceExchangeCache3D& exchange) {
  const auto& h = *system.spatial; const auto& ref = h.reference(); const auto& mesh = local.mesh();
  const auto& eq = problem.equation(); const auto comm = exchange.communicator();
  const auto rhs = system.coupled ? system.coupled->computeRHSWithMPIInterfaceFaces(u,time,local,exchange) :
      h.computeHyperbolicRHSWithMPIInterfaceFaces(u,time,local,exchange);
  ParabolicGradient3D gradient; Field3D gradientVariables;
  if(system.br1) {
    gradient=system.br1->computeGradientWithMPIInterfaceFaces(u,time,local,exchange);
    gradientVariables=system.br1->computeGradientVariables(u);
  }
  Diagnostics d;
  mpiCollectiveTry(comm, "spherical diagnostics", [&] {
    for (int e = 0; e < u.numElements(); ++e) {
      d.alphaMean += alpha(e); d.alphaMax = std::max(d.alphaMax, alpha(e)); d.activeFraction += alpha(e) > 0;
      for (int q = 0; q < ref.numNodes(); ++q) {
        const auto state = stateAt(u, q, e);
        const Eigen::Vector3d x(mesh.x()(q, e), mesh.y()(q, e), mesh.z()(q, e));
        const double w = ref.weights()(q) * mesh.jacobians()(q, e);
        const RadialState extrema(eq.density(state), eq.pressure(state), eq.temperature(state));
        d.minimum = d.minimum.cwiseMin(extrema); d.maximum = d.maximum.cwiseMax(extrema);
        d.integral += w * state.head<6>(); d.rate += w * stateAt(rhs, q, e).head<6>();
        d.heliumMax = std::max(d.heliumMax, std::abs(state(5)));
        d.closureMax = std::max(d.closureMax, std::abs(eq.pressureClosureMismatch(state) / extrema(1)));
        if (x.norm() <= problem.halfWidth()) {
          const auto reference=problem.reference().evaluateMixture(x.norm(),time);
          const RadialState error=problem.radial(state,x)-reference.head<3>();
          d.yRms+=w*std::pow(state(5)/extrema(0)-reference(3),2);
          d.thetaRms+=w*std::pow(eq.theta(state)-reference(4),2);
          d.temperatureRms+=w*std::pow(extrema(2)-mixtureTemperature(problem.parameters(),reference),2);
          if(x.norm()<=problem.coreRadius()) {
            d.coreVolume+=w;d.coreNodes+=1;d.corePressure+=w*extrema(1);d.coreEnergy+=w*state(3);d.coreInternal+=w*eq.internalEnergyDensity(state);
            d.referenceCorePressure+=w*reference(2);
            d.referenceCoreEnergy+=w*(reference(2)*reference(4)+.5*reference(0)*reference(1)*reference(1));
          }
          const double ut = problem.tangential(state, x);
          d.rms += w * error.array().square().matrix(); d.analysisVolume += w;
          d.tangentialRms += w * ut * ut; d.tangentialMax = std::max(d.tangentialMax, ut);
        }
      }
    }
    for (const auto& face : h.meshCache().boundaryFaces) {
      if (face.boundaryName.rfind("mpi_", 0) == 0) continue;
      for (int a = 0; a < ref.numFaceNodes(); ++a) {
        const int e = face.element, q = ref.faceNodeIndices()(face.localFace, a);
        const int row = face.localFace * ref.numFaceNodes() + a;
        HyperbolicFaceGeometry3D geometry;
        geometry.boundaryName = face.boundaryName; geometry.element = e; geometry.localFace = face.localFace; geometry.localNode = a;
        geometry.coordinate = {mesh.faceNodeX()(row, e), mesh.faceNodeY()(row, e), mesh.faceNodeZ()(row, e)};
        geometry.outwardNormal = {mesh.faceNormalsX()(row, e), mesh.faceNormalsY()(row, e), mesh.faceNormalsZ()(row, e)};
        geometry.surfaceJacobian = mesh.faceJacobians()(row, e);
        const Eigen::VectorXd flux = h.hyperbolicBoundary().numericalFlux(eq, h.numericalFlux(), geometry, stateAt(u, q, e), time);
        Eigen::VectorXd totalFlux=flux;
        if(system.br1) {
          ParabolicFaceGeometry3D pf;pf.boundaryName=geometry.boundaryName;pf.element=e;pf.localFace=face.localFace;pf.localNode=a;
          pf.coordinate=geometry.coordinate;pf.outwardNormal=geometry.outwardNormal;pf.surfaceJacobian=geometry.surfaceJacobian;
          const auto nodeVector=[&](const Field3D& f) {Eigen::VectorXd v(f.numVars());for(int i=0;i<f.numVars();++i)v(i)=f.var(i)(q,e);return v;};
          totalFlux-=system.br1->parabolicBoundary().normalViscousFluxWithState(system.br1->diffusion(),pf,stateAt(u,q,e),
            nodeVector(gradientVariables),nodeVector(gradient.dWdx()),nodeVector(gradient.dWdy()),nodeVector(gradient.dWdz()),time);
        }
        d.outward+=ref.faceWeights()(a)*geometry.surfaceJacobian*totalFlux.head<6>();
      }
    }
  });
  for (int v = 0; v < 6; ++v) {
    d.integral(v) = mpiAllReduceSum(d.integral(v), comm); d.rate(v) = mpiAllReduceSum(d.rate(v), comm);
    d.outward(v) = mpiAllReduceSum(d.outward(v), comm);
  }
  d.analysisVolume=mpiAllReduceSum(d.analysisVolume,comm);
  d.yRms=std::sqrt(mpiAllReduceSum(d.yRms,comm)/d.analysisVolume);
  d.thetaRms=std::sqrt(mpiAllReduceSum(d.thetaRms,comm)/d.analysisVolume);
  d.temperatureRms=std::sqrt(mpiAllReduceSum(d.temperatureRms,comm)/d.analysisVolume);
  for(auto* v:{&d.coreVolume,&d.coreNodes,&d.corePressure,&d.coreEnergy,&d.coreInternal,&d.referenceCorePressure,&d.referenceCoreEnergy})*v=mpiAllReduceSum(*v,comm);
  if(d.coreVolume>0){d.corePressure/=d.coreVolume;d.referenceCorePressure/=d.coreVolume;}
  for (int v = 0; v < 3; ++v) {
    d.rms(v) = std::sqrt(mpiAllReduceSum(d.rms(v), comm) / d.analysisVolume);
    d.minimum(v) = mpiAllReduceMin(d.minimum(v), comm); d.maximum(v) = mpiAllReduceMax(d.maximum(v), comm);
  }
  d.tangentialRms = std::sqrt(mpiAllReduceSum(d.tangentialRms, comm) / d.analysisVolume);
  d.tangentialMax = mpiAllReduceMax(d.tangentialMax, comm); d.closureMax = mpiAllReduceMax(d.closureMax, comm);
  d.heliumMax = mpiAllReduceMax(d.heliumMax, comm); d.alphaMax = mpiAllReduceMax(d.alphaMax, comm);
  const double elements = mpiAllReduceSum(u.numElements(), comm);
  d.alphaMean = mpiAllReduceSum(d.alphaMean, comm) / elements; d.activeFraction = mpiAllReduceSum(d.activeFraction, comm) / elements;
  return d;
}

// Half-open positive-side trace ownership is deterministic at element/MPI faces.
inline int pointElement(double half, int elements, const Eigen::Vector3d& x, Eigen::Vector3d& logical) {
  std::array<int, 3> cell{};
  for (int d = 0; d < 3; ++d) {
    double s = (x(d) + half) / (2 * half) * elements;
    const double tolerance = 64 * std::numeric_limits<double>::epsilon() * std::max(1, elements);
    if (std::abs(s - std::round(s)) <= tolerance) s = std::round(s);
    if (s < 0 || s > elements) throw std::invalid_argument("Ray point outside cube.");
    cell[d] = std::min(elements - 1, static_cast<int>(std::floor(s)));
    logical(d) = 2 * (s - cell[d]) - 1;
  }
  return cell[0] + elements * (cell[1] + elements * cell[2]);
}
inline State interpolate(const Field3D& u, const OrthonormalLegendre3D& ref, int e, const Eigen::Vector3d& logical) {
  const int n = ref.numNodes1D(); std::array<int, 3> low{}; Eigen::Vector3d fraction;
  for (int d = 0; d < 3; ++d) {
    const double* begin = ref.nodes1D().data();
    low[d] = std::clamp(static_cast<int>(std::upper_bound(begin, begin + n, logical(d)) - begin) - 1, 0, n - 2);
    fraction(d) = std::clamp((logical(d) - begin[low[d]]) / (begin[low[d] + 1] - begin[low[d]]), 0., 1.);
  }
  State result = State::Zero();
  for (int k = 0; k < 2; ++k) for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
    const int q = low[0] + i + n * (low[1] + j + n * (low[2] + k));
    const double w = (i ? fraction(0) : 1 - fraction(0)) * (j ? fraction(1) : 1 - fraction(1)) * (k ? fraction(2) : 1 - fraction(2));
    result += w * stateAt(u, q, e);
  }
  return result;
}
inline const std::vector<Eigen::Vector3d>& directions() {
  static const std::vector<Eigen::Vector3d> result = [] {
    std::vector<Eigen::Vector3d> v{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1},
        {1,1,0},{1,-1,0},{-1,1,0},{-1,-1,0},{1,0,1},{1,0,-1},{-1,0,1},{-1,0,-1},
        {0,1,1},{0,1,-1},{0,-1,1},{0,-1,-1},
        {1,1,1},{1,1,-1},{1,-1,1},{-1,1,1},{1,-1,-1},{-1,1,-1},{-1,-1,1},{-1,-1,-1}};
    for (auto& direction : v) direction.normalize();
    return v;
  }();
  return result;
}
struct Rays {
  std::vector<double> radii, shockRadii;
  std::vector<Eigen::Matrix<double,6,1>> mixtureProfiles; // rho,ur,p,T,Y_He,theta
  double inwardMean=0,outwardMean=0;
  std::vector<RadialState> profiles; // direction-major, populated on every rank
  double mean = 0, minimum = 0, maximum = 0;
};
inline Rays sampleRays(const Problem& problem, const Field3D& u, const OrthonormalLegendre3D& ref,
    const StaticLocalMesh3D& local, int elements, int points, const MPIEnvironment& mpi) {
  Rays rays; rays.radii.resize(points); rays.shockRadii.resize(directions().size());
  const int count = points * static_cast<int>(directions().size());
  Eigen::Matrix<double, 7, Eigen::Dynamic> send, received;
  mpiCollectiveTry(mpi.communicator(), "sample implosion rays", [&] {
    send = Eigen::MatrixXd::Zero(7, count); received.resize(7, count);
    for (int i = 0; i < points; ++i) rays.radii[i] = problem.halfWidth() * i / (points - 1);
    for (int d = 0; d < static_cast<int>(directions().size()); ++d) for (int i = 0; i < points; ++i) {
      const Eigen::Vector3d x = rays.radii[i] * directions()[d]; Eigen::Vector3d logical;
      const int g = pointElement(problem.halfWidth(), elements, x, logical);
      if (!local.partition().ownsGlobalElement(g)) continue;
      const State q = interpolate(u, ref, local.localElement(g), logical);
      send.col(d*points+i).head<3>()=problem.radial(q,x);
      send(3,d*points+i)=problem.equation().temperature(q);send(4,d*points+i)=q(5)/problem.equation().density(q);
      send(5,d*points+i)=problem.equation().theta(q);send(6,d*points+i)=1;
    }
  });
#if DGSEM_USE_MPI
  if (MPI_Allreduce(send.data(), received.data(), static_cast<int>(send.size()), MPI_DOUBLE, MPI_SUM, mpi.communicator()) != MPI_SUCCESS)
    throw std::runtime_error("Implosion ray reduction failed.");
#else
  received = std::move(send);
#endif
  rays.profiles.reserve(count);
  for (int d = 0; d < static_cast<int>(directions().size()); ++d) {
    std::vector<RadialState> values; values.reserve(points);
    for (int i = 0; i < points; ++i) {
      if (received(6, d * points + i) != 1 || !received.col(d * points + i).allFinite())
        throw std::runtime_error("Missing/duplicate/nonfinite ray point.");
      values.emplace_back(received.col(d * points + i).head<3>());
      rays.profiles.push_back(values.back());rays.mixtureProfiles.emplace_back(received.col(d*points+i).head<6>());
    }
    const auto fronts=frontRadii(rays.radii,values,problem.parameters().shockRadius,
      problem.parameters().mixtureGamma(problem.parameters().heliumFraction),
      std::max(2,int(std::ceil((2*problem.halfWidth()/elements/ref.numNodes1D())/(rays.radii[1]-rays.radii[0])))));
    rays.inwardMean+=fronts.inward/directions().size();rays.outwardMean+=fronts.outward/directions().size();
    rays.shockRadii[d] = shockRadius(rays.radii, values, problem.parameters().shockRadius);
    rays.mean += rays.shockRadii[d] / directions().size();
  }
  rays.minimum = *std::min_element(rays.shockRadii.begin(), rays.shockRadii.end());
  rays.maximum = *std::max_element(rays.shockRadii.begin(), rays.shockRadii.end());
  return rays;
}

} // namespace dgsem::examples::spherical_implosion
