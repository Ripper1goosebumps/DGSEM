#include "dgsem/boundaries/3d/pressure_equilibrium_open_boundary_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_navier_stokes_3d.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {
using Equation = PressureEquilibriumMulticomponentEulerEquation3D;
using Model = PressureEquilibriumMulticomponentNavierStokesDiffusion3D;
enum class Kind { kSupIn, kSupOut, kSubIn, kPressureOut, kFarfield, kDirichlet };

void positive(double x) {
  if (!std::isfinite(x) || x<=0)
    throw std::invalid_argument("PE NS open boundary: require a finite positive value.");
}
void valid(const Equation& e, const Eigen::VectorXd& q) {
  const double floor=std::numeric_limits<double>::min();
  if (!e.isAdmissible(q,0,floor,floor))
    throw std::invalid_argument("PE NS open boundary: invalid full state (including theta).");
}
const Equation& equation(const HyperbolicEquation3D& e) {
  const auto* result=dynamic_cast<const Equation*>(&e);
  if (!result) throw std::invalid_argument("PE NS open boundary: pressure-equilibrium equation required.");
  return *result;
}
Eigen::Vector3d normal(const Eigen::Vector3d& n) {
  const double length=n.stableNorm();
  if (!n.allFinite() || !std::isfinite(length) || length<=0)
    throw std::invalid_argument("PE NS open boundary: invalid outward normal.");
  return n/length;
}
void pointTime(const Eigen::Vector3d& x, double t) {
  if (!x.allFinite() || !std::isfinite(t))
    throw std::invalid_argument("PE NS open boundary: nonfinite coordinate/time.");
}
PressureEquilibriumStateFunction3D constant(Eigen::VectorXd q) {
  if (q.size()<6 || !q.allFinite())
    throw std::invalid_argument("PE NS open boundary: invalid constant state.");
  return [q=std::move(q)](const Eigen::Vector3d&,double) { return q; };
}
ScalarOpenBoundaryFunction3D constant(double p) {
  positive(p); return [p](const Eigen::Vector3d&,double) { return p; };
}
double gammaTheta(const Equation& e, const Eigen::VectorXd& q) {
  const double g=1+1/e.theta(q);
  if (!std::isfinite(g) || g<=1)
    throw std::invalid_argument("PE NS open boundary: unresolvable acoustic gamma(theta).");
  return g;
}
// Integral dp/(rho*a) along an isentrope with frozen material labels.
// expm1 avoids cancellation for a small outgoing acoustic perturbation.
struct AcousticData {
  double pressure, speed, theta, exponent;
  AcousticData(const Equation& e, const Eigen::VectorXd& q)
      : pressure(e.pressure(q)),speed(pressureEquilibriumBoundaryAcousticSpeed3D(e,q)),
        theta(e.theta(q)),exponent(1/(2*(theta+1))) {}
  double integral(double p) const {
    return 2*speed*theta*std::expm1(exponent*(std::log(p)-std::log(pressure)));
  }
};
Eigen::VectorXd reconstruct(const Equation& e, const Eigen::VectorXd& material,
    const Eigen::Vector3d& n, double un, double p) {
  positive(p);
  const double rho=e.density(material)*std::exp(
      (std::log(p)-std::log(e.pressure(material)))/gammaTheta(e,material));
  positive(rho);
  Eigen::Vector3d velocity=e.velocity(material);
  velocity+=(un-velocity.dot(n))*n;
  auto result=e.primitiveToConservativeWithTheta(velocity(0),velocity(1),velocity(2),p,
      (rho*e.massFractions(material)).eval(),e.theta(material));
  valid(e,result); return result;
}
Eigen::VectorXd characteristic(const Equation& e, const Eigen::Vector3d& n,
    const Eigen::VectorXd& inner, const Eigen::VectorXd& reference, bool forceInlet=false) {
  if ((inner.array()==reference.array()).all()) return inner;
  const double ui=e.normalVelocity(inner,n),ur=e.normalVelocity(reference,n);
  const AcousticData i(e,inner),r(e,reference);
  const double ai=i.speed,ar=r.speed;
  if (!forceInlet) {
    if (ui>=ai) return inner;
    if (ui<=-ai || ur<=-ar) return reference;
  }
  // Match the outgoing interior and incoming reference acoustic families.
  // Each side has its own theta, entropy and density: using one gamma for
  // both sides would mix unrelated material invariants.
  const double vacuum=ur-ui-2*ai*e.theta(inner)-2*ar*e.theta(reference);
  if (!std::isfinite(vacuum) || vacuum>=0)
    throw std::runtime_error("PE NS characteristic boundary: incompatible/vacuum acoustic data.");
  const auto residual=[&](double p) {
    return i.integral(p)+r.integral(p)+ur-ui;
  };
  double lo=0,hi=std::max(e.pressure(inner),e.pressure(reference));
  for (int k=0; residual(hi)<0; ++k) {
    if (k>=100 || hi>std::numeric_limits<double>::max()/2)
      throw std::runtime_error("PE NS characteristic boundary: failed pressure bracket.");
    hi*=2;
  }
  // Relative pressure tolerance; never create a zero-pressure boundary state.
  for (int k=0;k<120;++k) {
    const double mid=lo+.5*(hi-lo);
    if (mid==lo || mid==hi) break;
    if (residual(mid)>0) hi=mid; else lo=mid;
    if (hi-lo<=8*std::numeric_limits<double>::epsilon()*hi) break;
  }
  const double p=lo+.5*(hi-lo);
  const double un=.5*(ui-i.integral(p)+ur+r.integral(p));
  const auto& material=(forceInlet || un<0) ? reference : inner;
  return reconstruct(e,material,n,un,p);
}

class OpenHyperbolic final : public HyperbolicBoundaryCondition3D {
 public:
  OpenHyperbolic(Kind kind, PressureEquilibriumStateFunction3D state={},
      ScalarOpenBoundaryFunction3D pressure={})
      : kind_(kind),state_(std::move(state)),pressure_(std::move(pressure)) {
    if ((kind_!=Kind::kSupOut && kind_!=Kind::kPressureOut && !state_) ||
        (kind_==Kind::kPressureOut && !pressure_))
      throw std::invalid_argument("PE NS open boundary: empty callback.");
  }
  std::string name() const override {
    switch (kind_) {
      case Kind::kSupIn: return "PENS3DSupersonicInflow";
      case Kind::kSupOut: return "PENS3DSupersonicOutflow";
      case Kind::kSubIn: return "PENS3DSubsonicInflow";
      case Kind::kPressureOut: return "PENS3DPressureOutflow";
      case Kind::kFarfield: return "PENS3DCharacteristicFarfield";
      default: return "PENS3DDirichlet";
    }
  }
  void validateForEquation(const HyperbolicEquation3D& e) const override { equation(e); }
  bool alwaysDirichlet() const {
    return kind_==Kind::kSupIn || kind_==Kind::kSubIn || kind_==Kind::kDirichlet;
  }
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D& generic,
      const HyperbolicFaceGeometry3D& face, const Eigen::VectorXd& inner, double t) const override {
    const auto& e=equation(generic);valid(e,inner);pointTime(face.coordinate,t);
    const auto n=normal(face.outwardNormal);
    const double un=e.normalVelocity(inner,n),a=pressureEquilibriumBoundaryAcousticSpeed3D(e,inner);
    const double tolerance=1e-12*std::max(1.,a);
    if (kind_==Kind::kSupOut) {
      if (un<a*(1-1e-12))
        throw std::invalid_argument("PE NS supersonic outlet requires outward normal Mach >= 1.");
      return inner;
    }
    // No evaluation of unused reference/pressure callbacks at a supersonic exit.
    if ((kind_==Kind::kPressureOut || kind_==Kind::kFarfield) && un>=a) return inner;
    Eigen::VectorXd result;
    if (kind_==Kind::kPressureOut) {
      const auto backflow=[&]() {
        if (!state_)
          throw std::runtime_error("PE NS pressure outlet encountered backflow; supply its reference state.");
        const auto reference=state_(face.coordinate,t);valid(e,reference);
        if (e.normalVelocity(reference,n)>tolerance)
          throw std::invalid_argument("PE NS outlet backflow reference must be inward or tangential.");
        return characteristic(e,n,inner,reference);
      };
      if (un<-tolerance) result=backflow();
      else {
        const double p=pressure_(face.coordinate,t);positive(p);
        const double ub=un-AcousticData(e,inner).integral(p);
        result=ub<-tolerance ? backflow() : reconstruct(e,inner,n,ub,p);
      }
    } else {
      const auto reference=state_(face.coordinate,t);valid(e,reference);
      if (kind_==Kind::kFarfield || kind_==Kind::kSubIn)
        result=characteristic(e,n,inner,reference,kind_==Kind::kSubIn);
      else result=reference;
    }
    const double ub=e.normalVelocity(result,n),ab=pressureEquilibriumBoundaryAcousticSpeed3D(e,result);
    if (kind_==Kind::kSupIn && ub>-ab*(1-1e-12))
      throw std::invalid_argument("PE NS supersonic inlet requires inward normal Mach >= 1.");
    if (kind_==Kind::kSubIn && (ub>1e-12*std::max(1.,ab) || ub<-ab*(1+1e-12)))
      throw std::invalid_argument("PE NS subsonic inlet requires inward normal Mach in [0,1].");
    valid(e,result);return result;
  }
 private:
  Kind kind_;
  PressureEquilibriumStateFunction3D state_;
  ScalarOpenBoundaryFunction3D pressure_;
};

class OpenParabolic final : public ParabolicBoundaryCondition3D {
 public:
  OpenParabolic(std::shared_ptr<OpenHyperbolic> h, ViscousOpenBoundaryTreatment3D treatment)
      : h_(std::move(h)),treatment_(treatment) {
    if (treatment_!=ViscousOpenBoundaryTreatment3D::kExtrapolate &&
        treatment_!=ViscousOpenBoundaryTreatment3D::kZeroNormalGradient)
      throw std::invalid_argument("PE NS open boundary: invalid viscous treatment.");
  }
  std::string name() const override { return h_->name()+"/BR1"; }
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D& d) const override { model(d); }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd&, double) const override {
    throw std::invalid_argument("PE NS open boundary requires boundaryGradientVariablesWithState (independent theta).");
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&, const Eigen::VectorXd&, const Eigen::VectorXd&,
      const Eigen::VectorXd&, const Eigen::VectorXd&, double) const override {
    throw std::invalid_argument("PE NS open boundary requires normalViscousFluxWithState (independent theta).");
  }
  Eigen::VectorXd boundaryGradientVariablesWithState(const CompressibleViscousDiffusionModel3D& d,
      const ParabolicFaceGeometry3D& f, const Eigen::VectorXd& q,
      const Eigen::VectorXd& w, double t) const override {
    const auto selected=select(d,f,q,w,t);
    return selected.first ? model(d).gradientVariables(selected.second) : w;
  }
  Eigen::VectorXd normalViscousFluxWithState(const CompressibleViscousDiffusionModel3D& d,
      const ParabolicFaceGeometry3D& f, const Eigen::VectorXd& q, const Eigen::VectorXd& w,
      const Eigen::VectorXd& wx, const Eigen::VectorXd& wy, const Eigen::VectorXd& wz,
      double t) const override {
    const auto selected=select(d,f,q,w,t);
    for (const auto* g:{&wx,&wy,&wz})
      if (g->size()!=d.numGradientVars() || !g->allFinite())
        throw std::invalid_argument("PE NS open boundary: invalid derivatives.");
    const auto n=normal(f.outwardNormal);
    Eigen::VectorXd x=wx,y=wy,z=wz;
    if (!selected.first && treatment_==ViscousOpenBoundaryTreatment3D::kZeroNormalGradient) {
      // Project velocity, temperature and every independent mass fraction.
      // Optional p's derivative is constitutively inactive; rho stays actual.
      for (int v=1;v<d.numGradientVars();++v) {
        const double dn=n(0)*wx(v)+n(1)*wy(v)+n(2)*wz(v);
        x(v)-=n(0)*dn;y(v)-=n(1)*dn;z(v)-=n(2)*dn;
      }
    }
    // Trixi Dirichlet Divergence convention: retain the INNER constitutive
    // state/work and gradients. Species flux and diffusion enthalpy stay paired.
    return d.normalViscousFlux(w,x,y,z,n);
  }
 private:
  const Model& model(const CompressibleViscousDiffusionModel3D& d) const {
    const auto* m=dynamic_cast<const Model*>(&d);
    if (!m) throw std::invalid_argument("PE NS open boundary requires its pressure-equilibrium BR1 model.");
    return *m;
  }
  std::pair<bool,Eigen::VectorXd> select(const CompressibleViscousDiffusionModel3D& d,
      const ParabolicFaceGeometry3D& f, const Eigen::VectorXd& q,
      const Eigen::VectorXd& w, double t) const {
    const auto& m=model(d);const auto expected=m.gradientVariables(q);
    if (w.size()!=expected.size() || !w.allFinite() ||
        ((w-expected).array().abs()/(1+expected.array().abs())).maxCoeff()>1e-11)
      throw std::invalid_argument("PE NS open boundary: W does not match the supplied RK-stage Q.");
    HyperbolicFaceGeometry3D face;
    face.boundaryName=f.boundaryName;face.coordinate=f.coordinate;face.outwardNormal=normal(f.outwardNormal);
    face.element=f.element;face.localFace=f.localFace;face.localNode=f.localNode;face.surfaceJacobian=f.surfaceJacobian;
    auto boundary=h_->exteriorState(m.eulerEquation(),face,q,t);
    const double tolerance=1e-12*std::max(1.,pressureEquilibriumBoundaryAcousticSpeed3D(m.eulerEquation(),boundary));
    const bool inflow=h_->alwaysDirichlet() || m.eulerEquation().normalVelocity(boundary,face.outwardNormal)<-tolerance;
    return {inflow,std::move(boundary)};
  }
  std::shared_ptr<OpenHyperbolic> h_;
  ViscousOpenBoundaryTreatment3D treatment_;
};

PressureEquilibriumOpenBoundaryPair3D pair(Kind kind, PressureEquilibriumStateFunction3D state={},
    ScalarOpenBoundaryFunction3D pressure={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate) {
  auto h=std::make_shared<OpenHyperbolic>(kind,std::move(state),std::move(pressure));
  return {h,std::make_shared<OpenParabolic>(h,treatment)};
}
}  // namespace

double pressureEquilibriumBoundaryAcousticSpeed3D(const Equation& e, const Eigen::VectorXd& q) {
  valid(e,q);
  const double a=std::sqrt(gammaTheta(e,q)*(e.pressure(q)/e.density(q)));
  positive(a);return a;
}
PressureEquilibriumOpenBoundaryPair3D makeSupersonicInflowPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D s) { return pair(Kind::kSupIn,std::move(s)); }
PressureEquilibriumOpenBoundaryPair3D makeSupersonicInflowPressureEquilibriumNSBoundary3D(Eigen::VectorXd s) { return makeSupersonicInflowPressureEquilibriumNSBoundary3D(constant(std::move(s))); }
PressureEquilibriumOpenBoundaryPair3D makeSupersonicOutflowPressureEquilibriumNSBoundary3D(ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kSupOut,{},{},t); }
PressureEquilibriumOpenBoundaryPair3D makeSubsonicInflowPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D s) { return pair(Kind::kSubIn,std::move(s)); }
PressureEquilibriumOpenBoundaryPair3D makeSubsonicInflowPressureEquilibriumNSBoundary3D(Eigen::VectorXd s) { return makeSubsonicInflowPressureEquilibriumNSBoundary3D(constant(std::move(s))); }
PressureEquilibriumOpenBoundaryPair3D makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D s,ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kFarfield,std::move(s),{},t); }
PressureEquilibriumOpenBoundaryPair3D makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(Eigen::VectorXd s,ViscousOpenBoundaryTreatment3D t) { return makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(constant(std::move(s)),t); }
PressureEquilibriumOpenBoundaryPair3D makePressureOutflowPressureEquilibriumNSBoundary3D(ScalarOpenBoundaryFunction3D p,PressureEquilibriumStateFunction3D s,ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kPressureOut,std::move(s),std::move(p),t); }
PressureEquilibriumOpenBoundaryPair3D makePressureOutflowPressureEquilibriumNSBoundary3D(double p,PressureEquilibriumStateFunction3D s,ViscousOpenBoundaryTreatment3D t) { return makePressureOutflowPressureEquilibriumNSBoundary3D(constant(p),std::move(s),t); }
PressureEquilibriumOpenBoundaryPair3D makeDirichletPressureEquilibriumNSBoundary3D(PressureEquilibriumStateFunction3D s) { return pair(Kind::kDirichlet,std::move(s)); }
PressureEquilibriumOpenBoundaryPair3D makeDirichletPressureEquilibriumNSBoundary3D(Eigen::VectorXd s) { return makeDirichletPressureEquilibriumNSBoundary3D(constant(std::move(s))); }
}  // namespace dgsem
