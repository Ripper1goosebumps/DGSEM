#include "dgsem/boundaries/3d/navier_stokes_open_boundary_3d.hpp"
#include "dgsem/equations/3d/navier_stokes_3d.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dgsem {
namespace {
enum class Kind { kSupIn,kSupOut,kSubIn,kPressureOut,kFarfield,kTotalIn,kDirichlet };
void positive(double value) {
  if (!std::isfinite(value) || value<=0) throw std::invalid_argument("NS3D open boundary: require a finite positive thermodynamic value.");
}
void pointTime(const Eigen::Vector3d& x,double time) {
  if (!x.allFinite() || !std::isfinite(time)) throw std::invalid_argument("NS3D open boundary: invalid coordinate/time.");
}
Eigen::Vector3d normal(const Eigen::Vector3d& n) {
  const double length=n.stableNorm();
  if (!n.allFinite() || !std::isfinite(length) || length<=0) throw std::invalid_argument("NS3D open boundary: invalid outward normal.");
  return n/length;
}
void primitive(const EulerPrimitiveState3D& p) {
  positive(p.density); positive(p.pressure);
  if (!Eigen::Vector3d(p.velocityX,p.velocityY,p.velocityZ).allFinite())
    throw std::invalid_argument("NS3D open boundary: invalid reference velocity.");
}
EulerPrimitiveBoundaryFunction3D constant(EulerPrimitiveState3D p) {
  primitive(p); return [p](const Eigen::Vector3d&,double) { return p; };
}
ScalarOpenBoundaryFunction3D constant(double x) {
  positive(x); return [x](const Eigen::Vector3d&,double) { return x; };
}
const EulerEquation3D& equation(const HyperbolicEquation3D& e) {
  const auto* result=dynamic_cast<const EulerEquation3D*>(&e);
  if (!result) throw std::invalid_argument("NS3D open boundary: EulerEquation3D required.");
  return *result;
}
Eigen::VectorXd conservative(const EulerEquation3D& e,const EulerPrimitiveState3D& p) {
  primitive(p);
  return e.primitiveToConservative(p.density,p.velocityX,p.velocityY,p.velocityZ,p.pressure);
}
// Reuse the existing characteristic invariant construction, selecting entropy
// and tangential velocity by the reconstructed LOCAL flow direction. This
// handles reversal even if the reference velocity points nominally outward.
Eigen::VectorXd characteristic(const EulerEquation3D& e,const HyperbolicFaceGeometry3D& f,
    const Eigen::VectorXd& inner,const EulerPrimitiveState3D& ref,double time) {
  const Eigen::VectorXd base=CharacteristicFarfieldEulerBoundary3D(ref).exteriorState(e,f,inner,time);
  const auto n=normal(f.outwardNormal);
  const auto uRef=conservative(e,ref);
  if (e.normalVelocity(inner,n)>=e.soundSpeed(inner)) return inner;
  if (e.normalVelocity(uRef,n)<=-e.soundSpeed(uRef)) return uRef;
  const double un=e.normalVelocity(base,n),c=e.soundSpeed(base);
  const auto& selected=un<0 ? uRef : inner;
  const double entropy=e.pressure(selected)/std::pow(e.density(selected),e.gamma());
  const double rho=std::pow(c*c/(e.gamma()*entropy),1/(e.gamma()-1));
  Eigen::Vector3d velocity=e.velocity(selected);
  velocity+=(un-velocity.dot(n))*n;
  return e.primitiveToConservative(rho,velocity(0),velocity(1),velocity(2),entropy*std::pow(rho,e.gamma()));
}
class OpenEuler final : public HyperbolicBoundaryCondition3D {
 public:
  OpenEuler(Kind kind,EulerPrimitiveBoundaryFunction3D state={},ScalarOpenBoundaryFunction3D pressure={},
      ScalarOpenBoundaryFunction3D temperature={},DirectionOpenBoundaryFunction3D direction={})
      : kind_(kind),state_(std::move(state)),pressure_(std::move(pressure)),temperature_(std::move(temperature)),direction_(std::move(direction)) {
    if (((kind==Kind::kSupIn || kind==Kind::kSubIn || kind==Kind::kFarfield || kind==Kind::kDirichlet) && !state_) ||
        ((kind==Kind::kPressureOut || kind==Kind::kTotalIn) && !pressure_) ||
        (kind==Kind::kTotalIn && (!temperature_ || !direction_)))
      throw std::invalid_argument("NS3D open boundary: empty callback.");
  }
  std::string name() const override {
    switch (kind_) {
      case Kind::kSupIn: return "NS3DOpenSupersonicInflow";
      case Kind::kSupOut: return "NS3DOpenSupersonicOutflow";
      case Kind::kSubIn: return "NS3DOpenSubsonicInflow";
      case Kind::kPressureOut: return "NS3DOpenPressureOutflow";
      case Kind::kFarfield: return "NS3DOpenCharacteristicFarfield";
      case Kind::kTotalIn: return "NS3DOpenTotalConditionInflow";
      default: return "NS3DOpenDirichletVerification";
    }
  }
  void validateForEquation(const HyperbolicEquation3D& e) const override { (void)equation(e); }
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D& eq,const HyperbolicFaceGeometry3D& face,
      const Eigen::VectorXd& inner,double time) const override {
    const auto& e=equation(eq);
    pointTime(face.coordinate,time);
    const auto n=normal(face.outwardNormal);
    (void)e.conservativeToPrimitive(inner);
    Eigen::VectorXd result;
    if (kind_==Kind::kSupOut) {
      if (e.normalVelocity(inner,n)<e.soundSpeed(inner)*(1-1e-12))
        throw std::invalid_argument("NS3D supersonic outlet requires outward normal Mach >= 1; use pressure outlet or farfield.");
      return inner;
    }
    if (kind_==Kind::kPressureOut) {
      if (e.normalVelocity(inner,n)>=e.soundSpeed(inner)) return inner;
      const double p=pressure_(face.coordinate,time); positive(p);
      result=SubsonicOutflowEulerBoundary3D(p).exteriorState(e,face,inner,time);
      const double tolerance=1e-12*std::max({1.0,e.soundSpeed(inner),e.soundSpeed(result)});
      if (e.normalVelocity(inner,n)<-tolerance || e.normalVelocity(result,n)<-tolerance) {
        if (!state_) throw std::runtime_error("NS3D pressure outlet encountered backflow; supply a backflow reference or use characteristic farfield.");
        const auto pRef=state_(face.coordinate,time);
        const auto uRef=conservative(e,pRef);
        if (e.normalVelocity(uRef,n)>tolerance) throw std::invalid_argument("NS3D outlet backflow reference must not point out of the domain.");
        result=characteristic(e,face,inner,pRef,time);
      }
    } else if (kind_==Kind::kTotalIn) {
      const double p=pressure_(face.coordinate,time),t=temperature_(face.coordinate,time);
      positive(p); positive(t);
      Eigen::Vector3d direction=direction_(face.coordinate,time);
      const double length=direction.stableNorm();
      if (!direction.allFinite() || !std::isfinite(length) || length<=0) throw std::invalid_argument("NS3D open boundary: invalid inlet direction callback.");
      direction/=length;
      result=TotalConditionInflowEulerBoundary3D(p,t,direction,1).exteriorState(e,face,inner,time);
    } else {
      const auto ref=state_(face.coordinate,time);
      const auto uRef=conservative(e,ref);
      if (kind_==Kind::kFarfield) return characteristic(e,face,inner,ref,time);
      if (kind_==Kind::kSupIn || kind_==Kind::kDirichlet) result=uRef;
      else result=SubsonicInflowEulerBoundary3D(ref).exteriorState(e,face,inner,time);
    }
    if (kind_==Kind::kSupIn && e.normalVelocity(result,n)>-e.soundSpeed(result)*(1-1e-12))
      throw std::invalid_argument("NS3D supersonic inlet requires inward normal Mach >= 1.");
    if (kind_==Kind::kSubIn || kind_==Kind::kTotalIn) {
      const double un=e.normalVelocity(result,n),c=e.soundSpeed(result);
      if (un>1e-12*std::max(1.0,c) || un<-c*(1+1e-12))
        throw std::invalid_argument("NS3D subsonic inlet requires inward normal Mach in [0,1]; use farfield for reversal.");
    }
    return result;
  }
  bool alwaysDirichlet() const { return kind_==Kind::kSupIn || kind_==Kind::kSubIn || kind_==Kind::kTotalIn || kind_==Kind::kDirichlet; }
 private:
  Kind kind_;
  EulerPrimitiveBoundaryFunction3D state_;
  ScalarOpenBoundaryFunction3D pressure_,temperature_;
  DirectionOpenBoundaryFunction3D direction_;
};
class OpenViscous final : public ParabolicBoundaryCondition3D {
 public:
  OpenViscous(std::shared_ptr<OpenEuler> h,ViscousOpenBoundaryTreatment3D treatment) : h_(std::move(h)),treatment_(treatment) {
    if (treatment!=ViscousOpenBoundaryTreatment3D::kExtrapolate && treatment!=ViscousOpenBoundaryTreatment3D::kZeroNormalGradient)
      throw std::invalid_argument("NS3D open boundary: unknown viscous treatment.");
  }
  std::string name() const override { return h_->name()+(treatment_==ViscousOpenBoundaryTreatment3D::kExtrapolate ? "/BR1Extrapolate" : "/BR1ZeroNormalGradient"); }
  void validateForDiffusion(const CompressibleViscousDiffusionModel3D& d) const override { (void)model(d); }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D& d,const ParabolicFaceGeometry3D& f,
      const Eigen::VectorXd& inner,double time) const override {
    const auto selection=select(d,f,inner,time);
    return selection.first ? model(d).gradientVariables(selection.second) : inner;
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D& d,const ParabolicFaceGeometry3D& f,
      const Eigen::VectorXd& w,const Eigen::VectorXd& wx,const Eigen::VectorXd& wy,const Eigen::VectorXd& wz,double time) const override {
    const auto selection=select(d,f,w,time);
    if (wx.size()!=5 || wy.size()!=5 || wz.size()!=5 || !wx.allFinite() || !wy.allFinite() || !wz.allFinite())
      throw std::invalid_argument("NS3D open boundary: invalid derivatives.");
    const auto n=normal(f.outwardNormal);
    Eigen::VectorXd x=wx,y=wy,z=wz;
    if (!selection.first && treatment_==ViscousOpenBoundaryTreatment3D::kZeroNormalGradient) {
      for (int v=1; v<5; ++v) {
        const double dn=n(0)*wx(v)+n(1)*wy(v)+n(2)*wz(v);
        x(v)-=n(0)*dn; y(v)-=n(1)*dn; z(v)-=n(2)*dn;
      }
    }
    // Trixi NS Dirichlet Divergence: flux_inner. Do NOT replace w with W*.
    return d.normalViscousFlux(w,x,y,z,n);
  }
 private:
  const CompressibleNavierStokesDiffusion3D& model(const CompressibleViscousDiffusionModel3D& d) const {
    const auto* m=dynamic_cast<const CompressibleNavierStokesDiffusion3D*>(&d);
    if (!m) throw std::invalid_argument("NS3D open boundary requires the primitive-gradient single-component NS model.");
    h_->validateForEquation(m->equation()); return *m;
  }
  std::pair<bool,Eigen::VectorXd> select(const CompressibleViscousDiffusionModel3D& d,const ParabolicFaceGeometry3D& f,
      const Eigen::VectorXd& w,double time) const {
    const auto& m=model(d);
    if (w.size()!=5 || !w.allFinite() || w(0)<=0 || w(4)<=0) throw std::invalid_argument("NS3D open boundary: invalid W=(rho,u,v,w,T).");
    HyperbolicFaceGeometry3D face;
    face.boundaryName=f.boundaryName; face.coordinate=f.coordinate; face.outwardNormal=normal(f.outwardNormal);
    face.element=f.element; face.localFace=f.localFace; face.localNode=f.localNode; face.surfaceJacobian=f.surfaceJacobian;
    const auto u=m.equation().primitiveToConservative(w(0),w(1),w(2),w(3),w(0)*w(4));
    Eigen::VectorXd boundary=h_->exteriorState(m.equation(),face,u,time);
    const double tolerance=1e-12*std::max(1.0,m.equation().soundSpeed(boundary));
    const bool inflow=h_->alwaysDirichlet() || m.equation().normalVelocity(boundary,face.outwardNormal)<-tolerance;
    return {inflow,std::move(boundary)};
  }
  std::shared_ptr<OpenEuler> h_;
  ViscousOpenBoundaryTreatment3D treatment_;
};
NavierStokesOpenBoundaryPair3D pair(Kind kind,EulerPrimitiveBoundaryFunction3D state={},ScalarOpenBoundaryFunction3D pressure={},
    ScalarOpenBoundaryFunction3D temperature={},DirectionOpenBoundaryFunction3D direction={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate) {
  auto h=std::make_shared<OpenEuler>(kind,std::move(state),std::move(pressure),std::move(temperature),std::move(direction));
  return {h,std::make_shared<OpenViscous>(h,treatment)};
}
}  // namespace
void NavierStokesOpenBoundaryPair3D::registerBoundary(const std::string& name,HyperbolicBoundaryRegistry3D& h,ParabolicBoundaryRegistry3D& p) const {
  if (name.empty() || !hyperbolic || !parabolic) throw std::invalid_argument("NS3D open boundary: invalid pair/registration.");
  h.registerBoundary(name,hyperbolic); p.registerBoundary(name,parabolic);
}
NavierStokesOpenBoundaryPair3D makeSupersonicInflowNavierStokesBoundary3D(EulerPrimitiveBoundaryFunction3D s) { return pair(Kind::kSupIn,std::move(s)); }
NavierStokesOpenBoundaryPair3D makeSupersonicInflowNavierStokesBoundary3D(EulerPrimitiveState3D s) { return makeSupersonicInflowNavierStokesBoundary3D(constant(s)); }
NavierStokesOpenBoundaryPair3D makeSupersonicOutflowNavierStokesBoundary3D(ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kSupOut,{},{},{},{},t); }
NavierStokesOpenBoundaryPair3D makeSubsonicInflowNavierStokesBoundary3D(EulerPrimitiveBoundaryFunction3D s) { return pair(Kind::kSubIn,std::move(s)); }
NavierStokesOpenBoundaryPair3D makeSubsonicInflowNavierStokesBoundary3D(EulerPrimitiveState3D s) { return makeSubsonicInflowNavierStokesBoundary3D(constant(s)); }
NavierStokesOpenBoundaryPair3D makePressureOutflowNavierStokesBoundary3D(ScalarOpenBoundaryFunction3D p,EulerPrimitiveBoundaryFunction3D b,ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kPressureOut,std::move(b),std::move(p),{},{},t); }
NavierStokesOpenBoundaryPair3D makePressureOutflowNavierStokesBoundary3D(double p,EulerPrimitiveBoundaryFunction3D b,ViscousOpenBoundaryTreatment3D t) { return makePressureOutflowNavierStokesBoundary3D(constant(p),std::move(b),t); }
NavierStokesOpenBoundaryPair3D makeCharacteristicFarfieldNavierStokesBoundary3D(EulerPrimitiveBoundaryFunction3D s,ViscousOpenBoundaryTreatment3D t) { return pair(Kind::kFarfield,std::move(s),{},{},{},t); }
NavierStokesOpenBoundaryPair3D makeCharacteristicFarfieldNavierStokesBoundary3D(EulerPrimitiveState3D s,ViscousOpenBoundaryTreatment3D t) { return makeCharacteristicFarfieldNavierStokesBoundary3D(constant(s),t); }
NavierStokesOpenBoundaryPair3D makeTotalConditionInflowNavierStokesBoundary3D(ScalarOpenBoundaryFunction3D p,ScalarOpenBoundaryFunction3D t,DirectionOpenBoundaryFunction3D d) { return pair(Kind::kTotalIn,{},std::move(p),std::move(t),std::move(d)); }
NavierStokesOpenBoundaryPair3D makeTotalConditionInflowNavierStokesBoundary3D(double p,double t,Eigen::Vector3d d) {
  if (!d.allFinite() || !std::isfinite(d.stableNorm()) || d.stableNorm()<=0) throw std::invalid_argument("NS3D open boundary: invalid inlet direction.");
  return makeTotalConditionInflowNavierStokesBoundary3D(constant(p),constant(t),[d](const Eigen::Vector3d&,double) { return d; });
}
NavierStokesOpenBoundaryPair3D makeDirichletNavierStokesBoundary3D(EulerPrimitiveBoundaryFunction3D s) { return pair(Kind::kDirichlet,std::move(s)); }
NavierStokesOpenBoundaryPair3D makeDirichletNavierStokesBoundary3D(EulerPrimitiveState3D s) { return makeDirichletNavierStokesBoundary3D(constant(s)); }
}  // namespace dgsem
