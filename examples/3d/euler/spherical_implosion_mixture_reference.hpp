#pragma once

#include "spherical_implosion_reference.hpp"
#include "dgsem/equations/3d/multicomponent_transport_3d.hpp"
#include <functional>
#include <memory>

namespace dgsem::examples::spherical_implosion {

// Same caloric/transport model as PE NS3D. Only constitutive properties are
// shared: all shell fluxes, reconstruction, geometry and RK assembly are independent.
class MixturePhysics {
 public:
  explicit MixturePhysics(Parameters p):p_(std::move(p)) {
    p_.validate();
    cp_ << p_.gasConstant*p_.gamma/(p_.gamma-1),p_.gasConstantHelium*p_.gammaHelium/(p_.gammaHelium-1);
    if(p_.transport=="chapman-enskog") closure_=std::make_shared<BinaryChapmanEnskogTransport3D>(
      std::array<ChapmanEnskogSpeciesTransportData3D,2>{{
        {8314.46261815324/p_.gasConstant,78.6,3.711,.71},
        {8314.46261815324/p_.gasConstantHelium,10.2,2.551,2./3}}});
    else closure_=std::make_shared<ConstantMulticomponentTransport3D>(p_.transport=="inviscid"?0:p_.mu,
      p_.transport=="inviscid"?0:p_.kappa,Eigen::Vector2d::Constant(p_.transport=="inviscid"?0:p_.diffusivity));
  }
  const Parameters& parameters() const{return p_;}
  std::shared_ptr<MulticomponentTransportClosure3D> closure() const{return closure_;}
  const Eigen::Vector2d& cp() const{return cp_;}
  RadialMixtureState conservative(const MixturePrimitive& w) const {
    if(!w.allFinite() || w(0)<=0 || w(2)<=0 || w(3)<0 || w(3)>1 || w(4)<=0)
      throw std::domain_error("Inadmissible radial mixture primitive state.");
    RadialMixtureState q; q << w(0)*w(1),w(2)*w(4)+.5*w(0)*w(1)*w(1),w(0)*(1-w(3)),w(0)*w(3),w(4);return q;
  }
  MixturePrimitive primitive(const RadialMixtureState& q) const {
    const double rho=q(2)+q(3),internal=q(1)-.5*q(0)*q(0)/rho;
    if(!q.allFinite() || q(2)<0 || q(3)<0 || rho<=0 || q(4)<=0 || !std::isfinite(internal) || internal<=0) {
      std::ostringstream message;message<<std::setprecision(17)<<"Inadmissible radial mixture [rho*ur,E,rho_air,rho_He,theta] = ["<<q.transpose()<<"].";
      throw std::domain_error(message.str());
    }
    MixturePrimitive w;w<<rho,q(0)/rho,internal/q(4),q(3)/rho,q(4);return w;
  }
  MixturePrimitive upstream() const {
    const double y=p_.heliumFraction;
    MixturePrimitive w;w<<p_.pressure/(p_.mixtureR(y)*p_.temperature),0,p_.pressure,y,p_.mixtureTheta(y);return w;
  }
  MixturePrimitive helium() const {
    MixturePrimitive w;w<<p_.pressure/(p_.gasConstantHelium*p_.temperature),0,p_.pressure,1,p_.mixtureTheta(1);return w;
  }
  double shockSpeed() const {return -p_.mach*std::sqrt(p_.mixtureGamma(p_.heliumFraction)*p_.mixtureR(p_.heliumFraction)*p_.temperature);}
  MixturePrimitive downstream() const {
    auto w=upstream();const double g=p_.mixtureGamma(w(3)),m2=p_.mach*p_.mach;
    const double compression=(g+1)*m2/((g-1)*m2+2);
    w(0)*=compression;w(1)=shockSpeed()*(1-1/compression);w(2)*=1+2*g*(m2-1)/(g+1);return w;
  }
  MixturePrimitive initial(double r) const {
    if(p_.problem=="concentric-bubble" && r<p_.bubbleRadius)return helium();
    if(p_.problem=="implosion" || p_.problem=="concentric-bubble")return r<p_.shockRadius?upstream():downstream();
    auto w=upstream();
    if(p_.problem=="smooth-mixture") {
      const double f=std::exp(-r*r/(p_.profileLength*p_.profileLength));
      w(3)+=p_.compositionAmplitude*f;
      const double t=p_.temperature*(1+p_.temperatureAmplitude*f);
      w(0)=p_.pressure/(p_.mixtureR(w(3))*t);w(4)=p_.mixtureTheta(w(3));
    }
    return w;
  }
  double acoustic(const MixturePrimitive& w) const {
    return std::sqrt(std::max(p_.mixtureGamma(w(3)),1+1/w(4))*w(2)/w(0));
  }
  MulticomponentTransportProperties3D properties(const MixturePrimitive& w) const {
    return closure_->evaluate(mixtureTemperature(p_,w),w(2),Eigen::Vector2d(1-w(3),w(3)),cp_);
  }
  double diffusivity(const MixturePrimitive& w) const {
    const auto t=properties(w);
    double d=t.speciesDiffusivities.maxCoeff();if(d!=t.speciesDiffusivities.minCoeff())d*=2;
    return std::max({4*t.dynamicViscosity/(3*w(0)),t.thermalConductivity/(w(0)*p_.mixtureCv(w(3))),d});
  }
  RadialMixtureState advectiveFlux(const MixturePrimitive& w) const {
    const auto q=conservative(w);RadialMixtureState f;
    f<<q(0)*w(1)+w(2),(q(1)+w(2))*w(1),q(2)*w(1),q(3)*w(1),0;return f;
  }
  struct Riemann {RadialMixtureState flux;double contact;};
  Riemann riemann(const MixturePrimitive& l,const MixturePrimitive& r) const {
    const auto ql=conservative(l),qr=conservative(r),fl=advectiveFlux(l),fr=advectiveFlux(r);
    const double sl=std::min(l(1)-acoustic(l),r(1)-acoustic(r));
    const double sr=std::max(l(1)+acoustic(l),r(1)+acoustic(r));
    const double denominator=l(0)*(sl-l(1))-r(0)*(sr-r(1));
    const double contact=(r(2)-l(2)+ql(0)*(sl-l(1))-qr(0)*(sr-r(1)))/denominator;
    if(sl>=0)return {fl,l(1)};if(sr<=0)return {fr,r(1)};
    if(std::isfinite(contact) && contact>sl && contact<sr) {
      const bool left=contact>=0;const auto& w=left?l:r;const auto& q=left?ql:qr;
      const double s=left?sl:sr,factor=(s-w(1))/(s-contact),pstar=w(2)+w(0)*(s-w(1))*(contact-w(1));
      RadialMixtureState star=q;star(2)*=factor;star(3)*=factor;star(0)=(star(2)+star(3))*contact;
      star(1)=((s-w(1))*q(1)-w(2)*w(1)+pstar*contact)/(s-contact);
      try {
        if(!(pstar>0))throw std::domain_error("Nonpositive HLLC star pressure.");primitive(star);
        // The equivalent F+s*(U*-U) formula catastrophically cancels near a
        // stationary pure-gas contact and can reverse a trace-species flux at
        // roundoff level. The star advective flux retains upwind species signs.
        RadialMixtureState flux;flux<<star(0)*contact+pstar,(star(1)+pstar)*contact,
          star(2)*contact,star(3)*contact,0;
        return {flux,contact};
      }catch(const std::domain_error&){}
    }
    RadialMixtureState f=(sr*fl-sl*fr+sl*sr*(qr-ql))/(sr-sl);f(4)=0;
    return {f,std::isfinite(contact)?std::clamp(contact,sl,sr):.5*(l(1)+r(1))};
  }
 private:
  Parameters p_;Eigen::Vector2d cp_;std::shared_ptr<MulticomponentTransportClosure3D> closure_;
};

class RadialMixtureSolver {
 public:
  struct RHS {std::vector<RadialMixtureState> values;RadialMixtureState outerFlux;};
  struct Viscous {std::vector<RadialMixtureState> faces;std::vector<double> tangentialStress,conductive,enthalpy;};
  RadialMixtureSolver(Parameters p,int cells,std::function<MixturePrimitive(double)> initializer={})
      :physics_(std::move(p)),initializer_(std::move(initializer)) {
    if(cells<8 || cells>1000000)throw std::invalid_argument("Radial mixture cells must lie in [8,1000000].");
    const auto& a=physics_.parameters();dr_=a.referenceRadius/cells;
    radius_.resize(cells);volume_.resize(cells);area_.resize(cells+1);state_.resize(cells);
    for(int i=0;i<=cells;++i)area_[i]=(i*dr_)*(i*dr_);
    for(int i=0;i<cells;++i) {
      const double l=i*dr_,r=(i+1)*dr_;volume_[i]=(r*r*r-l*l*l)/3;radius_[i]=.25*(std::pow(r,4)-std::pow(l,4))/volume_[i];
      if(!initializer_ && (a.problem=="implosion" || a.problem=="concentric-bubble")) {
        const double f=std::clamp((std::pow(a.shockRadius,3)-l*l*l)/(r*r*r-l*l*l),0.,1.);
        state_[i]=f*physics_.conservative(physics_.upstream())+(1-f)*physics_.conservative(physics_.downstream());
        if(a.problem=="concentric-bubble") {
          const double b=std::clamp((std::pow(a.bubbleRadius,3)-l*l*l)/(r*r*r-l*l*l),0.,1.);
          state_[i]+=b*(physics_.conservative(physics_.helium())-physics_.conservative(physics_.upstream()));
        }
      } else {
        // Four-point Gaussian shell-volume average, also used by analytic tests.
        constexpr double nodes[]={-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526};
        constexpr double weights[]={.3478548451374538,.6521451548625461,.6521451548625461,.3478548451374538};
        state_[i].setZero();
        for(int q=0;q<4;++q) {
          const double x=.5*(l+r)+.5*dr_*nodes[q];
          state_[i]+=(.5*dr_*weights[q]*x*x/volume_[i])*physics_.conservative(initial(x));
        }
      }
      physics_.primitive(state_[i]);
    }
    initialTotals_=totals();
  }
  MixturePrimitive initial(double r) const{return initializer_?initializer_(r):physics_.initial(r);}
  const MixturePhysics& physics()const{return physics_;}
  const std::vector<double>& radii()const{return radius_;}
  const std::vector<double>& volumes()const{return volume_;}
  const std::vector<RadialMixtureState>& states()const{return state_;}
  double time()const{return time_;}long long steps()const{return steps_;}long long rejected()const{return rejected_;}
  const RadialMixtureState& integratedOutwardFlux()const{return outward_;}
  const RadialMixtureState& initialTotals()const{return initialTotals_;}
  RadialMixtureState totals()const {
    RadialMixtureState v=RadialMixtureState::Zero();for(std::size_t i=0;i<state_.size();++i)v+=4*pi*volume_[i]*state_[i];return v;
  }
  std::vector<MixturePrimitive> primitives()const {
    std::vector<MixturePrimitive> v;v.reserve(state_.size());for(const auto& q:state_)v.push_back(physics_.primitive(q));return v;
  }
  Viscous viscousFluxes(const std::vector<RadialMixtureState>& q)const {
    const int n=int(q.size());Viscous v{std::vector<RadialMixtureState>(n+1,RadialMixtureState::Zero()),std::vector<double>(n,0),std::vector<double>(n+1,0),std::vector<double>(n+1,0)};
    if(physics_.parameters().transport=="inviscid")return v;
    std::vector<MixturePrimitive> w;for(const auto& x:q)w.push_back(physics_.primitive(x));
    for(int i=0;i<n;++i) {
      const int l=i==0?0:i-1,r=i+1==n?n-1:i+1;
      const double derivative=(w[r](1)/radius_[r]-w[l](1)/radius_[l])/(radius_[r]*radius_[r]-radius_[l]*radius_[l]);
      const double stress=(8./3)*physics_.properties(w[i]).dynamicViscosity*radius_[i]*radius_[i]*derivative;
      v.tangentialStress[i]=-.5*stress;
    }
    for(int f=1;f<=n;++f) {
      const double r=f*dr_,xl=radius_[f-1],xr=f==n?physics_.parameters().referenceRadius+.5*dr_:radius_[f];
      const auto& l=w[f-1];const MixturePrimitive right=f==n?initial(xr):w[f];
      const double a=(r-xl)/(xr-xl);const MixturePrimitive face=(1-a)*l+a*right;
      // BR1's constitutive variables include the actual caloric temperature.
      // Interpolate that temperature directly; multiplying interpolated
      // p_theta and theta would create a spurious face temperature on an
      // isothermal composition gradient.
      const double t=(1-a)*mixtureTemperature(physics_.parameters(),l)+a*mixtureTemperature(physics_.parameters(),right);
      const auto props=physics_.closure()->evaluate(t,face(2),Eigen::Vector2d(1-face(3),face(3)),physics_.cp());
      const double stress=(8./3)*props.dynamicViscosity*r*r*(right(1)/xr-l(1)/xl)/(xr*xr-xl*xl);
      const double gradT=2*r*(mixtureTemperature(physics_.parameters(),right)-mixtureTemperature(physics_.parameters(),l))/(xr*xr-xl*xl);
      const double gradY=2*r*(right(3)-l(3))/(xr*xr-xl*xl);
      const double jHe=face(0)*((1-face(3))*props.speciesDiffusivities(1)+face(3)*props.speciesDiffusivities(0))*gradY;
      v.conductive[f]=props.thermalConductivity*gradT;v.enthalpy[f]=t*(physics_.cp()(1)-physics_.cp()(0))*jHe;
      v.faces[f]<<stress,face(1)*stress+v.conductive[f]+v.enthalpy[f],-jHe,jHe,0;
    }
    return v;
  }
  RHS rhs(const std::vector<RadialMixtureState>& q,bool hyperbolic=true,bool viscous=true)const {
    const int n=int(q.size());if(n!=int(state_.size()))throw std::invalid_argument("Radial RHS size mismatch.");
    std::vector<MixturePrimitive> w(n+2),slope(n,MixturePrimitive::Zero());
    for(int i=0;i<n;++i)w[i+1]=physics_.primitive(q[i]);
    w[0]=w[1];w[0](1)=-w[1](1);w[n+1]=initial(physics_.parameters().referenceRadius+.5*dr_);
    for(int i=0;i<n;++i) {
      const double xl=i==0?-radius_[0]:radius_[i-1],xr=i==n-1?physics_.parameters().referenceRadius+.5*dr_:radius_[i+1];
      for(int j=0;j<5;++j)slope[i](j)=minmod(1.5*(w[i+1](j)-w[i](j))/(radius_[i]-xl),
        (w[i+2](j)-w[i](j))/(xr-xl),1.5*(w[i+2](j)-w[i+1](j))/(xr-radius_[i]));
      for(double face:{i*dr_,(i+1)*dr_}) {
        try{physics_.conservative(w[i+1]+(face-radius_[i])*slope[i]);}catch(const std::domain_error&){slope[i].setZero();break;}
      }
    }
    Viscous fv=viscous?viscousFluxes(q):Viscous{std::vector<RadialMixtureState>(n+1,RadialMixtureState::Zero()),std::vector<double>(n,0),std::vector<double>(n+1,0),std::vector<double>(n+1,0)};
    std::vector<RadialMixtureState> flux(n+1,RadialMixtureState::Zero());std::vector<double> speed(n+1,0),thetaUpwind(n+1,0);
    for(int f=1;f<=n;++f) {
      if(hyperbolic) {
        const MixturePrimitive l=w[f]+(f*dr_-radius_[f-1])*slope[f-1];
        const MixturePrimitive r=f==n?w[n+1]:MixturePrimitive(w[f+1]+(f*dr_-radius_[f])*slope[f]);
        const auto result=physics_.riemann(l,r);flux[f]=result.flux;speed[f]=result.contact;
        thetaUpwind[f]=result.contact>=0?l(4):r(4);
      }
      flux[f]=(flux[f]-fv.faces[f])*area_[f];
    }
    RHS result{std::vector<RadialMixtureState>(n),flux[n]};
    for(int i=0;i<n;++i) {
      result.values[i]=(flux[i]-flux[i+1])/volume_[i];
      const double pressure=hyperbolic?w[i+1](2):0,pressureSlope=hyperbolic?slope[i](2):0;
      result.values[i](0)+=((pressure-fv.tangentialStress[i])*(area_[i+1]-area_[i])+
        pressureSlope*(2*volume_[i]-radius_[i]*(area_[i+1]-area_[i])))/volume_[i];
      // Advective theta, not spherical conservative transport. Constant theta
      // cancels exactly even when div(u) != 0; there is no parabolic theta term.
      result.values[i](4)=hyperbolic?(area_[i]*speed[i]*(thetaUpwind[i]-q[i](4))-
          area_[i+1]*speed[i+1]*(thetaUpwind[i+1]-q[i](4)))/volume_[i]:0;
      if(!result.values[i].allFinite())throw std::domain_error("Nonfinite radial NS RHS.");
    }
    return result;
  }
  void advanceTo(double target,double cfl=.25,double cflParabolic=.1,int maxSteps=2000000) {
    if(!std::isfinite(target) || target<time_ || !std::isfinite(cfl) || cfl<=0 || cfl>.5 ||
      !std::isfinite(cflParabolic) || cflParabolic<=0 || cflParabolic>.2 || maxSteps<1)
      throw std::invalid_argument("Invalid radial NS target/CFL/step limit.");
    while(time_<target) {
      if(steps_>=maxSteps)throw std::runtime_error("Radial NS maximum steps reached before target.");
      double dt=target-time_;
      for(std::size_t i=0;i<state_.size();++i) {
        const auto w=physics_.primitive(state_[i]);const double h=volume_[i]/(area_[i]+area_[i+1]);
        dt=std::min(dt,cfl*h/(std::abs(w(1))+physics_.acoustic(w)));
        const double nu=physics_.diffusivity(w);if(nu>0)dt=std::min(dt,cflParabolic*h*h/nu);
      }
      const auto old=state_;bool accepted=false;std::string failure;
      for(int attempt=0;attempt<16;++attempt) {
        if(!std::isfinite(dt) || dt<=0 || time_+dt==time_)throw std::runtime_error("Radial NS time step underflow.");
        try {
          const auto first=rhs(old);auto stage=add(old,first.values,dt);
          const auto second=rhs(stage);stage=blend(old,add(stage,second.values,dt),.25);
          const auto third=rhs(stage);auto candidate=blend(old,add(stage,third.values,dt),2./3);
          for(const auto& q:candidate)physics_.primitive(q);
          state_=std::move(candidate);outward_+=4*pi*dt*(first.outerFlux/6+second.outerFlux/6+2*third.outerFlux/3);
          accepted=true;break;
        }catch(const std::domain_error& e){failure=e.what();dt*=.5;++rejected_;}
      }
      if(!accepted)throw std::runtime_error("Radial NS exhausted admissibility retries at time="+decimal(time_)+"; state was not clipped. "+failure);
      time_=dt>=target-time_?target:time_+dt;++steps_;
    }
  }
 private:
  static std::vector<RadialMixtureState> add(const std::vector<RadialMixtureState>& a,const std::vector<RadialMixtureState>& b,double dt) {
    auto v=a;for(std::size_t i=0;i<v.size();++i)v[i]+=dt*b[i];return v;
  }
  static std::vector<RadialMixtureState> blend(const std::vector<RadialMixtureState>& a,const std::vector<RadialMixtureState>& b,double f) {
    auto v=a;for(std::size_t i=0;i<v.size();++i)v[i]=(1-f)*a[i]+f*b[i];return v;
  }
  MixturePhysics physics_;std::function<MixturePrimitive(double)> initializer_;
  double dr_=0,time_=0;long long steps_=0,rejected_=0;
  std::vector<double> radius_,volume_,area_;std::vector<RadialMixtureState> state_;
  RadialMixtureState initialTotals_=RadialMixtureState::Zero(),outward_=RadialMixtureState::Zero();
};

inline MixturePrimitive interpolateMixture(const std::vector<double>& r,const std::vector<MixturePrimitive>& w,double x) {
  if(x<=r.front())return w.front();if(x>=r.back())return w.back();
  const auto j=std::upper_bound(r.begin(),r.end(),x)-r.begin();const double a=(x-r[j-1])/(r[j]-r[j-1]);return (1-a)*w[j-1]+a*w[j];
}
inline std::vector<RadialState> observables(const std::vector<MixturePrimitive>& w) {
  std::vector<RadialState> v;v.reserve(w.size());for(const auto& x:w)v.emplace_back(x.head<3>());return v;
}
struct FrontRadii {double inward=0,outward=0;};
// Direction uses a Rankine--Hugoniot speed proxy and a supersonic upstream
// check, not the sign of dp/dr alone (a converging smooth background also has gradients).
inline FrontRadii frontRadii(const std::vector<double>& r,const std::vector<RadialState>& w,
    double initialRadius,double gamma=1.399,int support=2) {
  FrontRadii v;double in=0,out=0;
  for(std::size_t i=2;i+1<r.size();++i) {
    if(r[i+1]>1.1*initialRadius)break;
    const int l=std::max(0,int(i)-support),h=std::min(int(r.size())-1,int(i)+1+support);
    const double jump=w[h](0)-w[l](0);
    if(std::abs(jump)<1e-7*std::max(w[l](0),w[h](0)) || w[l](1)-w[h](1)<=1e-6)continue;
    const double speed=(w[h](0)*w[h](1)-w[l](0)*w[l](1))/jump;
    const double grad=(w[i+1](2)-w[i](2))/(r[i+1]-r[i]);
    if(grad>in && speed<0 && w[l](1)-speed>1.001*std::sqrt(gamma*w[l](2)/w[l](0))) {
      in=grad;v.inward=.5*(r[i+1]+r[i]);
    }
    if(-grad>out && speed>0 && speed-w[h](1)>1.001*std::sqrt(gamma*w[h](2)/w[h](0))) {
      out=-grad;v.outward=.5*(r[i+1]+r[i]);
    }
  }
  return v;
}

} // namespace dgsem::examples::spherical_implosion
