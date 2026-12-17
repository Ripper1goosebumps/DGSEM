#pragma once
#include "wu_air_sf6_implosion_3d.hpp"
#include "wu_center_assignment_3d.hpp"
#include "adaptive_shock_bubble_common_3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_open_boundary_3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_parabolic_boundary_3d.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>

namespace dgsem::examples::wu_sf6 {
namespace mechanics = dgsem::examples::adaptive_shock_bubble;
inline std::string decimal(double value) {
  std::ostringstream s;s<<std::fixed<<std::setprecision(17)<<value;
  auto text=s.str();while(text.size()>1 && text.back()=='0')text.pop_back();
  if(text.back()=='.')text.push_back('0');return text;
}
inline std::string perturbationDescription(const Problem& problem) {
  const auto& p=problem.parameters();const auto* smooth=problem.smoothPerturbation();
  const auto reference=smooth?smooth->reference():WuMirrorPerturbation3D::referenceMoments(p.wavenumber);
  const bool active=p.problem=="implosion" && p.perturbation && p.amplitude>0;
  const double rms=p.radius*p.amplitude*std::sqrt(reference.variance());
  std::ostringstream s;s<<std::setprecision(12)
    <<"Perturbation : form="<<p.perturbationForm<<", active="<<active<<", bandlimit="<<(smooth?smooth->degree():0)
    <<"; reference RMS="<<rms<<" m, selected RMS="<<(active?rms:0.)<<" m\n";
  if(smooth)s<<"Spectral fit : retained variance="<<smooth->retainedFraction()<<", reference/selected peak ell="
    <<smooth->peakDegree()<<'/'<<smooth->peakDegree()<<", RMS scale="<<smooth->matchingScale()
    <<"; centered RMS and sharp-interface volume matched, diffuse species mass separately audited\n";
  else s<<"Spectral fit : "<<(active?"original positive-octant egg-carton, absolute-coordinate mirror; normal slope need not be smooth":"inactive sphere")<<"\n";
  return s.str();
}
inline void writePerturbationAudit(const std::filesystem::path& directory,const Problem& problem,
    const OrthonormalLegendre3D& ref,const std::array<double,3>& spacing) {
  const auto& p=problem.parameters();const auto* smooth=problem.smoothPerturbation();
  const auto reference=smooth?smooth->reference():WuMirrorPerturbation3D::referenceMoments(p.wavenumber);
  const bool active=p.problem=="implosion" && p.perturbation && p.amplitude>0;
  const double a=active?p.amplitude:0,volume=4*pi/3*p.radius*p.radius*p.radius;
  const double mean=active?(smooth?smooth->meanRadiusRatio():1+a*reference.mean):1;
  const auto bounds=active?problem.interfaceRadiusBounds():std::array<double,2>{{p.radius,p.radius}};
  std::ofstream out(directory/"interface_perturbation_audit.csv");
  out<<"form,enabled,wavenumber,bandlimit,reference_rms_m,selected_rms_m,reference_mean_radius_m,selected_mean_radius_m,reference_volume_m3,selected_volume_m3,retained_variance_fraction,reference_peak_ell,selected_peak_ell,sampled_radius_min_m,sampled_radius_max_m,radius_lower_bound_m,radius_upper_bound_m\n"
    <<std::setprecision(17)<<p.perturbationForm<<','<<active<<','<<p.wavenumber<<','<<(smooth?smooth->degree():0)
    <<','<<p.radius*p.amplitude*std::sqrt(reference.variance())<<','<<p.radius*a*std::sqrt(reference.variance())
    <<','<<p.radius*(1+p.amplitude*reference.mean)<<','<<p.radius*mean
    <<','<<volume*reference.volume(p.amplitude)<<','<<volume*(active?(smooth?smooth->volumeRatio():reference.volume(a)):1.)
    <<','<<(smooth?smooth->retainedFraction():1.)<<','<<(smooth?smooth->peakDegree():-1)<<','<<(smooth?smooth->peakDegree():-1)
    <<','<<(active && smooth?p.radius*smooth->sampledMinimumRadiusRatio():bounds[0])
    <<','<<(active && smooth?p.radius*smooth->sampledMaximumRadiusRatio():bounds[1])
    <<','<<bounds[0]<<','<<bounds[1]<<'\n';
  if(!out)throw std::runtime_error("Cannot write Wu perturbation audit");
  if(smooth) {
    std::ofstream coefficients(directory/"interface_perturbation_coefficients.csv"),spectrum(directory/"interface_perturbation_spectrum.csv");
    coefficients<<"ell,m,radius_ratio_coefficient\n"<<std::setprecision(17);
    spectrum<<"ell,reference_power,selected_power,reference_fraction_of_total,selected_fraction_of_total\n"<<std::setprecision(17);
    const double variance=p.amplitude*p.amplitude*reference.variance();
    for(int l=0;l<=smooth->degree();l+=2) {
      double selected=0;
      for(int m=0;m<=l;m+=2) {const double c=smooth->coefficient(l,m);coefficients<<l<<','<<m<<','<<c<<'\n';if(l)selected+=c*c;}
      const double original=p.amplitude*p.amplitude*smooth->referencePower()[l];
      spectrum<<l<<','<<original<<','<<selected<<','<<original/variance<<','<<selected/variance<<'\n';
    }
    if(!coefficients || !spectrum)throw std::runtime_error("Cannot write Wu perturbation coefficients/spectrum");
  }
  // Exact prescribed geometry sampled independently of the Cartesian DG mesh.
  // The saved partial-density isosurface remains a separate numerical object.
  std::ofstream geometry(directory/"interface_perturbation_geometry.csv");
  geometry<<"theta_index,phi_index,theta,phi,radius,x,y,z\n"<<std::setprecision(17);
  const int intervals=std::max(128,smooth?2*smooth->degree():0);
  for(int i=0;i<=intervals;++i)for(int j=0;j<=intervals;++j) {
    const double theta=pi*i/(2*intervals),phi=pi*j/(2*intervals),s=std::sin(theta);
    const Eigen::Vector3d direction(s*std::cos(phi),s*std::sin(phi),std::cos(theta));
    const double radius=active?problem.radiusAt(direction):p.radius;
    const Eigen::Vector3d x=radius*direction;
    geometry<<i<<','<<j<<','<<theta<<','<<phi<<','<<radius<<','<<x.x()<<','<<x.y()<<','<<x.z()<<'\n';
  }
  if(!geometry)throw std::runtime_error("Cannot write Wu prescribed perturbation geometry");
  std::ofstream mirror(directory/"interface_mirror_compatibility.csv");
  mirror<<"degree,plane,halvings,h,point_x,point_y,point_z,analytic_profile_lgl_dYdn,analytic_dYdn\n"<<std::setprecision(17);
  for(int d=0;d<3;++d) {
    Eigen::Vector3d direction(.57,.43,.68);direction(d)=0;direction.normalize();
    const Eigen::Vector3d point=direction*(active?problem.radiusAt(direction):p.radius);
    double exact=0;
    if(active && !smooth) {
      const double theta=std::acos(point.z()/point.norm()),phi=std::atan2(point.y(),point.x()),k=p.wavenumber;
      if(d==0)exact=p.radius*p.amplitude*k/point.norm()*std::cos(k*theta)*std::sin(k*pi/2*std::sin(theta));
      if(d==2 && p.wavenumber%2)exact=p.radius*p.amplitude*k/point.norm()*std::sin(k*pi/2)*std::cos(k*phi);
      exact/=2*p.interfaceWidth*p.radius;
    }
    for(int j=0;j<4;++j) {
      const double h=std::ldexp(spacing[d],-j);double derivative=0;
      for(int i=0;i<ref.numNodes1D();++i) {
        auto at=point;at(d)=h*(ref.nodes1D()(i)+1)/2;
        const auto q=problem.initial(at);
        derivative+=2/h*ref.differentiationMatrix1D()(0,i)*q(5)/(q(4)+q(5));
      }
      mirror<<ref.degree()<<','<<d<<','<<j<<','<<h<<','<<point.x()<<','<<point.y()<<','<<point.z()<<','<<derivative<<','<<exact<<'\n';
    }
  }
  if(!mirror)throw std::runtime_error("Cannot write Wu analytic-profile mirror compatibility audit");
}
inline mechanics::Discretization discretization(const OrthonormalLegendre3D& ref,
    const Mesh3D& roots,std::shared_ptr<const Problem> problem,bool fullFV) {
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
  for(const char* name:{"left","bottom","back"}) {
    if(problem->fullSphere()) {
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(Eigen::VectorXd(problem->exterior()))
          .registerBoundary(name,*hb,*pb);
    } else {
      hb->registerBoundary(name,std::make_shared<PressureEquilibriumSlipWallBoundary3D>());
      pb->registerBoundary(name,std::make_shared<PressureEquilibriumSymmetryParabolicBoundary3D>());
    }
  }
  for(const char* name:{"right","top","front"})
    makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(Eigen::VectorXd(problem->exterior()))
        .registerBoundary(name,*hb,*pb);
  auto flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto split=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  auto hg=std::make_shared<VolumeIntegralShockCapturingHG3D>(
      HennemannGassnerShockIndicator3D(1,.001,true),split,flux,nullptr,
      SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      fullFV?HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  DistributedAdaptiveDiscretization3D recipe{ref,&roots,std::make_shared<Equation>(problem->equation()),flux};
  recipe.boundary=hb;
  recipe.volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(hg,PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  recipe.source=[problem](const HyperbolicEquation3D&,const Eigen::VectorXd& q,const Eigen::Vector3d& x,double)->Eigen::VectorXd {
    return problem->source(q,x);
  };
  recipe.diffusion=problem->diffusion();recipe.parabolicBoundary=pb;
  return {std::move(recipe),hb,flux,flux};
}
inline AdaptiveField3D sampleInitial(const DistributedAdaptiveDGSpatialOperator3D& h,
    const Problem& p,ShockBubbleInitialSamplingAudit3D* audit=nullptr) {
  return sampleShockBubbleInitial3D(h,
      [&p](const Eigen::Vector3d& x,const auto&)->Eigen::VectorXd{return p.initial(x);},
      [&p](const auto& b)->Eigen::VectorXd{return p.average(b.low,b.high,p.parameters().projectionDepth);},audit);
}
inline ShockBubbleInitialGeometry3D initialGeometry(const Problem& problem,int levels) {
  const auto& a=problem.parameters();
  ShockBubbleInitialGeometry3D g;
  const auto& bounds=problem.interfaceRadiusBounds();
  g.bubbleRadiusMinimum=bounds[0];g.bubbleRadiusMaximum=bounds[1];
  g.interfaceHalfWidth=3*a.interfaceWidth*a.radius;
  g.sphericalShock=true;g.shockRadius=a.radius*a.shockRatio;
  g.shockHalfWidth=3*a.shockWidth*a.radius;
  g.interfaceLevel=g.shockLevel=levels;return g;
}
inline int protectionLevel(const CartesianCellBounds3D& box,const Parameters& p,
    int levels,double centerRadius) {
  int level=0;
  if(centerRadius>0 && box.low.cwiseMax(0.).norm()<centerRadius)level=levels;
  if(p.sponge && box.high.maxCoeff()>p.spongeStart())level=std::max(level,std::min(3,levels));
  return level;
}
// Geometric refinement during evolution never resamples an existing state.
inline void protectDecisions(const DistributedAdaptiveDGSpatialOperator3D& h,
    const Problem& problem,int levels,double centerRadius,bool initial,
    std::vector<AMRDecision3D>& decisions) {
  const auto& p=problem.parameters();const auto g=initialGeometry(problem,levels);
  for(int e=0;e<h.numElements();++e) {
    const auto box=adaptiveCartesianCellBounds3D(h,e);
    int level=protectionLevel(box,p,levels,centerRadius);
    if(initial && p.problem=="implosion")level=std::max(level,g.targetLevel(box));
    const int current=h.layout().cell(e).level();
    if(current<level)decisions[e]=AMRDecision3D::kRefine;
    else if(current<=level && decisions[e]==AMRDecision3D::kCoarsen)decisions[e]=AMRDecision3D::kKeep;
  }
}
inline State localSourceIntegral(const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& u,const Problem& problem) {
  State sum=State::Zero();const auto& g=h.localGeometry().elements();
  for(int e=0;e<h.numElements();++e) {
    const int known=h.localKnownIndex(e);
    for(int q=0;q<h.reference().numNodes();++q)
      sum+=h.reference().weights()(q)*h.ownedJacobians()(q,e)*problem.source(
          mechanics::node(u.values(),q,e),{g.x(q,known),g.y(q,known),g.z(q,known)});
  }
  return sum;
}
inline CenterStepAudit3D assignCenterAndLimit(const DistributedAdaptiveDGSpatialOperator3D& h,
    AdaptiveField3D& u,const CenterAssignment3D& center,
    const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive) {
  CenterStepAudit3D result;
  // RK trial nodes need not be admissible until the stage limiter runs.
  // Supply admissible donors before copying, then limit again because a
  // partial-element assignment changes the element mean. Audit both limiter
  // corrections separately from the assignment itself. Keep OFF unchanged.
  if(center.radius()>0) {
    State before;
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu donor pre-limiter integral",[&]{before=localIntegral(h,u);});
    positive.apply(h,u);
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu donor post-limiter integral",[&]{result.positivity=localIntegral(h,u)-before;});
  }
  const auto audit=center.apply(h,u);
  result.change=audit.change;result.absolute=result.rawAbsolute=audit.absolute;result.calls=1;
  State before;
  adaptiveMPICollectiveTry3D(h.communicator(),"Wu center pre-limiter integral",[&]{before=localIntegral(h,u);});
  positive.apply(h,u);
  adaptiveMPICollectiveTry3D(h.communicator(),"Wu center post-limiter integral",[&]{result.positivity+=localIntegral(h,u)-before;});
  return result;
}
class StageBudget final : public DistributedAdaptiveStageHook3D {
 public:
  StageBudget(const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
      const mechanics::SnapshotCache& cache,const HyperbolicBoundaryRegistry3D& boundary,
      const HyperbolicNumericalFlux3D& flux,const Problem& problem,const CenterAssignment3D* center=nullptr)
      :positive_(positive),cache_(cache),boundary_(boundary),flux_(flux),problem_(problem),center_(center) {}
  void apply(const DistributedAdaptiveDGSpatialOperator3D& h,AdaptiveField3D& u) const override {
    if(!center_){positive_.apply(h,u);return;}
    if(applications_>=4)throw std::logic_error("Wu center budget requires four SSPRK3 hooks");
    assignments_[applications_++]=assignCenterAndLimit(h,u,*center_,positive_);
  }
  void afterRHS(const DistributedAdaptiveDGSpatialOperator3D& h,const AdaptiveField3D& u,
      double t,const AdaptiveParabolicStatistics3D* stats) const override {
    if(count_>=3)throw std::logic_error("Wu source budget requires SSPRK3 stages");
    boundaryValues_[count_]=mechanics::advectiveBoundaryFlux(h,u,cache_,boundary_,flux_,t);
    if(stats)boundaryValues_[count_]-=stats->boundaryFluxIntegral;
    sourceValues_[count_]=localSourceIntegral(h,u,problem_);++count_;
  }
  State boundary(double dt) const {return combine(boundaryValues_,dt);}
  State source(double dt) const {return combine(sourceValues_,dt);}
  CenterStepAudit3D centerAudit() const {
    CenterStepAudit3D result;if(!center_)return result;
    if(applications_!=4)throw std::logic_error("Incomplete Wu SSPRK3 center budget");
    // Base projection propagates with weight 1. The three post-update
    // projections have weights 1/6,2/3,1 (NOT the RHS weights 1/6,1/6,2/3).
    constexpr double weights[4]={1.,1./6,2./3,1.};
    for(int i=0;i<4;++i) {
      result.change+=weights[i]*assignments_[i].change;
      result.absolute+=weights[i]*assignments_[i].absolute;
      result.rawAbsolute+=assignments_[i].rawAbsolute;
      result.positivity+=weights[i]*assignments_[i].positivity;
    }
    result.calls=4;return result;
  }
 private:
  State combine(const std::array<State,3>& values,double dt) const {
    if(count_!=3)throw std::logic_error("Incomplete Wu SSPRK3 stage budget");
    return dt*(values[0]/6+values[1]/6+(2./3)*values[2]);
  }
  const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive_;
  const mechanics::SnapshotCache& cache_;const HyperbolicBoundaryRegistry3D& boundary_;
  const HyperbolicNumericalFlux3D& flux_;const Problem& problem_;
  const CenterAssignment3D* center_;
  mutable std::array<CenterStepAudit3D,4> assignments_;
  mutable int applications_=0;
  mutable std::array<State,3> boundaryValues_,sourceValues_;
  mutable int count_=0;
};
struct AcceptedStep {AdaptiveField3D state;State boundary,source;double dt;int rejected;CenterStepAudit3D center;};
inline AcceptedStep advance(const DistributedAdaptiveRuntime3D& runtime,double time,double dt,
    const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
    const mechanics::SnapshotCache& cache,const mechanics::Discretization& setup,
    const Problem& problem,AdaptivePositivityRetryOptions3D retry,const CenterAssignment3D* center=nullptr) {
  const auto& h=runtime.hyperbolic();
  for(int rejected=0;;++rejected) {
    StageBudget hook(positive,cache,*setup.boundary,*setup.flux,problem,center);
    try {
      auto state=problem.parameters().transport=="inviscid"
          ?DistributedAdaptiveSSPRK3Integrator3D().advance(h,runtime.state(),time,dt,hook)
          :DistributedAdaptiveSSPRK3Integrator3D().advance(*runtime.combined(),runtime.state(),time,dt,hook);
      return {std::move(state),mechanics::globalVector(hook.boundary(dt),h.communicator()),
              mechanics::globalVector(hook.source(dt),h.communicator()),dt,rejected,
              globalCenterAudit(hook.centerAudit(),h.communicator())};
    }catch(const HyperbolicPositivityFailure3D&) {
      if(rejected>=retry.maximumRetries || dt*retry.reductionFactor<retry.minimumDt || time+dt*retry.reductionFactor==time)throw;
      dt*=retry.reductionFactor;
    }
  }
}
struct Analysis {
  State integral;
  // rho,p,T,Y_SF6,closure,u_norm,theta
  Eigen::Matrix<double,7,1> minimum,maximum;
  double hmin=0,hmax=0,closureRMS=0,spongeSF6=0,uniformError=0,symmetryVelocity=0;
  double bufferSF6=0,bufferPressure=0;std::uint64_t bufferLeaves=0;
  double equivalentRadius=0,r01=0,r50=0,r99=0,mixingWidth=0,radialCoverage=0,pressureGradientRadius=0;
  std::uint64_t localMin=0,localMax=0;
  std::vector<double> levels;
  Eigen::MatrixXd shells;
};
inline Analysis analyze(const DistributedAdaptiveDGSpatialOperator3D& h,const AdaptiveField3D& u,
    const Problem& problem,const mechanics::SnapshotCache& cache,int levels,int bins,double radialMaximum) {
  Analysis a;a.integral=h.integral(u);
  a.minimum.setConstant(std::numeric_limits<double>::infinity());a.maximum=-a.minimum;
  a.levels.assign(levels+1,0);a.hmin=std::numeric_limits<double>::infinity();a.hmax=0;
  // Each shell: physical volume,rho,p,T,Y_air,u_r,rho^2,p^2.
  Eigen::VectorXd shells=Eigen::VectorXd::Zero(8*bins);
  double closure2=0,sf6Volume=0;const auto& geom=h.localGeometry().elements();
  const double bufferTolerance=64*std::numeric_limits<double>::epsilon()*problem.parameters().length;
  adaptiveMPICollectiveTry3D(h.communicator(),"Wu flow diagnostics",[&] {
    for(int e=0;e<h.numElements();++e) {
      if(problem.parameters().stretchedBuffer && cache.boxes[e].low.maxCoeff()>=problem.parameters().length-bufferTolerance)++a.bufferLeaves;
      const int known=h.localKnownIndex(e);++a.levels.at(h.layout().cell(e).level());
      a.hmin=std::min(a.hmin,cache.hmin(e));a.hmax=std::max(a.hmax,cache.hmin(e));
      for(int n=0;n<h.reference().numNodes();++n) {
        const State q=mechanics::node(u.values(),n,e);
        const Eigen::Vector3d x(geom.x(n,known),geom.y(n,known),geom.z(n,known));
        const double rho=q(4)+q(5),p=problem.equation().pressure(q),t=problem.temperature(q),y=q(5)/rho;
        const double closure=problem.closureError(q),w=h.reference().weights()(n)*h.ownedJacobians()(n,e);
        const Eigen::Vector3d velocity=q.head<3>()/rho;
        Eigen::Matrix<double,7,1> values;values<<rho,p,t,y,closure,velocity.norm(),q(6);
        a.minimum=a.minimum.cwiseMin(values);a.maximum=a.maximum.cwiseMax(values);
        closure2+=w*closure*closure;
        sf6Volume+=w*q(5)*problem.parameters().gasSF6()/(q(4)*problem.parameters().gasAir()+q(5)*problem.parameters().gasSF6());
        if(problem.sigma(x)>0)a.spongeSF6=std::max(a.spongeSF6,std::abs(y));
        if(problem.parameters().stretchedBuffer && x.maxCoeff()>problem.parameters().length+bufferTolerance) {
          a.bufferSF6=std::max(a.bufferSF6,std::abs(y));
          a.bufferPressure=std::max(a.bufferPressure,std::abs(p/problem.equation().pressure(problem.exterior())-1));
        }
        if(!problem.fullSphere())for(int d=0;d<3;++d)if(std::abs(x(d))<1e-12*problem.parameters().length)
          a.symmetryVelocity=std::max(a.symmetryVelocity,std::abs(velocity(d)));
        for(int v=0;v<7;++v)a.uniformError=std::max(a.uniformError,std::abs(q(v)-problem.exterior()(v))/std::max(1.,std::abs(problem.exterior()(v))));
        const double r=x.norm();
        if(r<radialMaximum) {
          const int bin=std::min(bins-1,int(r/radialMaximum*bins));
          const double ur=r>0?velocity.dot(x/r):0;
          Eigen::Matrix<double,8,1> data;data<<1,rho,p,t,1-y,ur,rho*rho,p*p;
          shells.segment<8>(8*bin)+=w*data;
        }
      }
    }
  });
  for(int v=0;v<7;++v){a.minimum(v)=mpiAllReduceMin(a.minimum(v),h.communicator());a.maximum(v)=mpiAllReduceMax(a.maximum(v),h.communicator());}
  a.hmin=mpiAllReduceMin(a.hmin,h.communicator());a.hmax=mpiAllReduceMax(a.hmax,h.communicator());
  a.spongeSF6=mpiAllReduceMax(a.spongeSF6,h.communicator());a.uniformError=mpiAllReduceMax(a.uniformError,h.communicator());
  a.bufferSF6=mpiAllReduceMax(a.bufferSF6,h.communicator());a.bufferPressure=mpiAllReduceMax(a.bufferPressure,h.communicator());
  a.bufferLeaves=std::uint64_t(mpiAllReduceSum(double(a.bufferLeaves),h.communicator()));
  a.symmetryVelocity=mpiAllReduceMax(a.symmetryVelocity,h.communicator());
  a.closureRMS=std::sqrt(mpiAllReduceSum(closure2,h.communicator())/h.domainVolume());
  a.equivalentRadius=std::cbrt((problem.fullSphere()?.75:6.)*mpiAllReduceSum(sf6Volume,h.communicator())/pi);
  a.localMin=mpiAllReduceMin(std::uint64_t(h.numElements()),h.communicator());
  a.localMax=mpiAllReduceMax(std::uint64_t(h.numElements()),h.communicator());
  a.levels=amr_mpi3d::reduceVector(a.levels,h.communicator());shells=mechanics::globalVector(shells,h.communicator());
  a.shells=Eigen::MatrixXd::Constant(bins,10,std::numeric_limits<double>::quiet_NaN());
  const double dr=radialMaximum/bins;int valid=0;
  for(int b=0;b<bins;++b) {
    a.shells(b,0)=(b+.5)*dr;a.shells(b,1)=shells(8*b);
    if(shells(8*b)<=0)continue;
    ++valid;const auto s=(shells.segment<8>(8*b)/shells(8*b)).eval();
    for(int j=1;j<=5;++j)a.shells(b,j+1)=s(j);
    a.shells(b,7)=1-s(4);
    a.shells(b,8)=std::sqrt(std::max(0.,s(6)-s(1)*s(1)));
    a.shells(b,9)=std::sqrt(std::max(0.,s(7)-s(2)*s(2)));
    a.mixingWidth+=dr*s(4)*(1-s(4));
  }
  a.radialCoverage=double(valid)/bins;
  const auto crossing=[&](double threshold) {
    double r=std::numeric_limits<double>::quiet_NaN();
    for(int b=1;b<bins;++b) {
      const double l=a.shells(b-1,5),u=a.shells(b,5);
      if(std::isfinite(l) && std::isfinite(u) && l<=threshold && u>threshold)
        r=a.shells(b-1,0)+dr*(threshold-l)/(u-l);
    }
    return r;
  };
  a.r01=crossing(.01);a.r50=crossing(.5);a.r99=crossing(.99);
  a.pressureGradientRadius=std::numeric_limits<double>::quiet_NaN();double slope=-1;
  for(int b=1;b<bins;++b)if(std::isfinite(a.shells(b,3)) && std::isfinite(a.shells(b-1,3))) {
    const double value=std::abs(a.shells(b,3)-a.shells(b-1,3))/dr;
    if(value>slope){slope=value;a.pressureGradientRadius=b*dr;}
  }
  return a;
}
inline std::vector<std::string> plotNames() {
  return {"momentum_x","momentum_y","momentum_z","energy","rho_air","rho_SF6","theta",
      "rho","pressure","temperature","Y_air","Y_SF6","velocity_x","velocity_y","velocity_z",
      "radial_velocity","closure_relative","alpha","sponge_sigma","center_assignment_mask","center_donor_distance","outer_buffer_mask"};
}
inline AdaptiveField3D plotField(const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& u,const Problem& p,const CenterAssignment3D* center=nullptr) {
  const auto alpha=h.computeBlendingWeights(u);AdaptiveField3D f(plotNames().size(),h.reference().numNodes(),h.layout());
  const auto& g=h.localGeometry().elements();
  adaptiveMPICollectiveTry3D(h.communicator(),"Wu nodal output",[&] {
    for(int e=0;e<h.numElements();++e)for(int n=0;n<h.reference().numNodes();++n) {
      const State q=mechanics::node(u.values(),n,e);const double rho=q(4)+q(5);
      const int known=h.localKnownIndex(e);const Eigen::Vector3d x(g.x(n,known),g.y(n,known),g.z(n,known)),v=q.head<3>()/rho;
      for(int j=0;j<7;++j)f.var(j)(n,e)=q(j);
      const std::array<double,12> values{{rho,p.equation().pressure(q),p.temperature(q),q(4)/rho,q(5)/rho,
        v(0),v(1),v(2),x.norm()>0?v.dot(x/x.norm()):0,p.closureError(q),alpha(e),p.sigma(x)}};
      for(int j=0;j<12;++j)f.var(j+7)(n,e)=values[j];
      f.var(19)(n,e)=center && x.norm()<center->radius()?1.:0.;
      f.var(20)(n,e)=center?center->distance(e,n):0.;
      f.var(21)(n,e)=p.parameters().stretchedBuffer && x.maxCoeff()>p.parameters().length+
          64*std::numeric_limits<double>::epsilon()*p.parameters().length?1.:0.;
    }
  });return f;
}
} // namespace dgsem::examples::wu_sf6
