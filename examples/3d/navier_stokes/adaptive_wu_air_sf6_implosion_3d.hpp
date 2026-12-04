#pragma once
#include "wu_air_sf6_implosion_3d.hpp"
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
inline mechanics::Discretization discretization(const OrthonormalLegendre3D& ref,
    const Mesh3D& roots,std::shared_ptr<const Problem> problem,bool fullFV) {
  auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
  for(const char* name:{"left","bottom","back"}) {
    hb->registerBoundary(name,std::make_shared<PressureEquilibriumSlipWallBoundary3D>());
    pb->registerBoundary(name,std::make_shared<PressureEquilibriumSymmetryParabolicBoundary3D>());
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
inline ShockBubbleInitialGeometry3D initialGeometry(const Parameters& a,int levels) {
  ShockBubbleInitialGeometry3D g;
  const double amplitude=a.perturbation?a.amplitude:0;
  g.bubbleRadiusMinimum=a.radius*(1-amplitude);g.bubbleRadiusMaximum=a.radius*(1+amplitude);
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
    const Parameters& p,int levels,double centerRadius,bool initial,
    std::vector<AMRDecision3D>& decisions) {
  const auto g=initialGeometry(p,levels);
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
class StageBudget final : public DistributedAdaptiveStageHook3D {
 public:
  StageBudget(const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
      const mechanics::SnapshotCache& cache,const HyperbolicBoundaryRegistry3D& boundary,
      const HyperbolicNumericalFlux3D& flux,const Problem& problem)
      :positive_(positive),cache_(cache),boundary_(boundary),flux_(flux),problem_(problem) {}
  void apply(const DistributedAdaptiveDGSpatialOperator3D& h,AdaptiveField3D& u) const override {positive_.apply(h,u);}
  void afterRHS(const DistributedAdaptiveDGSpatialOperator3D& h,const AdaptiveField3D& u,
      double t,const AdaptiveParabolicStatistics3D* stats) const override {
    if(count_>=3)throw std::logic_error("Wu source budget requires SSPRK3 stages");
    boundaryValues_[count_]=mechanics::advectiveBoundaryFlux(h,u,cache_,boundary_,flux_,t);
    if(stats)boundaryValues_[count_]-=stats->boundaryFluxIntegral;
    sourceValues_[count_]=localSourceIntegral(h,u,problem_);++count_;
  }
  State boundary(double dt) const {return combine(boundaryValues_,dt);}
  State source(double dt) const {return combine(sourceValues_,dt);}
 private:
  State combine(const std::array<State,3>& values,double dt) const {
    if(count_!=3)throw std::logic_error("Incomplete Wu SSPRK3 stage budget");
    return dt*(values[0]/6+values[1]/6+(2./3)*values[2]);
  }
  const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive_;
  const mechanics::SnapshotCache& cache_;const HyperbolicBoundaryRegistry3D& boundary_;
  const HyperbolicNumericalFlux3D& flux_;const Problem& problem_;
  mutable std::array<State,3> boundaryValues_,sourceValues_;
  mutable int count_=0;
};
struct AcceptedStep {AdaptiveField3D state;State boundary,source;double dt;int rejected;};
inline AcceptedStep advance(const DistributedAdaptiveRuntime3D& runtime,double time,double dt,
    const DistributedAdaptivePressureEquilibriumPositivityHook3D& positive,
    const mechanics::SnapshotCache& cache,const mechanics::Discretization& setup,
    const Problem& problem,AdaptivePositivityRetryOptions3D retry) {
  const auto& h=runtime.hyperbolic();
  for(int rejected=0;;++rejected) {
    StageBudget hook(positive,cache,*setup.boundary,*setup.flux,problem);
    try {
      auto state=problem.parameters().transport=="inviscid"
          ?DistributedAdaptiveSSPRK3Integrator3D().advance(h,runtime.state(),time,dt,hook)
          :DistributedAdaptiveSSPRK3Integrator3D().advance(*runtime.combined(),runtime.state(),time,dt,hook);
      return {std::move(state),mechanics::globalVector(hook.boundary(dt),h.communicator()),
              mechanics::globalVector(hook.source(dt),h.communicator()),dt,rejected};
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
  adaptiveMPICollectiveTry3D(h.communicator(),"Wu octant diagnostics",[&] {
    for(int e=0;e<h.numElements();++e) {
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
        for(int d=0;d<3;++d)if(std::abs(x(d))<1e-12*problem.parameters().length)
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
  a.symmetryVelocity=mpiAllReduceMax(a.symmetryVelocity,h.communicator());
  a.closureRMS=std::sqrt(mpiAllReduceSum(closure2,h.communicator())/h.domainVolume());
  a.equivalentRadius=std::cbrt(6*mpiAllReduceSum(sf6Volume,h.communicator())/pi);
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
      "radial_velocity","closure_relative","alpha","sponge_sigma"};
}
inline AdaptiveField3D plotField(const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& u,const Problem& p) {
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
    }
  });return f;
}
} // namespace dgsem::examples::wu_sf6
