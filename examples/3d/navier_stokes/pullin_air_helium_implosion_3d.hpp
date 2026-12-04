#pragma once

#include "pullin_chisnell_background.hpp"
#include "pullin_ponchaut_background.hpp"
#include "pullin_spherical_interface.hpp"
#include "dgsem3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_open_boundary_3d.hpp"
#include "dgsem/equations/3d/multicomponent_transport_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include <array>
#include <memory>
#include <string>

namespace dgsem::examples::pullin_implosion {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
using State=Eigen::Matrix<double,7,1>;
using Budget=Eigen::Matrix<double,6,1>;

struct Parameters {
  double radius=.0254,shockRatio=1.1,halfWidth=.0508,endTime=.00004;
  double pressure=101300,temperature=293,gammaAir=1.4,gammaHelium=5./3;
  double molarAir=28.967,molarHelium=4.003,impactMach=1.222;
  double relativeAmplitude=.03,thicknessRatio=.002;
  int dominantDegree=40,seed=42,projectionDepth=3;
  bool perturbation=true;
  std::string transport="chapman-enskog",background="ponchaut";
  std::string normalization="unit-power",initialization="conservative-nodal";
  PonchautOptions backgroundOptions;
  double gasAir() const {return 8314.46261815324/molarAir;}
  double gasHelium() const {return 8314.46261815324/molarHelium;}
  void validate() const {
    if(background!="ponchaut" && background!="chisnell")throw std::invalid_argument("background: ponchaut or chisnell.");
    if(normalization!="unit-power" && normalization!="legacy-integral")throw std::invalid_argument("perturbation-normalization: unit-power or legacy-integral.");
    if(initialization!="conservative-nodal" && initialization!="legacy-dual")throw std::invalid_argument("initialization: conservative-nodal or legacy-dual.");
    if(background=="ponchaut")backgroundOptions.validate();
    for(double x:{radius,shockRatio,halfWidth,pressure,temperature,molarAir,molarHelium,impactMach,thicknessRatio})
      if(!std::isfinite(x) || x<=0)throw std::invalid_argument("Pullin physical parameters must be finite and positive.");
    if(shockRatio<=1 || radius*shockRatio>=halfWidth || halfWidth<1.1*radius ||
        !std::isfinite(endTime) || endTime<0 || !std::isfinite(gammaAir) || gammaAir<1.2 || gammaAir>5./3 ||
        !std::isfinite(gammaHelium) || gammaHelium<=1 || impactMach<=1 || thicknessRatio>.1 ||
        projectionDepth<0 || projectionDepth>6 || seed<0 ||
        (transport!="chapman-enskog" && transport!="inviscid"))
      throw std::invalid_argument("Invalid Pullin geometry, gas, transport, sampling or time settings.");
  }
};

inline State stateAt(const Field3D& field,int node,int element) {
  State q;for(int v=0;v<7;++v)q(v)=field.var(v)(node,element);return q;
}
inline Eigen::VectorXd columnAt(const Field3D& field,int node,int element) {
  Eigen::VectorXd q(field.numVars());for(int v=0;v<field.numVars();++v)q(v)=field.var(v)(node,element);return q;
}

class Problem {
 public:
  explicit Problem(Parameters parameters,std::shared_ptr<const PonchautBackground> finiteBackground=nullptr):p_(checked(parameters)),
      interface_(p_.radius,p_.perturbation,p_.dominantDegree,p_.relativeAmplitude,p_.seed,p_.normalization=="unit-power"),
      finite_(std::move(finiteBackground)),
      equation_(Eigen::Vector2d(p_.gammaAir,p_.gammaHelium),Eigen::Vector2d(p_.gasAir(),p_.gasHelium()),
          PressureEquilibriumThetaInterfaceSpeed3D::kHLLCContact) {
    const double sound=std::sqrt(p_.gammaAir*p_.gasAir()*p_.temperature);
    if(p_.background=="ponchaut") {
      if(!finite_)finite_=prepareBackground(p_);
      impactTime_=finite_->nominalImpactTime();focusTime_=std::numeric_limits<double>::quiet_NaN();
    } else {
      profile_=std::make_unique<ChisnellProfile>(p_.gammaAir,maximumXi(p_),4096);
      const double n=profile_->exponent(),remaining=n*p_.radius/(p_.impactMach*sound);
      focusTime_=remaining*std::pow(p_.shockRatio,1/n);impactTime_=focusTime_-remaining;
      if(p_.endTime>=focusTime_*(1-1e-10))
        throw std::invalid_argument("t-end must precede the Chisnell background focus time; reflected background is not implemented.");
      const double needed=1.05*std::sqrt(3.)*p_.halfWidth/(p_.radius*p_.shockRatio*
          std::pow(1-p_.endTime/focusTime_,profile_->exponent()));
      if(needed>profile_->maximumXi())profile_=std::make_unique<ChisnellProfile>(p_.gammaAir,needed,4096);
    }
    if(initialMach()<=1)throw std::invalid_argument("Initial background is not supersonic; reduce shock-radius-ratio or increase impact-mach.");
    std::shared_ptr<MulticomponentTransportClosure3D> transport;
    if(p_.transport=="chapman-enskog")transport=std::make_shared<BinaryChapmanEnskogTransport3D>(
        std::array<ChapmanEnskogSpeciesTransportData3D,2>{{
          {p_.molarAir,78.6,3.711,.71},{p_.molarHelium,10.2,2.551,2./3}}});
    else transport=std::make_shared<ConstantMulticomponentTransport3D>(0,0,Eigen::Vector2d::Zero());
    diffusion_=std::make_shared<PressureEquilibriumMulticomponentNavierStokesDiffusion3D>(equation_,transport);
  }
  const Parameters& parameters() const {return p_;}
  const Equation& equation() const {return equation_;}
  const PullinInterface& interface() const {return interface_;}
  const ChisnellProfile& profile() const {
    if(!profile_)throw std::logic_error("No Chisnell profile in finite-strength mode.");return *profile_;
  }
  const PonchautBackground& finiteBackground() const {
    if(!finite_)throw std::logic_error("No finite-strength profile in Chisnell mode.");return *finite_;
  }
  static std::shared_ptr<PonchautBackground> prepareBackground(const Parameters& p) {
    p.validate();return std::make_shared<PonchautBackground>(p.gammaAir,p.pressure/(p.gasAir()*p.temperature),p.pressure,
        std::sqrt(p.gammaAir*p.gasAir()*p.temperature),p.radius,p.shockRatio,p.impactMach,p.endTime,std::sqrt(3.)*p.halfWidth,p.backgroundOptions);
  }
  std::shared_ptr<PressureEquilibriumMulticomponentNavierStokesDiffusion3D> diffusion() const {return diffusion_;}
  double focusTime() const {return focusTime_;}
  double nominalImpactTime() const {return impactTime_;}
  double initialMach() const {return finite_?finite_->initialMach():p_.impactMach*std::pow(p_.shockRatio,(profile_->exponent()-1)/profile_->exponent());}
  double backgroundRadius(double time) const {
    checkTime(time);return finite_?finite_->radius(time):p_.radius*p_.shockRatio*std::pow(1-time/focusTime_,profile_->exponent());
  }
  double backgroundSpeed(double time) const {
    checkTime(time);if(finite_)return finite_->speed(time);
    const double r=backgroundRadius(time);return -profile_->exponent()*r/(focusTime_-time);
  }
  double backgroundMach(double time) const {
    return -backgroundSpeed(time)/std::sqrt(p_.gammaAir*p_.gasAir()*p_.temperature);
  }
  double moleFraction(const State& q) const {
    const double a=q(4)/p_.molarAir,b=q(5)/p_.molarHelium;return b/(a+b);
  }
  // Pressure/temperature-equilibrated MASS-fraction profile before the incident shock.
  State mixture(double heliumMassFraction) const {
    const double y=std::clamp(heliumMassFraction,0.,1.);
    const double gas=(1-y)*p_.gasAir()+y*p_.gasHelium();
    const double cv=(1-y)*p_.gasAir()/(p_.gammaAir-1)+y*p_.gasHelium()/(p_.gammaHelium-1);
    const double rho=p_.pressure/(gas*p_.temperature);
    State q=State::Zero();q(3)=rho*cv*p_.temperature;q(4)=rho*(1-y);q(5)=rho*y;q(6)=cv/gas;return q;
  }
  State background(const Eigen::Vector3d& x,double time) const {
    const double r=x.norm(),rs=backgroundRadius(time);
    if(r<rs)return mixture(0);
    const double g=p_.gammaAir;
    if(finite_) {
      const auto v=finite_->radial(r,time);const Eigen::Vector3d velocity=v[1]*x/r;
      State q=State::Zero();q.head<3>()=v[0]*velocity;q(3)=v[2]/(g-1)+.5*v[0]*velocity.squaredNorm();
      q(4)=v[0];q(6)=1/(g-1);return q;
    }
    const auto shape=profile_->evaluate(r/rs);const double m=backgroundMach(time),m2=m*m;
    const double compression=(g+1)*m2/((g-1)*m2+2);
    const double rho=p_.pressure/(p_.gasAir()*p_.temperature)*compression*shape(0);
    const double pressure=p_.pressure*(1+2*g*(m2-1)/(g+1))*shape(2);
    const double ur=backgroundSpeed(time)*(1-1/compression)*shape(1);
    const Eigen::Vector3d velocity=ur*x/r;
    State q=State::Zero();q.head<3>()=rho*velocity;q(3)=pressure/(g-1)+.5*rho*velocity.squaredNorm();
    q(4)=rho;q(6)=1/(g-1);return q;
  }
  State initial(const Eigen::Vector3d& x) const {
    const double r=x.norm();if(r>=p_.radius*p_.shockRatio)return background(x,0);
    const double y=.5*(1-std::tanh((r-interface_.radius(x))/(p_.thicknessRatio*p_.radius)));
    return mixture(y);
  }
 private:
  static Parameters checked(Parameters p) {p.validate();return p;}
  static double maximumXi(const Parameters& p) {
    // Generated analytic acceleration table; extended above when end time needs it.
    return std::max(64.,8*std::sqrt(3.)*p.halfWidth/(p.radius*p.shockRatio));
  }
  void checkTime(double time) const {
    const double tolerance=128*std::numeric_limits<double>::epsilon()*std::max(p_.endTime,1e-9);
    if(!std::isfinite(time) || time < -tolerance || time>p_.endTime+tolerance || (!finite_ && time>=focusTime_))
      throw std::invalid_argument("Implosion background requested outside the configured incoming time window.");
  }
  Parameters p_;PullinInterface interface_;std::unique_ptr<ChisnellProfile> profile_;
  std::shared_ptr<const PonchautBackground> finite_;Equation equation_;
  double focusTime_=0,impactTime_=0;
  std::shared_ptr<PressureEquilibriumMulticomponentNavierStokesDiffusion3D> diffusion_;
};

inline std::shared_ptr<const PonchautBackground> prepareBackgroundWithMPI(const Parameters& p,const MPIEnvironment& mpi) {
  if(p.background!="ponchaut")return nullptr;
  const auto comm=mpi.communicator();std::shared_ptr<PonchautBackground> result;std::vector<double> payload;
  mpiCollectiveTry(comm,"finite-strength characteristic background preparation",[&] {
    if(mpi.isRoot()){result=Problem::prepareBackground(p);payload=result->pack();}
    else result=std::make_shared<PonchautBackground>();
  });
  int count=0;
  mpiCollectiveTry(comm,"finite-strength background payload size",[&] {
    if(payload.size()>std::size_t(std::numeric_limits<int>::max()))throw std::runtime_error("Background MPI payload too large.");
    count=static_cast<int>(payload.size());
  });
#if DGSEM_USE_MPI
  MPI_Bcast(&count,1,MPI_INT,0,comm);
#endif
  mpiCollectiveTry(comm,"finite-strength background payload allocation",[&]{if(!mpi.isRoot())payload.resize(count);});
#if DGSEM_USE_MPI
  MPI_Bcast(payload.data(),count,MPI_DOUBLE,0,comm);
#endif
  mpiCollectiveTry(comm,"finite-strength background unpack",[&]{if(!mpi.isRoot())result->unpack(payload);});
  return result;
}

// Independent initial quadrature in LGL-weight dual volumes. Q, energy and theta
// use identical convex weights. This preserves common p/T across an unshocked
// diffuse contact and the mass-lumped cell integral; it does not reset theta.
inline State averageInitial(const Problem& problem,const Eigen::Vector3d& low,const Eigen::Vector3d& high,int depth) {
  const auto& p=problem.parameters();double rmin2=0,rmax2=0;
  for(int d=0;d<3;++d) {
    const double a=low(d),b=high(d);rmin2+=a>0?a*a:b<0?b*b:0;rmax2+=std::max(a*a,b*b);
  }
  const double rmin=std::sqrt(rmin2),rmax=std::sqrt(rmax2),tail=20*p.thicknessRatio*p.radius;
  if(rmax<problem.interface().minimumRadiusBound()-tail)return problem.mixture(1);
  if(rmin>p.radius+tail && rmax<p.radius*p.shockRatio)return problem.mixture(0);
  const Eigen::Vector3d middle=.5*(low+high),half=.5*(high-low);
  if(depth>0 && rmin<p.radius*p.shockRatio &&
      (rmax>problem.interface().minimumRadiusBound()-tail || rmax>=p.radius*p.shockRatio)) {
    State sum=State::Zero();
    for(int k=0;k<8;++k) {
      Eigen::Vector3d a,b;for(int d=0;d<3;++d){a(d)=(k&(1<<d))?middle(d):low(d);b(d)=(k&(1<<d))?high(d):middle(d);}
      sum+=averageInitial(problem,a,b,depth-1);
    }
    return sum/8;
  }
  State sum=State::Zero();const double g=1/std::sqrt(3.);
  for(int k=0;k<8;++k) {
    Eigen::Vector3d x;for(int d=0;d<3;++d)x(d)=middle(d)+((k&(1<<d))?g:-g)*half(d);
    sum+=problem.initial(x);
  }
  return sum/8;
}

inline Field3D sampleInitialLegacy(const Problem& problem,const OrthonormalLegendre3D& ref,const Mesh3D& mesh) {
  const int n=ref.numNodes1D();const auto& p=problem.parameters();
  Eigen::VectorXd edges(n+1);edges(0)=0;
  for(int i=0;i<n;++i)edges(i+1)=edges(i)+.5*ref.weights1D()(i);edges(n)=1;
  Field3D result(7,ref.numNodes(),mesh.numElements());
  for(int e=0;e<mesh.numElements();++e) {
    const int last=ref.numNodes()-1;
    const Eigen::Vector3d lo(mesh.x()(0,e),mesh.y()(0,e),mesh.z()(0,e));
    const Eigen::Vector3d hi(mesh.x()(last,e),mesh.y()(last,e),mesh.z()(last,e)),width=hi-lo;
    for(int k=0;k<n;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i) {
      const int q=i+n*(j+n*k);
      const Eigen::Vector3d a=lo+width.cwiseProduct(Eigen::Vector3d(edges(i),edges(j),edges(k)));
      const Eigen::Vector3d b=lo+width.cwiseProduct(Eigen::Vector3d(edges(i+1),edges(j+1),edges(k+1)));
      double rmin2=0;for(int d=0;d<3;++d)rmin2+=a(d)>0?a(d)*a(d):b(d)<0?b(d)*b(d):0;
      const State value=rmin2>=std::pow(p.radius*p.shockRatio,2)?
          problem.background({mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)},0):averageInitial(problem,a,b,p.projectionDepth);
      for(int v=0;v<7;++v)result.var(v)(q,e)=value(v);
    }
  }
  return result;
}

struct InitializationAudit {
  State targetIntegral=State::Zero();
  double maximumMeanResidual=0,maximumFractionCorrection=0;
  long long contactElements=0,limitedShockElements=0;
};

// Pointwise nodal data, corrected to an independently integrated cell mean.
// In an unshocked contact all seven entries of Q are affine in the He mole
// fraction X. A bounded scalar correction therefore preserves common p and T,
// both species masses, energy and independent theta simultaneously. This is a
// constrained nodal fit, NOT an exact L2 projection or a geometry-preserving map.
inline Field3D sampleInitial(const Problem& problem,const OrthonormalLegendre3D& ref,const Mesh3D& mesh,
    InitializationAudit* audit=nullptr) {
  const auto& p=problem.parameters();const int n=ref.numNodes1D(),count=ref.numNodes();
  if(p.initialization=="legacy-dual")return sampleInitialLegacy(problem,ref,mesh);
  InitializationAudit data;Field3D result(7,count,mesh.numElements());
  Eigen::VectorXd weights(count);
  for(int k=0;k<n;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i)
    weights(i+n*(j+n*k))=ref.weights1D()(i)*ref.weights1D()(j)*ref.weights1D()(k)/8;
  const State air=problem.mixture(0),he=problem.mixture(1),jump=he-air;
  for(int e=0;e<mesh.numElements();++e) {
    const Eigen::Vector3d lo(mesh.x()(0,e),mesh.y()(0,e),mesh.z()(0,e));
    const Eigen::Vector3d hi(mesh.x()(count-1,e),mesh.y()(count-1,e),mesh.z()(count-1,e));
    const double volume=(hi-lo).prod();double maximumRadius2=0;
    for(int d=0;d<3;++d)maximumRadius2+=std::max(lo(d)*lo(d),hi(d)*hi(d));
    const State target=averageInitial(problem,lo,hi,p.projectionDepth);
    data.targetIntegral+=volume*target;
    std::vector<State> nodes(count);State mean=State::Zero();
    for(int q=0;q<count;++q) {
      nodes[q]=problem.initial({mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e)});
      mean+=weights(q)*nodes[q];
    }
    if(maximumRadius2<std::pow(p.radius*p.shockRatio,2)) {
      ++data.contactElements;
      const double targetX=std::clamp(problem.moleFraction(target),0.,1.);
      std::vector<double> x(count);for(int q=0;q<count;++q)x[q]=problem.moleFraction(nodes[q]);
      // Weighted least-squares fit min sum w_i (X_i-X_i^point)^2,
      // subject to 0<=X_i<=1 and sum w_i X_i=<X>_quadrature.
      double left=-1,right=1;
      for(int iteration=0;iteration<64;++iteration) {
        const double shift=.5*(left+right);double value=0;
        for(int q=0;q<count;++q)value+=weights(q)*std::clamp(x[q]+shift,0.,1.);
        if(value<targetX)left=shift;else right=shift;
      }
      const double shift=.5*(left+right);
      for(int q=0;q<count;++q) {
        const double corrected=targetX==0?0:targetX==1?1:std::clamp(x[q]+shift,0.,1.);
        data.maximumFractionCorrection=std::max(data.maximumFractionCorrection,std::abs(corrected-x[q]));
        nodes[q]=air+corrected*jump;
      }
    } else {
      // Shock-cut and exterior cells: retain the independent conservative mean
      // and contract the pointwise fluctuation only when positivity requires it.
      const auto admissible=[](const State& q) {
        const double rho=q(4)+q(5);
        return q.allFinite() && q(4)>=0 && q(5)>=0 && rho>0 && q(6)>0 &&
            q(3)-.5*q.head<3>().squaredNorm()/rho>0;
      };
      if(!admissible(target))throw std::runtime_error("Non-admissible initial quadrature mean.");
      double factor=1;
      for(int q=0;q<count;++q)if(!admissible(target+factor*(nodes[q]-mean))) {
        double left=0,right=factor;
        for(int iteration=0;iteration<64;++iteration) {
          const double middle=.5*(left+right);
          if(admissible(target+middle*(nodes[q]-mean)))left=middle;else right=middle;
        }
        factor=left*(1-32*std::numeric_limits<double>::epsilon());
      }
      if(factor<1)++data.limitedShockElements;
      for(auto& q:nodes)q=target+factor*(q-mean);
    }
    mean.setZero();for(int q=0;q<count;++q) {
      mean+=weights(q)*nodes[q];
      for(int v=0;v<7;++v)result.var(v)(q,e)=nodes[q](v);
    }
    for(int v=0;v<7;++v)data.maximumMeanResidual=std::max(data.maximumMeanResidual,
        std::abs(mean(v)-target(v))/std::max(1.,std::abs(target(v))));
  }
  if(audit)*audit=data;return result;
}

struct System {
  std::shared_ptr<DGSpatialOperator3D> hyperbolic;
  std::shared_ptr<BR1ParabolicOperator3D> br1;
  std::shared_ptr<DGHyperbolicParabolicOperator3D> coupled;
  std::shared_ptr<VolumeIntegralShockCapturingHG3D> hg;
  std::shared_ptr<PressureEquilibriumHLLCFlux3D> flux;
};
inline System makeSystem(const OrthonormalLegendre3D& ref,const StaticLocalMesh3D& local,
    std::shared_ptr<const Problem> problem,bool fullFV=false) {
  System s;auto hb=std::make_shared<HyperbolicBoundaryRegistry3D>();auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
  const auto boundary=[problem](const Eigen::Vector3d& x,double time)->Eigen::VectorXd{return problem->background(x,time);};
  for(const char* name:{"left","right","bottom","top","back","front"})
    makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(boundary).registerBoundary(name,*hb,*pb);
  s.flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();
  auto split=std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
  s.hg=std::make_shared<VolumeIntegralShockCapturingHG3D>(HennemannGassnerShockIndicator3D(1,.001,true),
      split,s.flux,nullptr,SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      fullFV?HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend);
  auto volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(s.hg,PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
  s.hyperbolic=std::make_shared<DGSpatialOperator3D>(ref,local.meshPtr(),std::make_shared<Equation>(problem->equation()),s.flux,hb,volume);
  s.br1=std::make_shared<BR1ParabolicOperator3D>(ref,local,problem->diffusion(),pb);
  if(problem->parameters().transport!="inviscid")s.coupled=std::make_shared<DGHyperbolicParabolicOperator3D>(*s.hyperbolic,s.br1);
  return s;
}
inline Eigen::VectorXd blending(const System& system,const Field3D& q,const StaticLocalMesh3D& local,
    const MPIInterfaceExchangeCache3D& exchange) {
  if(system.hg->mode()==HybridVolumeMode3D::kFullFiniteVolume)return Eigen::VectorXd::Ones(q.numElements());
  return system.hg->indicator().computeAlphaWithMPIInterfaceFaces(system.hyperbolic->reference(),local.mesh(),
      system.hyperbolic->equation(),q,local,exchange);
}
}  // namespace dgsem::examples::pullin_implosion
