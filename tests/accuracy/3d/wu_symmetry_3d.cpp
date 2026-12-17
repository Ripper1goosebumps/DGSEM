#include "examples/3d/navier_stokes/adaptive_wu_air_sf6_implosion_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>

namespace {
using namespace dgsem;
namespace wu = examples::wu_sf6;
void check(bool good, const char* message) {
  if (!good) throw std::runtime_error(message);
}
double leakage(const wu::Equation& eq, const Eigen::VectorXd& q,
               const Eigen::VectorXd& f, const Eigen::Vector3d& n) {
  const double c=eq.soundSpeed(q)+eq.velocity(q).norm();
  const double mass=eq.density(q)*c, energy=(q(3)+eq.pressure(q))*c;
  const double momentum=eq.density(q)*c*c+eq.pressure(q);
  const Eigen::Vector3d tangent=f.head<3>()-n*f.head<3>().dot(n);
  return std::max({f.segment<2>(4).cwiseAbs().maxCoeff()/mass,
      std::abs(f(3))/energy, tangent.norm()/momentum, std::abs(f(6))});
}
void localFluxTests(const wu::Problem& physics) {
  const auto& eq=physics.equation();
  PressureEquilibriumSlipWallBoundary3D wall;
  PressureEquilibriumSymmetryParabolicBoundary3D symmetry;
  PressureEquilibriumHLLCFlux3D hllc;
  PressureEquilibriumRusanovFlux3D rusanov;
  double worst=0, worstViscous=0;
  std::size_t cases=0;
  std::vector<Eigen::Vector3d> normals={Eigen::Vector3d::UnitX(),
      -Eigen::Vector3d::UnitX(),Eigen::Vector3d::UnitY(),
      -Eigen::Vector3d::UnitY(),Eigen::Vector3d::UnitZ(),
      -Eigen::Vector3d::UnitZ(),Eigen::Vector3d(1,2,-3).normalized()};
  for (double y:{0.,.2,.8,1.}) for (double pressure:{23000.,2.3e6})
    for (double thetaFactor:{.8,1.,1.2}) for (const auto& n:normals)
      for (double mach:{-4.,-1.,-.03,0.,.03,1.,4.}) {
        Eigen::VectorXd q=physics.equilibrium(y,pressure,298);
        q(6)*=thetaFactor; q(3)*=thetaFactor; // independent theta, fixed p
        const Eigen::Vector3d tangent=Eigen::Vector3d(.4,-.2,.3)-
            n*Eigen::Vector3d(.4,-.2,.3).dot(n);
        const Eigen::Vector3d velocity=eq.soundSpeed(q)*(mach*n+tangent);
        q.head<3>()=eq.density(q)*velocity;
        q(3)+=.5*eq.density(q)*velocity.squaredNorm();
        HyperbolicFaceGeometry3D face; face.outwardNormal=n;
        const Eigen::VectorXd qr=wall.exteriorState(eq,face,q,0);
        check(qr.tail(4)==q.tail(4),"Mirror changed energy/species/theta");
        for (const auto* flux:std::vector<const HyperbolicNumericalFlux3D*>{&hllc,&rusanov}) {
          const Eigen::VectorXd f=wall.numericalFlux(eq,*flux,face,q,0);
          worst=std::max(worst,leakage(eq,q,f,n));
          const auto nc=flux->nonconservativeFluctuation(eq,q,qr,n);
          check(nc.isZero(0),"Mirror generated a nonconservative theta fluctuation");
          const Eigen::VectorXd scaled=flux->evaluate(eq,q,qr,3*n);
          const double scale=eq.density(q)*(eq.soundSpeed(q)+velocity.norm());
          const double scalingResidual=(scaled-3*f).norm()/
              std::max({1.,3*f.norm(),scale*(q(3)/eq.density(q))});
          check(scalingResidual<2e-14,"Mirror flux normal scaling mismatch");
        }
        const auto d=physics.diffusion();
        const auto w=d->gradientVariables(q);
        Eigen::MatrixXd g(w.size(),3);
        for (int v=0; v<w.size(); ++v) g.row(v)<<.7+v,-.2*v,1.1-v;
        ParabolicFaceGeometry3D pf; pf.outwardNormal=n;
        const Eigen::VectorXd wb=symmetry.boundaryGradientVariables(*d,pf,w,0);
        const Eigen::Matrix3d nn=n*n.transpose(), p=Eigen::Matrix3d::Identity()-nn;
        Eigen::MatrixXd parity=g*p;
        parity.block<3,3>(1,0)=p*g.block<3,3>(1,0)*p+nn*g.block<3,3>(1,0)*nn;
        // Check the raw constitutive result BEFORE boundary output masking.
        const Eigen::VectorXd raw=d->normalViscousFlux(wb,parity.col(0),parity.col(1),parity.col(2),n);
        const Eigen::VectorXd fv=symmetry.normalViscousFlux(*d,pf,w,g.col(0),g.col(1),g.col(2),0);
        const double scale=std::max(1e-12,raw.norm());
        worstViscous=std::max(worstViscous,(raw-fv).norm()/scale);
        check(fv.tail(4).isZero(0),"Symmetry leaks heat, species or theta");
        ++cases;
      }
  check(worst<3e-14,"Reflective hyperbolic flux leaks across a symmetry plane");
  check(worstViscous<2e-9,"Parity-projected constitutive flux violates symmetry");
  check(hllc.fallbackCount()>0,"Strong expansion did not exercise HLLC fallback");
  std::cout<<"Mirror flux sweep: cases="<<cases<<", relative leakage="<<worst
           <<", raw viscous parity residual="<<worstViscous
           <<", HLLC fallback calls="<<hllc.fallbackCount()<<'\n';
}

// Extrapolation on remote test-box faces, identical in the full and octant
// domains. This keeps the test independent of an analytic exterior extension.
class CopyParabolic final:public ParabolicBoundaryCondition3D {
 public:
  std::string name() const override {return "SymmetryAuditCopy";}
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel3D&,
      const ParabolicFaceGeometry3D&,const Eigen::VectorXd& w,double) const override {return w;}
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel3D& d,
      const ParabolicFaceGeometry3D& f,const Eigen::VectorXd& w,const Eigen::VectorXd& x,
      const Eigen::VectorXd& y,const Eigen::VectorXd& z,double) const override {
    return d.normalViscousFlux(w,x,y,z,f.outwardNormal);
  }
};
using CellKey=std::array<long long,6>;
CellKey key(const ElementGeometryCache3D& g,int e) {
  CellKey result{};
  const std::array<const Eigen::MatrixXd*,3> xyz{&g.x,&g.y,&g.z};
  for (int d=0; d<3; ++d) {
    result[d]=std::llround(xyz[d]->col(e).minCoeff()*1e9);
    result[d+3]=std::llround(xyz[d]->col(e).maxCoeff()*1e9);
  }
  return result;
}
// Deliberately nonzero normal face traces: a weak DG symmetry condition must
// agree with a full-domain reflected Riemann problem even for these states.
void fill(const wu::Problem& physics,const ElementGeometryCache3D& g,
          const std::function<int(int)>& known,Field3D& u) {
  for (int e=0; e<u.numElements(); ++e) {
    const int k=known(e);
    Eigen::Vector3d sign;
    sign<<(g.x.col(k).mean()<0?-1.:1.),(g.y.col(k).mean()<0?-1.:1.),(g.z.col(k).mean()<0?-1.:1.);
    for (int n=0; n<u.numNodesPerElement(); ++n) {
      const Eigen::Vector3d a=Eigen::Vector3d(g.x(n,k),g.y(n,k),g.z(n,k)).cwiseAbs();
      Eigen::VectorXd q=physics.equilibrium(.4+.15*std::cos(12*a.sum())+
          .05*std::sin(2*a.x()+3*a.y()+a.z()),
          23000*(1+.2*std::cos(23*a.x()+19*a.y()+17*a.z())),298+10*a.squaredNorm());
      q(6)*=1+.04*std::cos(a.sum()); q(3)*=1+.04*std::cos(a.sum());
      const Eigen::Vector3d velocity=sign.cwiseProduct(Eigen::Vector3d(
          3+std::cos(a.sum()),2+.4*std::sin(a.sum()),1+.3*std::cos(2*a.sum())));
      q.head<3>()=physics.equation().density(q)*velocity;
      q(3)+=.5*physics.equation().density(q)*velocity.squaredNorm();
      for (int v=0; v<7; ++v) u.var(v)(n,e)=q(v);
    }
  }
}
void operatorTests(const wu::Problem& physics,MPI_Comm comm) {
  OrthonormalLegendre3D ref(3);
  // Unequal root widths and three unequal axis spacings exercise scaled
  // normals/Jacobians as well as the one-to-four mortar next to each mirror.
  UnstructuredHexMesh3D halfRoots(CartesianHexMeshGenerator3D::buildTopology(
      {0,.37,1},{0,.43,1},{0,.52,1},ref.numFaceNodes()),ref);
  UnstructuredHexMesh3D fullRoots(CartesianHexMeshGenerator3D::buildTopology(
      {-1,-.37,0,.37,1},{-1,-.43,0,.43,1},{-1,-.52,0,.52,1},ref.numFaceNodes()),ref);
  OctForest3D halfForest(8),fullForest(64);
  halfForest.refineUnbalanced(CellId3D::root(0));
  for (int z:{1,2}) for (int y:{1,2}) for (int x:{1,2})
    fullForest.refineUnbalanced(CellId3D::root(x+4*(y+4*z)));
  int rank=0,size=1;
#if DGSEM_USE_MPI
  MPI_Comm_rank(comm,&rank); MPI_Comm_size(comm,&size);
#endif
  const auto leaves=halfForest.leafCells();
  const std::vector<CellId3D> owned(leaves.begin()+leaves.size()*rank/size,
      leaves.begin()+leaves.size()*(rank+1)/size);
  const auto forest=discoverDistributedOctForest3D(halfRoots.topology(),owned,comm);
  auto hbHalf=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto hbFull=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto pbHalf=std::make_shared<ParabolicBoundaryRegistry3D>();
  auto pbFull=std::make_shared<ParabolicBoundaryRegistry3D>();
  const std::array<const char*,6> names{"left","right","bottom","top","back","front"};
  for (int f=0; f<6; ++f) {
    hbFull->registerBoundary(names[f],std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
    pbFull->registerBoundary(names[f],std::make_shared<CopyParabolic>());
    if (f%2==0) {
      hbHalf->registerBoundary(names[f],std::make_shared<PressureEquilibriumSlipWallBoundary3D>());
      pbHalf->registerBoundary(names[f],std::make_shared<PressureEquilibriumSymmetryParabolicBoundary3D>());
    } else {
      hbHalf->registerBoundary(names[f],std::make_shared<PressureEquilibriumExtrapolateBoundary3D>());
      pbHalf->registerBoundary(names[f],std::make_shared<CopyParabolic>());
    }
  }
  for (int mode=0; mode<4; ++mode) {
    auto flux=std::make_shared<PressureEquilibriumHLLCFlux3D>();
    auto eq=std::make_shared<wu::Equation>(physics.equation());
    std::shared_ptr<VolumeIntegral3D> conservative=std::make_shared<FluxDifferencingVolumeIntegral3D>(
        std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    if (mode) conservative=std::make_shared<VolumeIntegralShockCapturingHG3D>(
        HennemannGassnerShockIndicator3D(mode==1?.5:1,.001,true),conservative,flux,nullptr,
        SubcellFiniteVolumeReconstruction3D::kFirstOrder,mode==1?
        HybridVolumeMode3D::kIndicatorBlend:(mode==2?
        HybridVolumeMode3D::kFullFiniteVolume:HybridVolumeMode3D::kIndicatorBlend));
    auto volume=std::make_shared<PressureEquilibriumVolumeIntegral3D>(conservative,
        PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit);
    auto half=std::make_shared<DistributedAdaptiveDGSpatialOperator3D>(ref,halfRoots,forest,
        eq,flux,hbHalf,volume,SourceTermFunction3D{},comm);
    auto full=std::make_shared<AdaptiveDGSpatialOperator3D>(ref,
        buildAdaptiveLeafGeometry3D(fullRoots,fullForest,ref),
        OctForestConnectivityBuilder3D(fullRoots.topology()).build(fullForest),eq,flux,hbFull,volume);
    auto uh=half->sample([&](double,double,double)->Eigen::VectorXd{return physics.exterior();});
    auto uf=full->sample([&](double,double,double)->Eigen::VectorXd{return physics.exterior();});
    fill(physics,half->localGeometry().elements(),[&](int e){return half->localKnownIndex(e);},uh.values());
    fill(physics,full->geometry().elements(),[](int e){return e;},uf.values());
    DistributedAdaptiveBR1ParabolicOperator3D ph(half,physics.diffusion(),pbHalf);
    AdaptiveBR1ParabolicOperator3D pf(full,physics.diffusion(),pbFull);
    const auto rh=half->computeRHS(uh),rf=full->computeRHS(uf);
    const auto vh=ph.computeParabolicRHS(uh),vf=pf.computeParabolicRHS(uf);
    std::map<CellKey,int> fullIndex;
    for (int e=0; e<full->numElements(); ++e) fullIndex.emplace(key(full->geometry().elements(),e),e);
    double eh=0,ev=0;
    for (int e=0; e<half->numElements(); ++e) {
      const int f=fullIndex.at(key(half->localGeometry().elements(),half->localKnownIndex(e)));
      for (int v=0; v<7; ++v) {
        eh=std::max(eh,(rh.var(v).col(e)-rf.var(v).col(f)).cwiseAbs().maxCoeff()/
            std::max(1.,rf.var(v).col(f).cwiseAbs().maxCoeff()));
        ev=std::max(ev,(vh.var(v).col(e)-vf.var(v).col(f)).cwiseAbs().maxCoeff()/
            std::max(1.,vf.var(v).col(f).cwiseAbs().maxCoeff()));
      }
    }
    eh=mpiAllReduceMax(eh,comm);ev=mpiAllReduceMax(ev,comm);
    check(eh<2e-10 && ev<2e-10,"Octant RHS differs from the full mirrored coarse/fine domain");
    const auto alpha=half->computeBlendingWeights(uh);
    const double alphaMax=mpiAllReduceMax(alpha.size()?alpha.maxCoeff():0,comm);
    const double mixed=mpiAllReduceSum((alpha.array()>0.001 && alpha.array()<.999).count(),comm);
    if (mode==1) check(alphaMax>0 && mixed>0,"HG mirror test did not exercise a partial DG/FV blend");
    if (!rank) std::cout<<"Full-domain mirror comparison: mode="<<mode
        <<", hyperbolic="<<eh<<", BR1="<<ev<<", octant leaves=15, full leaves=120\n";
    if (!rank && mode==1) std::cout<<"HG activation: max="<<alphaMax<<", partially blended leaves="<<mixed<<'\n';
  }
}

// One-sided derivative at a material-interface point, excluding polar edges.
double radiusDerivative(const wu::Problem& p,const Eigen::Vector3d& x,int d) {
  if (d!=0 || !p.parameters().perturbation) return 0;
  const double r=x.norm(),theta=std::acos(x.z()/r),k=p.parameters().wavenumber;
  return p.parameters().radius*p.parameters().amplitude*k/r*
      std::cos(k*theta)*std::sin(k*wu::pi/2*std::sin(theta));
}
void perturbationTests() {
  wu::Parameters parameters;parameters.sponge=false;
  OrthonormalLegendre3D ref(3);const auto& D=ref.differentiationMatrix1D();
  for (bool enabled:{false,true}) {
    parameters.perturbation=enabled;wu::Problem p(parameters);
    for (int d=0; d<3; ++d) {
      Eigen::Vector3d ray(.57,.43,.68);ray(d)=0;ray.normalize();
      const Eigen::Vector3d x=ray*p.radiusAt(ray);
      const double exact=radiusDerivative(p,x,d)/(2*parameters.radius*parameters.interfaceWidth);
      double lastError=0;
      for (double h:{.157/64,.157/128,.157/256,.157/512}) {
        double derivative=0;
        for (int i=0; i<ref.numNodes1D(); ++i) {
          auto at=x;at(d)=.5*h*(ref.nodes1D()(i)+1);
          const auto q=p.initial(at);const double y=q(5)/(q(4)+q(5));
          derivative+=2/h*D(0,i)*y;
          at(d)=-at(d);
          check((p.initial(at)-q).norm()<1e-12,"Initial state lost mirror value parity");
        }
        lastError=std::abs(derivative-exact);
        std::cout<<"Perturbation derivative: enabled="<<enabled<<", plane="<<d
            <<", h="<<h<<", dYSF6/dx_inward="<<derivative<<", analytic="<<exact<<'\n';
      }
      check(lastError<.1,"LGL one-sided derivative disagrees with analytic perturbation derivative");
      if (enabled && d==0) check(std::abs(exact)>10,"Test point missed the x-plane cusp");
    }
  }
}

// Read-only replay of native nodal VTU boundary leaves exported by
// scripts/3d/navier_stokes/audit_3d_wu_symmetry.py. No time integration and no
// MPI startup. Q is replayed through the actual production boundary/flux code.
struct ReplayStatistics {
  std::uint64_t nodes=0,fallbacks=0;
  double area=0,un=0,relativeLeakage=0,thetaFluctuation=0;
  Eigen::Vector3d absoluteFlux=Eigen::Vector3d::Zero(); // E, rho_air, rho_SF6
  double interfaceArea=0,gradientY2=0,gradientYMax=0,gradientT2=0;
  void add(const wu::Equation& eq,const Eigen::VectorXd& q,const Eigen::VectorXd& f,
           double theta,double weight,const Eigen::Vector3d& n,bool fallback,
           double y,double gy,double gt) {
    ++nodes;fallbacks+=fallback;area+=weight;
    un=std::max(un,std::abs(eq.velocity(q).dot(n)));
    relativeLeakage=std::max(relativeLeakage,leakage(eq,q,f,n));
    thetaFluctuation=std::max(thetaFluctuation,std::abs(theta));
    absoluteFlux+=weight*f.segment<3>(3).cwiseAbs();
    if (y>.05 && y<.95) {
      interfaceArea+=weight;gradientY2+=weight*gy*gy;gradientT2+=weight*gt*gt;
      gradientYMax=std::max(gradientYMax,std::abs(gy));
    }
  }
};
int replay(const std::string& input,const std::string& output) {
  std::ifstream file(input,std::ios::binary);
  check(bool(file),"Cannot open replay input");
  char magic[8]{};file.read(magic,8);
  check(bool(file) && std::string(magic,8)=="WUSYM002","Invalid replay format");
  const std::uint32_t endian=1;
  check(*reinterpret_cast<const char*>(&endian)==1,"Replay requires a little-endian host");
  std::uint32_t degree=0,vars=0;
  file.read(reinterpret_cast<char*>(&degree),4);file.read(reinterpret_cast<char*>(&vars),4);
  check(bool(file) && degree>=1 && degree<=20 && vars==7,"Invalid replay degree/variable count");
  std::array<double,5> configuration{}; // gammas, molar masses, main-box extent
  file.read(reinterpret_cast<char*>(configuration.data()),sizeof(configuration));
  check(bool(file) && std::isfinite(configuration[4]) && configuration[4]>0,"Invalid replay configuration");
  wu::Parameters parameters;parameters.gammaAir=configuration[0];parameters.gammaSF6=configuration[1];
  parameters.molarAir=configuration[2];parameters.molarSF6=configuration[3];
  const double mainLength=configuration[4];
  OrthonormalLegendre3D ref(static_cast<int>(degree));
  wu::Problem physics(parameters);const auto& eq=physics.equation();
  const auto diffusion=physics.diffusion();
  PressureEquilibriumSlipWallBoundary3D wall;PressureEquilibriumHLLCFlux3D flux;
  using Key=std::tuple<double,int,int>; // time, plane, region (all/main/buffer)
  std::map<Key,ReplayStatistics> stats;
  const int n=ref.numNodes1D(),nn=ref.numNodes();
  const auto& D=ref.differentiationMatrix1D();
  std::vector<double> data(static_cast<std::size_t>(nn)*7);
  std::uint64_t cells=0;
  for (;;) {
    std::array<double,8> header{}; // time, face bitmask, lower[3], width[3]
    file.read(reinterpret_cast<char*>(header.data()),sizeof(header));
    if (file.eof() && file.gcount()==0) break;
    check(bool(file),"Truncated replay cell header");
    file.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(data.size()*sizeof(double)));
    check(bool(file),"Truncated replay nodal state");
    check(std::all_of(header.begin(),header.end(),[](double x){return std::isfinite(x);}) &&
        header[0]>=0 && header[1]>=1 && header[1]<=7 && std::floor(header[1])==header[1] &&
        header[5]>0 && header[6]>0 && header[7]>0,"Invalid replay cell geometry/time");
    const int mask=static_cast<int>(header[1]);
    Eigen::MatrixXd w(nn,diffusion->numGradientVars());
    for (int k=0; k<nn; ++k) {
      const Eigen::Map<const Eigen::VectorXd> q(data.data()+7*k,7);
      w.row(k)=diffusion->gradientVariables(q).transpose();
    }
    const bool main=header[2]+header[5]<=mainLength+1e-12 &&
        header[3]+header[6]<=mainLength+1e-12 && header[4]+header[7]<=mainLength+1e-12;
    for (int d=0; d<3; ++d) if (mask&(1<<d)) {
      check(std::abs(header[2+d])<1e-12 && header[5+d]>0,"Invalid mirror leaf geometry");
      const Eigen::Vector3d normal=-Eigen::Vector3d::Unit(d);
      HyperbolicFaceGeometry3D face;face.outwardNormal=normal;
      for (int v=0; v<n; ++v) for (int u=0; u<n; ++u) {
        const int index=ref.faceNodeIndex(2*d,u,v);
        const Eigen::Map<const Eigen::VectorXd> q(data.data()+7*index,7);
        const Eigen::VectorXd exterior=wall.exteriorState(eq,face,q,header[0]);
        const auto before=flux.fallbackCount();
        const Eigen::VectorXd f=wall.numericalFlux(eq,flux,face,q,header[0]);
        const bool fallback=flux.fallbackCount()>before;
        const Eigen::VectorXd nc=flux.nonconservativeFluctuation(eq,q,exterior,normal);
        const double weight=ref.weights1D()(u)*ref.weights1D()(v)*
            header[5+(d+1)%3]*header[5+(d+2)%3]/4;
        const int stride=d==0?1:(d==1?n:n*n);
        double gy=0,gt=0;
        for (int a=0; a<n; ++a) {
          const int j=index+a*stride;
          gy+=2/header[5+d]*D(0,a)*w(j,5); // W5=YSF6 for this binary gas
          gt+=2/header[5+d]*D(0,a)*w(j,4);
        }
        const double y=q(5)/eq.density(q);
        for (int region:{0,main?1:2}) stats[{header[0],d,region}].add(
            eq,q,f,nc(6),weight,normal,fallback,y,gy,gt);
      }
    }
    ++cells;
  }
  std::ofstream csv(output);check(bool(csv),"Cannot create replay CSV");
  csv<<std::setprecision(17)
     <<"time,plane,region,nodes,area,max_interior_normal_velocity,relative_flux_leakage,theta_fluctuation_max,"
       "absolute_energy_flux_integral,absolute_air_flux_integral,absolute_sf6_flux_integral,hllc_fallback_nodes,"
       "interface_area,local_polynomial_grad_YSF6_rms,local_polynomial_grad_YSF6_max,local_polynomial_grad_T_rms\n";
  double worst=0;std::uint64_t points=0,fallbacks=0;
  for (const auto& entry:stats) {
    const auto [t,d,region]=entry.first;const auto& s=entry.second;
    csv<<t<<','<<"xyz"[d]<<','<<(region==0?"all":region==1?"main":"buffer")<<','
       <<s.nodes<<','<<s.area<<','<<s.un<<','<<s.relativeLeakage<<','<<s.thetaFluctuation;
    for (int v=0; v<3; ++v) csv<<','<<s.absoluteFlux(v);
    const double gy=s.interfaceArea?std::sqrt(s.gradientY2/s.interfaceArea):0;
    const double gt=s.interfaceArea?std::sqrt(s.gradientT2/s.interfaceArea):0;
    csv<<','<<s.fallbacks<<','<<s.interfaceArea<<','<<gy<<','<<s.gradientYMax<<','<<gt<<'\n';
    if (region==0) {worst=std::max(worst,s.relativeLeakage);points+=s.nodes;fallbacks+=s.fallbacks;}
  }
  check(bool(csv),"Replay CSV write failed");
  std::cout<<"Offline mirror replay: boundary leaves="<<cells<<", face nodes="<<points
      <<", normalized leakage="<<worst<<", fallback nodes="<<fallbacks<<'\n';
  std::cout<<"Local polynomial gradients are NOT a replay of RK-stage BR1 gradients.\n";
  return 0;
}
} // namespace

int main(int argc,char** argv) {
  try {
    if (argc==4 && std::string(argv[1])=="--replay") return replay(argv[2],argv[3]);
    MPIEnvironment mpi(argc,argv);
    wu::Problem physics(wu::Parameters{});
    mpiCollectiveTry(mpi.communicator(),"Local symmetry checks",[&] {
      if (mpi.rank()==0) {localFluxTests(physics);perturbationTests();}
    });
    operatorTests(physics,mpi.communicator());
    if (mpi.rank()==0) std::cout<<"Wu symmetry audit tests passed.\n";
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
