#pragma once

#include "dgsem2d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem::examples::imploding_bubble_2d {

using Equation = PressureEquilibriumMulticomponentEulerEquation2D;
using Diffusion = PressureEquilibriumMulticomponentNavierStokesDiffusion2D;
using State = Eigen::Matrix<double, 6, 1>;
constexpr double pi = 3.14159265358979323846;

// This is a Cartesian x-y calculation with a perturbed cylindrical interface.
// Radius and angle describe initial data and diagnostics only. No geometric
// source, axisymmetric reduction, or spherical reference enters the solver.
struct Parameters {
  int degree = 3, nx = 128, ny = 128, mode = 8;
  int angles = 128, radialSamples = 384;
  double halfWidth = .15, bubbleRadius = .03, shockRadius = .045;
  double amplitude = .0015, phase = 0., interfaceWidth = .001;
  double mach = 1.3, pressure = 101300., temperature = 293.;
  double gammaAir = 1.4, gammaHe = 5. / 3.;
  double gasAir = 287., gasHe = 2077.;
  double endTime = .00012, cfl = .08, cflParabolic = .1;
  double analysisRadius = .065, meanRepairTolerance = 1.e-7;
  double mu = 1.8e-5, prandtl = .72;
  std::string transport = "chapman-enskog";

  void validate() const {
    const double values[] = {halfWidth,bubbleRadius,shockRadius,amplitude,phase,
      interfaceWidth,mach,pressure,temperature,gammaAir,gammaHe,gasAir,gasHe,
      endTime,cfl,cflParabolic,analysisRadius,meanRepairTolerance,mu,prandtl};
    for (double value : values)
      if (!std::isfinite(value)) throw std::invalid_argument("All parameters must be finite.");
    if (degree < 1 || degree > 16 || nx < 1 || ny < 1 ||
        static_cast<long long>(nx)*ny > std::numeric_limits<int>::max() ||
        mode < 2 || angles < 4*mode || radialSamples < 16)
      throw std::invalid_argument("Require 1<=degree<=16, positive mesh, mode>=2, angles>=4*mode, radial-samples>=16.");
    if (!(bubbleRadius > 0 && amplitude >= 0 && amplitude < .25*bubbleRadius &&
          interfaceWidth > 0 && interfaceWidth < .1*bubbleRadius &&
          bubbleRadius-amplitude > 8*interfaceWidth &&
          shockRadius > bubbleRadius+amplitude+8*interfaceWidth &&
          halfWidth > shockRadius && analysisRadius > bubbleRadius+amplitude &&
          analysisRadius < halfWidth))
      throw std::invalid_argument("Bubble, transition layer, shock, analysis disk and outer box must be separated; amplitude<0.25*Rb.");
    if (!(mach >= 1 && pressure > 0 && temperature > 0 && gammaAir > 1 &&
          gammaHe > 1 && gasAir > 0 && gasHe > 0 && endTime >= 0 && cfl > 0 &&
          cflParabolic > 0 && meanRepairTolerance >= 0 && mu > 0 && prandtl > 0))
      throw std::invalid_argument("Invalid thermodynamics, Mach number, time, CFL or transport coefficient.");
    if (transport != "inviscid" && transport != "constant" && transport != "chapman-enskog")
      throw std::invalid_argument("--transport requires inviscid, constant or chapman-enskog.");
  }
};

class Problem {
 public:
  explicit Problem(Parameters parameters) : p_(std::move(parameters)),
      eq_(Eigen::Vector2d(p_.gammaAir,p_.gammaHe),Eigen::Vector2d(p_.gasAir,p_.gasHe),
          PressureEquilibriumThetaInterfaceSpeed2D::kHLLCContact) {
    p_.validate();
    const double m2=p_.mach*p_.mach;
    rho0_=p_.pressure/(p_.gasAir*p_.temperature);
    rhoHe_=p_.pressure/(p_.gasHe*p_.temperature);
    sound0_=std::sqrt(p_.gammaAir*p_.gasAir*p_.temperature);
    shockSpeed_=-p_.mach*sound0_;
    rhoPost_=rho0_*(p_.gammaAir+1)*m2/((p_.gammaAir-1)*m2+2);
    pressurePost_=p_.pressure*(1+2*p_.gammaAir/(p_.gammaAir+1)*(m2-1));
    velocityPost_=shockSpeed_*(1-rho0_/rhoPost_);
    if (std::abs(velocityPost_) >= std::sqrt(p_.gammaAir*pressurePost_/rhoPost_))
      throw std::invalid_argument("This farfield configuration requires subsonic laboratory-frame post-shock flow; reduce --mach.");
  }
  const Parameters& parameters() const { return p_; }
  const Equation& equation() const { return eq_; }
  bool viscous() const { return p_.transport != "inviscid"; }
  double airDensity() const { return rho0_; }
  double heliumDensity() const { return rhoHe_; }
  double shockSpeed() const { return shockSpeed_; }
  double postDensity() const { return rhoPost_; }
  double postPressure() const { return pressurePost_; }
  double postVelocity() const { return velocityPost_; }
  double boundaryAcousticSpeed() const {
    return std::abs(velocityPost_)+std::sqrt(p_.gammaAir*pressurePost_/rhoPost_);
  }
  double interfaceRadius(double angle) const {
    return p_.bubbleRadius+p_.amplitude*std::cos(p_.mode*angle+p_.phase);
  }
  double initialVolumeFraction(double x,double y) const {
    const double r=std::hypot(x,y);
    // Avoid an angle-dependent residue at the centre and exact pure platforms
    // outside the layer. The transition is a specified physical width, not h.
    if (r <= p_.bubbleRadius-p_.amplitude-8*p_.interfaceWidth) return 1.;
    if (r >= p_.bubbleRadius+p_.amplitude+8*p_.interfaceWidth) return 0.;
    return .5*(1-std::tanh((r-interfaceRadius(std::atan2(y,x)))/p_.interfaceWidth));
  }
  State initial(double x,double y) const {
    if (std::hypot(x,y) >= p_.shockRadius) return reservoir(x,y);
    const double a=initialVolumeFraction(x,y);
    return eq_.primitiveToConservative(0.,0.,p_.pressure,
        Eigen::Vector2d((1-a)*rho0_,a*rhoHe_));
  }
  State reservoir(double x,double y) const {
    const double r=std::hypot(x,y);
    const double ux=r>0 ? velocityPost_*x/r : 0.;
    const double uy=r>0 ? velocityPost_*y/r : 0.;
    return eq_.primitiveToConservative(ux,uy,pressurePost_,Eigen::Vector2d(rhoPost_,0));
  }
  double moleFraction(const Eigen::VectorXd& u) const {
    return u(4)*p_.gasHe/(u(3)*p_.gasAir+u(4)*p_.gasHe);
  }
  std::shared_ptr<MulticomponentTransportClosure2D> transport() const {
    if (p_.transport != "chapman-enskog")
      return std::make_shared<ConstantMuPrNoSpeciesDiffusion2D>(2,p_.mu,p_.prandtl);
    constexpr double ru=8.31446261815324;
    std::array<ChapmanEnskogSpeciesTransportData2D,2> data{{
      {1000*ru/p_.gasAir,78.6,3.711,.71},
      {1000*ru/p_.gasHe,10.2,2.551,2./3.}}};
    return std::make_shared<BinaryChapmanEnskogTransport2D>(data);
  }
 private:
  Parameters p_;
  Equation eq_;
  double rho0_=0,rhoHe_=0,sound0_=0,shockSpeed_=0,rhoPost_=0,pressurePost_=0,velocityPost_=0;
};

// The reference is a prescribed radial reservoir on a distant Cartesian box,
// not the exact evolving exterior of an isolated cylindrical implosion.
// Boundary sensitivity must be checked by enlarging the box at fixed h.
class RadialReservoirBoundary final : public HyperbolicBoundaryCondition2D {
 public:
  explicit RadialReservoirBoundary(Problem p) : p_(std::move(p)) {}
  std::string name() const override { return "ImplosionRadialReservoir2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override {
    PressureEquilibriumCharacteristicFarfieldBoundary2D(p_.reservoir(1,0)).validateForEquation(equation);
  }
  Eigen::VectorXd exteriorState(const HyperbolicEquation2D& equation,
      const HyperbolicFaceGeometry2D& face,const Eigen::VectorXd& inside,double time) const override {
    return PressureEquilibriumCharacteristicFarfieldBoundary2D(
        p_.reservoir(face.coordinate.x(),face.coordinate.y())).exteriorState(equation,face,inside,time);
  }
 private:
  Problem p_;
};

class RadialReservoirParabolicBoundary final : public ParabolicBoundaryCondition2D {
 public:
  explicit RadialReservoirParabolicBoundary(Problem p) : p_(std::move(p)) {}
  std::string name() const override { return "ImplosionRadialReservoirBR1_2D"; }
  void validateForDiffusion(const CompressibleViscousDiffusionModel2D& d) const override {
    d.validateForEquation(p_.equation());
  }
  Eigen::VectorXd boundaryGradientVariables(const CompressibleViscousDiffusionModel2D& d,
      const ParabolicFaceGeometry2D& face,const Eigen::VectorXd& inside,double time) const override {
    return DirichletParabolicBoundary2D(d.gradientVariables(p_.reservoir(face.coordinate.x(),face.coordinate.y())))
        .boundaryGradientVariables(d,face,inside,time);
  }
  Eigen::VectorXd normalViscousFlux(const CompressibleViscousDiffusionModel2D& d,
      const ParabolicFaceGeometry2D& face,const Eigen::VectorXd& inside,const Eigen::VectorXd& dx,
      const Eigen::VectorXd& dy,double time) const override {
    return DirichletParabolicBoundary2D(d.gradientVariables(p_.reservoir(face.coordinate.x(),face.coordinate.y())))
        .normalViscousFlux(d,face,inside,dx,dy,time);
  }
 private:
  Problem p_;
};

// Observe the existing limiter; all limiting and conservative binary mean
// repair still use the repository implementation. Counts include rejected RK
// attempts. This wrapper does not change its mathematical operation.
class PositivityMonitor final : public DistributedAdaptiveHyperbolicStageHook2D {
 public:
  explicit PositivityMonitor(const Parameters& p,MPI_Comm comm) :
      limiter_(0.,1.e-8,1.e-10,1.e-12,p.transport=="chapman-enskog"?p.meanRepairTolerance:0.,comm),communicator_(comm) {}
  std::string name() const override { return "ImplosionPositivityMonitor2D"; }
  void apply(const AdaptiveDGSpatialOperator2D& spatial,Field2D& state,
      const ElementGeometryCache2D& geometry,const DistributedLeafDirectory2D& directory) const override {
    const Field2D before=state;
    mpiCollectiveTry(communicator_,"implosion stage positivity",[&] {
      limiter_.apply(spatial,state,geometry,directory);
    });
    for(int e=0;e<state.numElements();++e) {
      bool changed=false;double meanChange=0;
      for(int q=0;q<state.numNodesPerElement();++q) {
        meanChange+=spatial.reference().weights()(q)*geometry.jacobian(q,e)*(state.var(4)(q,e)-before.var(4)(q,e));
        for(int v=0;v<6;++v) changed=changed || state.var(v)(q,e)!=before.var(v)(q,e);
      }
      changedElements+=changed;heliumMeanRedistributed+=std::max(0.,meanChange);
    }
  }
  mutable double changedElements=0,heliumMeanRedistributed=0;
 private:
  DistributedAdaptivePressureEquilibriumPositivityHook2D limiter_;
  MPI_Comm communicator_;
};

struct System {
  Problem problem;
  OrthonormalLegendre2D reference;
  CartesianQuadMesh2D mesh;
  HennemannGassnerShockIndicator2D indicator;
  std::shared_ptr<Equation> equation;
  std::shared_ptr<PressureEquilibriumHLLCFlux2D> flux;
  std::shared_ptr<PositivityMonitor> positivity;
  std::unique_ptr<DistributedAdaptiveDGSolver2D> solver;
  MPI_Comm comm;

  explicit System(const Parameters& p,MPI_Comm communicator) : problem(p),reference(p.degree),
      mesh(-p.halfWidth,p.halfWidth,-p.halfWidth,p.halfWidth,p.nx,p.ny,reference),
      indicator(1.,.001,true,HennemannGassnerVariable2D::kDensityPressure),comm(communicator) {
    equation=std::make_shared<Equation>(problem.equation());
    flux=std::make_shared<PressureEquilibriumHLLCFlux2D>();
    auto boundary=std::make_shared<HyperbolicBoundaryRegistry2D>();
    auto pb=std::make_shared<ParabolicBoundaryRegistry2D>();
    for(const char* name:{"left","right","bottom","top"}) {
      boundary->registerBoundary(name,std::make_shared<RadialReservoirBoundary>(problem));
      pb->registerBoundary(name,std::make_shared<RadialReservoirParabolicBoundary>(problem));
    }
    auto dg=std::make_shared<FluxDifferencingVolumeIntegral2D>(std::make_shared<PressureEquilibriumSplitVolumeFlux2D>());
    auto hg=std::make_shared<VolumeIntegralShockCapturingHG2D>(indicator,dg,flux,dg,SubcellFiniteVolumeReconstruction2D::kFirstOrder);
    auto volume=std::make_shared<PressureEquilibriumVolumeIntegral2D>(hg,PressureEquilibriumThetaVolumeForm2D::kFluxDifferencingSplit);
    AdaptiveDGSpatialOperator2D spatial(reference,equation,flux,boundary,volume);
    std::shared_ptr<AdaptiveBR1ParabolicOperator2D> br1;
    if(problem.viscous()) br1=std::make_shared<AdaptiveBR1ParabolicOperator2D>(reference,
        std::make_shared<Diffusion>(*equation,problem.transport()),pb);
    AMRConfig2D amr;amr.minLevel=0;amr.maxLevel=0;amr.adaptInitialCondition=false;
    positivity=std::make_shared<PositivityMonitor>(p,comm);
    solver=std::make_unique<DistributedAdaptiveDGSolver2D>(mesh,std::move(spatial),amr,
        DistributedAdaptiveTimeScheme2D::kSSPRK3,comm,positivity,br1);
  }

  DistributedAdaptiveAMRState2D initialState() const {
    int rank=0,size=1;
#if DGSEM_USE_MPI
    MPI_Comm_rank(comm,&rank);MPI_Comm_size(comm,&size);
#endif
    const int count=mesh.numElements();
    if(size>count)throw std::invalid_argument("MPI ranks must not exceed nx*ny for this example's positivity hook.");
    const auto owners=makeUniformMortonLeafOwners2D(count,size);
    std::vector<CellId2D> cells;cells.reserve(count);
    int localCount=0;for(int e=0;e<count;++e){cells.push_back(CellId2D::root(e));localCount+=owners[e]==rank;}
    Field2D local(6,reference.numNodes(),localCount);int localElement=0;
    for(int e=0;e<count;++e) if(owners[e]==rank) {
      for(int q=0;q<reference.numNodes();++q) {
        const auto u=problem.initial(mesh.x()(q,e),mesh.y()(q,e));
        for(int v=0;v<6;++v)local.var(v)(q,localElement)=u(v);
      }
      ++localElement;
    }
    // Bootstrap from an owner-local shard through the existing distributed
    // publication API; no checkpoint file or replicated solution is needed.
    auto state=solver->createRestartState(count,std::move(cells),owners,std::move(local));
    positivity->apply(solver->spatialOperator(),state.localSolution(),state.localMesh().ownedGeometry(),state.directory());
    return state;
  }
  Field2D rhs(const DistributedAdaptiveAMRState2D& state,double time) const {
    return problem.viscous()?solver->computeNavierStokesRHS(state,time):solver->computeHyperbolicRHS(state,time);
  }
  double timeStep(const DistributedAdaptiveAMRState2D& state) const {
    const auto& p=problem.parameters();return problem.viscous()?solver->estimateNavierStokesDt(state,p.cfl,p.cflParabolic):
        solver->estimateHyperbolicDt(state,p.cfl);
  }
  int advance(DistributedAdaptiveAMRState2D& state,double time,double& dt,std::size_t step) const {
    const Field2D before=state.localSolution();std::string last;
    for(int attempt=0;attempt<=12;++attempt) {
      try {
        mpiCollectiveTry(comm,"implosion SSPRK3 step",[&] {
          if(problem.viscous())solver->advanceOneStepNavierStokes(state,time,dt,step);
          else solver->advanceOneStepHyperbolic(state,time,dt,step);
        });
        return attempt;
      } catch(const std::runtime_error& error) {
        last=error.what();state.localSolution()=before;
        if(attempt==12)break;
        dt*=.5;
        if(time+dt==time)break;
      }
    }
    throw std::runtime_error("Implosion step failed after rollback and step reductions: "+last);
  }
};

inline State stateAt(const Field2D& u,int q,int e) {
  State value;for(int v=0;v<6;++v)value(v)=u.var(v)(q,e);return value;
}

}  // namespace dgsem::examples::imploding_bubble_2d
