#include "examples/3d/navier_stokes/adaptive_wu_air_sf6_implosion_3d.hpp"
#include <iostream>

int main(int argc,char** argv) {
  using namespace dgsem;
  namespace model=examples::wu_sf6;
  namespace common=examples::adaptive_shock_bubble;
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  auto require=[&](bool good,const char* message) {
    if(mpiAllReduceMin(good?1.:0.,comm)==0)throw std::runtime_error(message);
  };
  try {
    model::Parameters p;p.projectionDepth=0;
    model::Problem physics(p);
    require(std::abs(physics.densityRatio()-3.29447537512)<1e-10 &&
        std::abs(physics.pressureRatio()-5.46446281823)<1e-10,
        "Wu stationary-driver ratios differ from equations 2.7c,d");
    for(double y:{0.,.2,1.}) {
      const auto q=physics.equilibrium(y,p.pressure,p.temperature);
      const auto w=physics.diffusion()->gradientVariables(q);
      const auto t=physics.diffusion()->transportProperties(w);
      require(std::abs(physics.temperature(q)-298)<1e-11 &&
          std::abs(physics.equation().pressure(q)-23000)<1e-9 &&
          std::abs(physics.closureError(q))<1e-14 &&
          t.dynamicViscosity>0 && t.thermalConductivity>0 &&
          t.speciesDiffusivities.minCoeff()>0,
          "Air/SF6 equilibrium/Chapman-Enskog endpoints are invalid");
    }
    require(std::abs(physics.initial(Eigen::Vector3d::Zero())(5)-1.355794338)<1e-9 &&
        physics.initial(Eigen::Vector3d::Constant(p.length)).head<3>().isZero(0),
        "Incorrect quiescent heavy interior or nonzero initial driver velocity");
    const Eigen::Vector3d point(.034,.051,.067);
    bool mirrored=true;
    for(int bits=0;bits<8;++bits) {
      auto x=point;for(int d=0;d<3;++d)if(bits&(1<<d))x(d)=-x(d);
      mirrored=mirrored && std::abs(physics.radiusAt(x)-physics.radiusAt(point))<1e-15;
    }
    require(mirrored && std::isfinite(physics.radiusAt({0,0,.1})),
        "Octant perturbation mirror/pole handling failed");
    require(std::abs(physics.sigma({.2,.18,.18})-p.sigmaMaximum()/3)<1e-9 &&
        physics.sigma({.18,.18,.18})<1e-30 &&
        std::abs(physics.sigma({.19,.18,.18})-p.sigmaMaximum()/24)<1e-9,
        "Cubic sponge dimensional scaling is incorrect");
    const auto mixed=physics.equilibrium(.2,p.pressure,p.temperature);
    require(physics.source(mixed,{.2,.2,.2})(6)==0 &&
        physics.source(physics.exterior(),{.2,.2,.2}).isZero(0),
        "Sponge resets independent theta or has a nonstationary target");

    // Constitutive mirror test with arbitrary orientation and anisotropic G:
    // scalar normal derivatives and shear vanish, normal stress is retained.
    const auto diffusion=physics.diffusion();
    auto w=diffusion->gradientVariables(mixed);w.segment<3>(1)<<1,-2,.5;
    Eigen::MatrixXd gradient(w.size(),3);
    for(int row=0;row<w.size();++row)gradient.row(row)<<.7+row,-.2*row,1.1-row;
    PressureEquilibriumSymmetryParabolicBoundary3D symmetry;
    ParabolicFaceGeometry3D face;face.outwardNormal=Eigen::Vector3d(1,2,-3).normalized();
    const auto normal=face.outwardNormal;
    const auto trace=symmetry.boundaryGradientVariables(*diffusion,face,w,0);
    const auto flux=symmetry.normalViscousFlux(*diffusion,face,w,gradient.col(0),gradient.col(1),gradient.col(2),0);
    const Eigen::Matrix3d g=gradient.block<3,3>(1,0);
    const double mu=diffusion->transportProperties(w).dynamicViscosity;
    const double traction=mu*(2*normal.dot(g*normal)-(2./3)*g.trace());
    require(std::abs(trace.segment<3>(1).dot(normal))<1e-14 &&
        (flux.head<3>()-traction*normal).norm()<1e-14 &&
        std::abs(traction)>1e-8 && flux.tail(4).isZero(0),
        "NS mirror incorrectly removes normal viscous stress or leaks heat/species");
    face.outwardNormal=-normal;
    const auto opposite=symmetry.normalViscousFlux(*diffusion,face,w,gradient.col(0),gradient.col(1),gradient.col(2),0);
    require((opposite+flux).norm()<1e-14,"Mirror viscous flux lost normal orientation");

    // Includes ranks with zero owned elements when run on three ranks.
    p.problem="uniform";
    auto problem=std::make_shared<model::Problem>(p);
    OrthonormalLegendre3D ref(2);
    CartesianHexMesh3D roots(0,.2,0,.2,0,.2,1,1,1,ref);
    auto setup=model::discretization(ref,roots,problem,false);
    auto forest=discoverDistributedOctForest3D(roots.topology(),uniformDistributedLeaves3D(1,0,comm),comm);
    auto h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,roots,std::move(forest),
        setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    ShockBubbleInitialSamplingAudit3D audit;
    auto initial=model::sampleInitial(*h,*problem,&audit);h.reset();
    require(audit.relativeMeanResidual<1e-13,"Conservative octant sampler failed its mean audit");
    DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(initial),comm);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive({},1e-7);
    auto cache=common::snapshotCache(runtime.hyperbolic(),roots);
    auto step=model::advance(runtime,0,1e-9,positive,cache,setup,*problem,{});
    runtime.acceptState(std::move(step.state));
    auto analysis=model::analyze(runtime.hyperbolic(),runtime.state(),*problem,cache,1,4,.157);
    require(analysis.uniformError<1e-13 && analysis.symmetryVelocity<1e-12,
        "Paired NS symmetry/farfield/sponge does not preserve uniform quiescent flow");

    // Analytic polynomial with independent theta survives refine/coarsen.
    auto analytic=[&](double x,double y,double z)->Eigen::VectorXd {
      auto q=problem->equilibrium(.1+.1*x/.2,p.pressure,p.temperature);
      q(3)=1.02*problem->exterior()(3);q(4)=.9+.1*x;q(5)=.1+.05*y;
      q(6)=3+.2*x-.1*y+.3*z;return q;
    };
    runtime.acceptState(runtime.hyperbolic().sample(analytic));
    const auto baseline=runtime.hyperbolic().integral(runtime.state());
    DistributedAMROptions3D options;options.maximumLevel=1;
    auto stats=runtime.adapt(std::vector<AMRDecision3D>(runtime.state().numElements(),AMRDecision3D::kRefine),options);
    require(stats.newLeaves==8 && stats.requestedRefinedParents==1,"Octant refinement did not occur");
    const auto& op=runtime.hyperbolic();const auto& geo=op.localGeometry().elements();double error=0;
    for(int e=0;e<op.numElements();++e)for(int n=0;n<ref.numNodes();++n) {
      const int k=op.localKnownIndex(e);
      error=std::max(error,std::abs(runtime.state().var(6)(n,e)-analytic(geo.x(n,k),geo.y(n,k),geo.z(n,k))(6)));
    }
    require(mpiAllReduceMax(error,comm)<1e-12,"AMR reconstructed independent theta from composition");
    runtime.adapt(std::vector<AMRDecision3D>(runtime.state().numElements(),AMRDecision3D::kCoarsen),options);
    require((runtime.hyperbolic().integral(runtime.state())-baseline).cwiseAbs().maxCoeff()<1e-11,
        "Octant AMR transfer lost the seven integrated variables");

    // Nonzero volume source after runtime rebuild: independent stage-weighted
    // boundary/source accounting must close on actual NS evolution.
    cache=common::snapshotCache(runtime.hyperbolic(),roots);
    const auto sourceBefore=common::globalVector(model::localSourceIntegral(runtime.hyperbolic(),runtime.state(),*problem),comm);
    require(sourceBefore.head(6).norm()>1,"Sponge budget test has a vacuous zero source");
    const auto before=runtime.hyperbolic().integral(runtime.state());
    step=model::advance(runtime,0,2e-9,positive,cache,setup,*problem,{});
    require(step.source.head<6>().norm()>1e-8 && step.source(6)==0,
        "Accepted RK stages omitted the conservative sponge source");
    runtime.acceptState(std::move(step.state));
    const Eigen::VectorXd residual=runtime.hyperbolic().integral(runtime.state())-before+step.boundary-step.source;
    bool balanced=true;for(int v=0;v<6;++v)balanced=balanced && std::abs(residual(v))<2e-13*std::max(1.,std::abs(before(v)));
    require(balanced,"NS stage boundary/source budget does not close after AMR rebuild");

    // A genuine coarse/fine octant forest and independent initial cell means.
    p.problem="implosion";p.projectionDepth=1;
    problem=std::make_shared<model::Problem>(p);
    CartesianHexMesh3D mixedRoots(0,.2,0,.2,0,.2,2,2,2,ref);
    setup=model::discretization(ref,mixedRoots,problem,false);
    forest=discoverDistributedOctForest3D(mixedRoots.topology(),uniformDistributedLeaves3D(8,0,comm),comm);
    h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,mixedRoots,std::move(forest),
        setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    initial=model::sampleInitial(*h,*problem,&audit);h.reset();
    require(audit.relativeMeanResidual<1e-13 && audit.targetIntegral(5)>0,
        "Implosion Gauss-mean fitting lost partial SF6 mass");
    DistributedAdaptiveRuntime3D mixedRuntime(setup.recipe,std::move(initial),comm);
    std::vector<AMRDecision3D> mark(mixedRuntime.state().numElements(),AMRDecision3D::kKeep);
    for(int e=0;e<int(mark.size());++e)if(mixedRuntime.state().layout().cell(e).rootId()==7)mark[e]=AMRDecision3D::kRefine;
    stats=mixedRuntime.adapt(mark,options);
    require(stats.newLeaves==15,"NS budget test did not create a nonconforming forest");
    cache=common::snapshotCache(mixedRuntime.hyperbolic(),mixedRoots);
    const auto mixedBefore=mixedRuntime.hyperbolic().integral(mixedRuntime.state());
    auto mixedStep=model::advance(mixedRuntime,0,1e-9,positive,cache,setup,*problem,{});
    mixedRuntime.acceptState(std::move(mixedStep.state));
    const Eigen::VectorXd mixedResidual=mixedRuntime.hyperbolic().integral(mixedRuntime.state())-mixedBefore+mixedStep.boundary-mixedStep.source;
    balanced=true;for(int v=0;v<6;++v)balanced=balanced && std::abs(mixedResidual(v))<3e-13*std::max(1.,std::abs(mixedBefore(v)));
    require(balanced,"Coarse/fine NS boundary/source budget does not close");
    if(mpi.isRoot())std::cout<<"Wu octant: driver, air/SF6 transport, mirror parity/normal traction, cubic sponge, uniform NS, empty ranks, independent theta, AMR transfer and source budgets passed\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
