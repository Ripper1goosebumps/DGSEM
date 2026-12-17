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
  auto identical=[](const Field3D& a,const Field3D& b) {
    if(a.numVars()!=b.numVars() || a.numElements()!=b.numElements() || a.numNodesPerElement()!=b.numNodesPerElement())return false;
    for(int v=0;v<a.numVars();++v)if(!(a.var(v).array()==b.var(v).array()).all())return false;
    return true;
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
    model::CenterAssignment3D emptyCore(runtime.hyperbolic(),.005);
    auto constant=runtime.hyperbolic().sample([&](double,double,double)->Eigen::VectorXd{return problem->exterior();});
    const auto constantBefore=constant.values();
    const auto constantAudit=emptyCore.apply(runtime.hyperbolic(),constant);
    require(constantAudit.change.isZero(0) && identical(constant.values(),constantBefore),
        "Center assignment perturbed constant flow or failed on empty ranks");
    if(mpi.size()>1) {
      bool rejectedRadius=false;
      try {model::CenterAssignment3D inconsistent(runtime.hyperbolic(),mpi.rank()==0?.005:.006);}
      catch(const std::exception&){rejectedRadius=true;}
      require(rejectedRadius,"Different center radii were not rejected collectively");
    }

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

    // Independent exhaustive nearest-node oracle on a small replicated ROOT
    // grid. The production core never gathers global nodes or state fields.
    auto centerAnalytic=[&](double x,double y,double z)->Eigen::VectorXd {
      model::State q;q<<0,0,0,0,.9+.1*x,.1+.05*y,3+.2*x-.1*y+.3*z;
      const double rho=q(4)+q(5);q.head<3>()=rho*Eigen::Vector3d(x*(1+.2*y),-y*(1+.1*z),z*(1+.3*x));
      q(3)=100000+.5*q.head<3>().squaredNorm()/rho;return q;
    };
    auto centerForest=discoverDistributedOctForest3D(mixedRoots.topology(),uniformDistributedLeaves3D(8,0,comm),comm);
    h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,mixedRoots,std::move(centerForest),
        setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    auto centerInitial=h->sample(centerAnalytic);h.reset();
    DistributedAdaptiveRuntime3D centerRuntime(setup.recipe,std::move(centerInitial),comm);
    const auto& cop=centerRuntime.hyperbolic();constexpr double rc=.12;
    model::CenterAssignment3D core(cop,rc),disabled(cop,0);
    require(core.targetNodes()>1 && core.quadratureVolume()>0 && core.maximumDonorDistance()>0 &&
        (mpi.size()==1 || core.remoteTargetNodes()>0),"Center donor test did not exercise its mask/remote donors");
    auto assigned=centerRuntime.state(),untouched=assigned;
    const auto disabledAudit=disabled.apply(cop,assigned);
    require(disabledAudit.change.isZero(0) && identical(assigned.values(),untouched.values()),
        "Disabled core changed the numerical state");
    const auto beforeAssignment=cop.integral(assigned);
    const auto localAudit=core.apply(cop,assigned);
    model::CenterStepAudit3D localCore;localCore.change=localAudit.change;localCore.absolute=localAudit.absolute;
    const auto globalCore=model::globalCenterAudit(localCore,comm);
    require((cop.integral(assigned)-beforeAssignment-globalCore.change).cwiseAbs().maxCoeff()<2e-12 &&
        globalCore.absolute.head<6>().norm()>1e-5 && globalCore.absolute(6)>0,
        "Center integral audit or independent-theta change is vacuous/incorrect");
    bool exact=true;const auto& cg=cop.localGeometry().elements();
    for(int e=0;e<cop.numElements();++e)for(int n=0;n<ref.numNodes();++n) {
      const int k=cop.localKnownIndex(e);const Eigen::Vector3d x(cg.x(n,k),cg.y(n,k),cg.z(n,k));
      model::State expected=common::node(untouched.values(),n,e);
      if(x.norm()<rc) {
        double best=std::numeric_limits<double>::infinity();int be=-1,bn=-1;
        const double unit=64*std::numeric_limits<double>::epsilon()*rc*rc;
        for(int de=0;de<mixedRoots.numElements();++de)for(int dn=0;dn<ref.numNodes();++dn) {
          const Eigen::Vector3d dx(mixedRoots.x()(dn,de),mixedRoots.y()(dn,de),mixedRoots.z()(dn,de));
          if(dx.norm()<rc)continue;const double d=(dx-x).squaredNorm();
          if(be<0 || std::floor(d/unit)<std::floor(best/unit) ||
              (std::floor(d/unit)==std::floor(best/unit) && std::pair<int,int>{de,dn}<std::pair<int,int>{be,bn}))
            {best=d;be=de;bn=dn;}
        }
        expected=centerAnalytic(mixedRoots.x()(bn,be),mixedRoots.y()(bn,be),mixedRoots.z()(bn,be));
        const double donorP=problem->equation().pressure(expected),donorT=problem->temperature(expected);
        for(int d=0;d<3;++d)if(std::abs(x(d))<1e-15)expected(d)=0;
        expected(3)=100000+.5*expected.head<3>().squaredNorm()/(expected(4)+expected(5));
        const model::State actual=common::node(assigned.values(),n,e);
        exact=exact && std::abs(problem->equation().pressure(actual)-donorP)<1e-10 &&
            std::abs(problem->temperature(actual)-donorT)<1e-10 &&
            std::abs(core.distance(e,n)-std::sqrt(best))<1e-14;
      }
      exact=exact && (common::node(assigned.values(),n,e)-expected).cwiseAbs().maxCoeff()<1e-10;
    }
    require(exact,"Center donor differs from exhaustive oracle, changes exterior nodes, resets theta or heats mirror nodes");

    // A trial stage can have a negative donor node while its cell mean is
    // admissible. The existing limiter must run before donor copying; reducing
    // dt alone cannot repair a residual roundoff-sized negative platform.
    auto trial=cop.sample(centerAnalytic);
    for(int e=0;e<cop.numElements();++e)for(int n=0;n<ref.numNodes();++n) {
      const int k=cop.localKnownIndex(e);const double r=Eigen::Vector3d(cg.x(n,k),cg.y(n,k),cg.z(n,k)).norm();
      if(r>=rc && r<.151)trial.var(4)(n,e)=-1e-13;
    }
    auto invalidTrial=trial;bool invalidDonor=false;
    try {core.apply(cop,invalidTrial);}catch(const HyperbolicPositivityFailure3D&){invalidDonor=true;}
    require(invalidDonor,"Pre-limiter donor regression did not contain an invalid selected donor");
    const auto trialBefore=cop.integral(trial);
    const auto trialAudit=model::globalCenterAudit(model::assignCenterAndLimit(cop,trial,core,positive),comm);
    double speciesMinimum=0;
    for(int e=0;e<trial.numElements();++e)for(int n=0;n<ref.numNodes();++n)speciesMinimum=std::min({speciesMinimum,trial.var(4)(n,e),trial.var(5)(n,e)});
    require(mpiAllReduceMin(speciesMinimum,comm)>=0 &&
        (cop.integral(trial)-trialBefore-trialAudit.change-trialAudit.positivity).head<6>().cwiseAbs().maxCoeff()<3e-12,
        "Pre-copy donor limiter failed or its integral correction was charged to center assignment");

    // Nontrivial base AND stage projections: the actual SSPRK3 integral
    // identity detects use of RHS weights or omission of the base projection.
    cache=common::snapshotCache(cop,mixedRoots);
    const auto centerBefore=cop.integral(centerRuntime.state());
    const auto centerStep=model::advance(centerRuntime,0,1e-9,positive,cache,setup,*problem,{},&core);
    const model::State centerResidual=cop.integral(centerStep.state)-centerBefore+centerStep.boundary-
        centerStep.source-centerStep.center.change-centerStep.center.positivity;
    require(centerStep.center.calls==4 && centerStep.center.absolute.head<6>().norm()>1e-5 &&
        (centerStep.center.rawAbsolute.array()+1e-13>=centerStep.center.absolute.array()).all() &&
        centerResidual.head<6>().cwiseAbs().maxCoeff()<3e-12,
        "Center SSPRK3 weighted correction does not close on NS evolution");
    centerRuntime.acceptState(centerStep.state);
    std::vector<AMRDecision3D> centerMark(centerRuntime.state().numElements(),AMRDecision3D::kKeep);
    for(int e=0;e<int(centerMark.size());++e)if(centerRuntime.state().layout().cell(e).rootId()==0)centerMark[e]=AMRDecision3D::kRefine;
    auto centerStats=centerRuntime.adapt(centerMark,options);
    require(centerStats.newLeaves==15,"Center cache rebuild test did not adapt");
    bool staleRejected=false;auto staleState=centerRuntime.state();
    try {core.apply(centerRuntime.hyperbolic(),staleState);}
    catch(const std::exception&){staleRejected=true;}
    require(staleRejected,"A stale center donor cache survived AMR/migration");
    model::CenterAssignment3D rebuilt(centerRuntime.hyperbolic(),rc);
    auto rebuiltState=centerRuntime.state();const auto rebuiltBefore=centerRuntime.hyperbolic().integral(rebuiltState);
    const auto rebuiltAudit=model::globalCenterAudit(model::assignCenterAndLimit(centerRuntime.hyperbolic(),rebuiltState,rebuilt,positive),comm);
    require((centerRuntime.hyperbolic().integral(rebuiltState)-rebuiltBefore-rebuiltAudit.change-rebuiltAudit.positivity).head<6>().cwiseAbs().maxCoeff()<3e-12,
        "Center AMR/migration projection lost its audit");

    // Force a typed stage failure with a rapid energy sink, then compare to a
    // clean attempt at exactly the accepted dt. Failed projections must leave
    // neither state changes nor audit entries in the accepted result.
    p.problem="uniform";problem=std::make_shared<model::Problem>(p);
    auto retrySetup=model::discretization(ref,mixedRoots,problem,false);
    const double energy=problem->exterior()(3);
    retrySetup.recipe.source=[energy](const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::Vector3d&,double) {
      Eigen::VectorXd s=Eigen::VectorXd::Zero(7);s(3)=-energy/1e-9;return s;
    };
    auto retryForest=discoverDistributedOctForest3D(mixedRoots.topology(),uniformDistributedLeaves3D(8,0,comm),comm);
    h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,mixedRoots,std::move(retryForest),
        retrySetup.recipe.equation,retrySetup.flux,retrySetup.boundary,retrySetup.recipe.volume,retrySetup.recipe.source,comm);
    auto retryInitial=model::sampleInitial(*h,*problem);h.reset();
    DistributedAdaptiveRuntime3D retryRuntime(retrySetup.recipe,std::move(retryInitial),comm);
    model::CenterAssignment3D retryCore(retryRuntime.hyperbolic(),rc);
    cache=common::snapshotCache(retryRuntime.hyperbolic(),mixedRoots);
    const auto saved=retryRuntime.state();
    const auto retried=model::advance(retryRuntime,0,2e-9,positive,cache,retrySetup,*problem,{},&retryCore);
    const auto clean=model::advance(retryRuntime,0,retried.dt,positive,cache,retrySetup,*problem,{},&retryCore);
    require(retried.rejected>0 && clean.rejected==0 && retried.center.calls==4 &&
        identical(retryRuntime.state().values(),saved.values()) &&
        identical(retried.state.values(),clean.state.values()) &&
        retried.center.change.isApprox(clean.center.change,0) &&
        retried.center.rawAbsolute.isApprox(clean.center.rawAbsolute,0) &&
        retried.center.positivity.isApprox(clean.center.positivity,0),
        "Rejected center assignments leaked into accepted state/audit");
    if(mpi.isRoot())std::cout<<"Wu octant: transport, mirror, sponge, NS budgets; center nearest-node oracle, remote/empty ranks, independent theta, SSPRK3 weights, AMR rebuild and retry rollback passed\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
