#include "examples/3d/navier_stokes/wu_implosion_diagnostics_3d.hpp"
#include <iostream>

int main(int argc,char** argv) {
  using namespace dgsem;namespace model=examples::wu_sf6;
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  auto require=[&](bool good,const char* message){if(mpiAllReduceMin(good?1.:0.,comm)==0)throw std::runtime_error(message);};
  try {
    const auto g=geometricBufferAxis3D(0,.157,8,12,1.8),a=linearWidthBufferAxis3D(0,.157,8,12,1.8);
    bool axis=g.size()==a.size() && g.back()==a.back() && a[8]==.157 && std::abs(a[9]-a[8]-.157/8)<1e-16;
    const double increment=(a[10]-a[9])-(a[9]-a[8]);
    for(int j=10;j<int(a.size());++j)axis=axis && a[j]>a[j-1] && std::abs(((a[j]-a[j-1])-(a[j-1]-a[j-2]))-increment)<2e-15;
    require(axis && std::abs(a[12]-g[12])>.001,"Linear-width distribution lost join, monotonicity, extent or distinct spacing");
    model::ImplosionDiagnosticConfig3D config;config.radialPoints=33;config.angularDegree=2;config.volumeDegree=2;
    Eigen::MatrixXd profile=Eigen::MatrixXd::Zero(201,5);
    for(int j=0;j<201;++j){profile(j,0)=1;profile(j,1)=1;profile(j,2)=1;profile(j,3)=j<=100?1:0;}
    model::RadialWaveTracker3D tracker(config,.14,.001);
    auto row=tracker.update(0,profile,1000,{{.14,.2,0,.001,-1},{.13,.1,0,.001,1}});
    require(row.inwardStatus==1 && row.outwardStatus==-1 && !std::isfinite(tracker.reshock().time),"Outgoing wave fabricated before center approach");
    row=tracker.update(.00001,profile,10000,{{.09,.2,.1,.001,-1}});
    require(tracker.firstImpact().lower==0 && tracker.firstImpact().upper==.00001 && std::isfinite(tracker.firstImpact().time),"Initial shock/interface crossing lacks a bracket");
    row=tracker.update(.00002,profile,10000,{{.015,.2,.1,.001,-1},{.01,.2,.1,.001,1}});
    require(std::isfinite(tracker.focusTime()) && row.outwardStatus==1,"Center gate did not start outward compression tracking");
    row=tracker.update(.00003,profile,10000,{{.11,.2,.1,.001,1}});
    require(tracker.reshock().lower==.00002 && tracker.reshock().upper==.00003 && tracker.reshock().time>.00002 && tracker.reshock().time<.00003,"Reshock crossing or its uncertainty interval is wrong");
    model::RadialWaveTracker3D ambiguous(config,.14,.001);
    row=ambiguous.update(0,profile,1000,{{.139,.2,.1,.001,-1},{.141,.2,.1,.001,-1}});
    require(row.inwardStatus==2 && !std::isfinite(row.inward),"Ambiguous waves silently selected");
    require(model::radialCompressionCandidates(profile,.001,1000,config,true).empty(),"Uniform pressure produced a wave");
    profile.bottomRows(100).col(1).array()+=1;
    require(model::radialCompressionCandidates(profile,.001,1000,config,false).empty() &&
        model::radialCompressionCandidates(profile,.001,1000,config,true).size()==1,"Pressure-only initial seed confused with a moving compression");
    profile.bottomRows(100).col(4).array()-=1;
    const auto candidates=model::radialCompressionCandidates(profile,.001,1000,config,false);
    require(candidates.size()==1 && candidates[0].direction==-1,"Pressure/velocity compression direction is wrong");

    // Probe ownership at root and child faces, edges, origin, and stretched
    // outer roots. Repeat after repartition and a genuine coarse/fine change.
    OrthonormalLegendre3D ref(2);auto roots=model::rootMesh(ref,.157,{{2,2,2}},2,.4,"linear");
    model::Parameters p;p.problem="uniform";p.sponge=false;p.stretchedBuffer=true;p.length=.157;
    auto physics=std::make_shared<model::Problem>(p);auto setup=model::discretization(ref,*roots.mesh,physics,false);
    auto forest=discoverDistributedOctForest3D(roots.mesh->topology(),uniformDistributedLeaves3D(roots.mesh->numElements(),0,comm),comm);
    auto op=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,*roots.mesh,std::move(forest),setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    const auto q=physics->exterior();auto state=op->sample([&](double,double,double)->Eigen::VectorXd{return q;});op.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(state),comm);
    model::ImplosionDiagnostics3D diagnostics(config,roots,*physics,1,.3);
    diagnostics.observe(runtime.hyperbolic(),runtime.state(),runtime.meshRevision(),0,0);
    const double pressure=physics->equation().pressure(q);
    for(double mean:diagnostics.pressureMean())require(std::abs(mean/pressure-1)<2e-14,"Fixed-ball quadrature does not reproduce constant pressure");
    require(!std::isfinite(diagnostics.rows()[0].inward) && !std::isfinite(diagnostics.tracker().reshock().time),"Uniform flow fabricated shock/reshock diagnostics");
    std::vector<AMRDecision3D> marks(runtime.state().numElements(),AMRDecision3D::kKeep);
    for(int e=0;e<int(marks.size());++e)if(runtime.state().layout().cell(e).rootId()==0)marks[e]=AMRDecision3D::kRefine;
    DistributedAMROptions3D options;options.maximumLevel=1;options.repartition=true;
    require(runtime.adapt(marks,options).newLeaves==71,"Probe test did not create coarse/fine faces");
    diagnostics.observe(runtime.hyperbolic(),runtime.state(),runtime.meshRevision(),1e-8,1);
    for(int c=0;c<8;++c)require((diagnostics.profile(c).col(1).array()/pressure-1).abs().maxCoeff()<3e-14,"AMR or MPI probe ownership altered constant pressure");
    // Linear derived pressure must be sampled exactly by convex LGL stencils,
    // including in the unequal outer roots (not just the uniform main cube).
    runtime.acceptState(runtime.hyperbolic().sample([&](double x,double,double)->Eigen::VectorXd{return physics->equilibrium(0,pressure*(1+.2*x),298);}));
    diagnostics.observe(runtime.hyperbolic(),runtime.state(),runtime.meshRevision(),2e-8,2);
    bool linear=true;
    for(int j=0;j<config.radialPoints;++j)linear=linear && std::abs(diagnostics.profile(1)(j,1)/pressure-(1+.2*.3*j/(config.radialPoints-1)))<4e-14;
    require(linear,"Fixed ray stencils do not preserve a linear primitive field through stretched/coarse-fine roots");
    if(mpi.isRoot())std::cout<<"Wu diagnostics: distributions, fixed-ball quadrature, MPI ownership/cache rebuild, compression tracking, ambiguity and event brackets passed\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
