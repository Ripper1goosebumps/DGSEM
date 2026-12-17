#include "examples/3d/navier_stokes/wu_buffer_verification_3d.hpp"
#include <iostream>

int main(int argc,char** argv) {
  using namespace dgsem;namespace model=examples::wu_sf6;
  namespace verify=model::buffer_verification;
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  auto require=[&](bool good,const char* message){if(mpiAllReduceMin(good?1.:0.,comm)==0)throw std::runtime_error(message);};
  try {
    const auto axis=geometricBufferAxis3D(0,.157,256,44,1.8);
    const double h=.157/256,growth=(axis[258]-axis[257])/(axis[257]-axis[256]);
    bool spacing=axis.size()==301 && axis[256]==.157 && axis.back()==.157+1.8 && growth>1;
    spacing=spacing && std::abs(axis[257]-axis[256]-h)<1e-16;
    for(int i=258;i<301;++i)spacing=spacing && std::abs((axis[i]-axis[i-1])/(axis[i-1]-axis[i-2])-growth)<2e-12;
    require(spacing,"Geometric axis changed main spacing, join, extent or growth");
    for(int mode=0;mode<4;++mode) {
      bool rejected=false;
      try {
        if(mode==0)geometricBufferAxis3D(0,1,2,3,.1);
        if(mode==1)geometricBufferAxis3D(0,1,2,1,1.);
        if(mode==2)CartesianHexMeshGenerator3D::buildTopology(std::vector<double>{0,1,1},{0,1},{0,1},4);
        if(mode==3)CartesianHexMeshGenerator3D::buildTopology(std::vector<double>{0,std::numeric_limits<double>::infinity()},{0,1},{0,1},4);
      }catch(const std::exception&){rejected=true;}
      require(rejected,"Invalid stretched mesh silently accepted");
    }

    // Unequal root widths in all axes, nonconforming descendants, nonzero
    // physical NS transport and independent off-equilibrium theta.
    OrthonormalLegendre3D ref(2);
    const std::vector<double> x{0,.1,.2,.4,.8},y{0,.2,.7},z{-.1,0,.2};
    UnstructuredHexMesh3D roots(CartesianHexMeshGenerator3D::buildTopology(x,y,z,ref.numFaceNodes()),ref);
    bool geometry=true;
    for(int e=0;e<roots.numElements();++e) {
      const int i=e%4,j=(e/4)%2,k=e/8;const double jac=(x[i+1]-x[i])*(y[j+1]-y[j])*(z[k+1]-z[k])/8;
      geometry=geometry && roots.jacobians().col(e).minCoeff()>0 &&
          (roots.jacobians().col(e).array()-jac).abs().maxCoeff()<1e-15;
    }
    require(geometry,"Rectilinear roots are not positive affine boxes");
    model::Parameters p;p.problem="uniform";p.sponge=false;
    auto physics=std::make_shared<model::Problem>(p);
    model::State q=physics->equilibrium(.3,23000,298);q(3)*=1.04;q(6)*=1.04;
    auto setup=model::discretization(ref,roots,physics,false);
    setup.boundary=std::make_shared<HyperbolicBoundaryRegistry3D>();
    auto pb=std::make_shared<ParabolicBoundaryRegistry3D>();
    for(const char* name:{"left","right","bottom","top","back","front"})
      makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(Eigen::VectorXd(q)).registerBoundary(name,*setup.boundary,*pb);
    setup.recipe.boundary=setup.boundary;setup.recipe.parabolicBoundary=pb;
    auto forest=discoverDistributedOctForest3D(roots.topology(),uniformDistributedLeaves3D(roots.numElements(),0,comm),comm);
    auto op=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,roots,std::move(forest),
        setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    auto u=op->sample([&](double,double,double)->Eigen::VectorXd{return q;});op.reset();
    DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(u),comm);
    require(std::abs(runtime.hyperbolic().domainVolume()-.8*.7*.3)<1e-14,"Stretched domain volume is incorrect");
    const auto baseline=runtime.hyperbolic().integral(runtime.state());
    DistributedAMROptions3D options;options.maximumLevel=1;
    std::vector<AMRDecision3D> marks(runtime.state().numElements(),AMRDecision3D::kKeep);
    for(int e=0;e<int(marks.size());++e)if(runtime.state().layout().cell(e).rootId()==0)marks[e]=AMRDecision3D::kRefine;
    const auto stats=runtime.adapt(marks,options);
    require(stats.newLeaves==23,"Stretched AMR test lacks a true coarse/fine join");
    auto cache=model::mechanics::snapshotCache(runtime.hyperbolic(),roots);
    DistributedAdaptivePressureEquilibriumPositivityHook3D positive({},1e-7);
    auto step=model::advance(runtime,0,1e-8,positive,cache,setup,*physics,{});
    runtime.acceptState(std::move(step.state));
    double error=0;
    for(int e=0;e<runtime.state().numElements();++e)for(int n=0;n<ref.numNodes();++n)for(int v=0;v<7;++v)
      error=std::max(error,std::abs(runtime.state().var(v)(n,e)-q(v))/std::max(1.,std::abs(q(v))));
    const model::State residual=runtime.hyperbolic().integral(runtime.state())-baseline+step.boundary;
    require(mpiAllReduceMax(error,comm)<1e-12 && residual.head<6>().cwiseAbs().maxCoeff()<1e-10,
        "Nonuniform affine AMR/BR1/farfield loses uniform state or flux balance");

    verify::Config c;c.degree=2;c.mainElements=2;c.transverseElements=1;c.bufferElements=2;
    c.mainLength=1;c.bufferLength=1.5;c.endTime=1e-7;c.problem="uniform";c.transport="chapman-enskog";c.logInterval=0;
    for(int d=0;d<3;++d) {
      c.direction=d;const auto uniform=verify::run(c,comm);
      require(uniform.steps>0 && uniform.final.uniformError<1e-12,"Stretched farfield uniform NS failed in a coordinate direction");
    }
    c.problem="pulse";const auto viscousPacket=verify::run(c,comm);
    require(viscousPacket.final.pMin>0 && viscousPacket.final.tMin>0 &&
        viscousPacket.balance.head<6>().cwiseAbs().maxCoeff()<1e-7,
        "Nonconstant NS packet loses its stretched-domain boundary budget");
    c.problem="uniform";
    c.mainElements=1;c.bufferElements=0;c.bufferLength=0;
    require(verify::run(c,comm).final.uniformError<1e-12,"Buffer verification fails on empty MPI ranks");

    // Tiny full propagation check, not a production implosion. The packet
    // leaves the main grid but cannot yet return from the far face.
    c.problem="pulse";c.transport="inviscid";c.mainElements=8;c.bufferElements=3;c.bufferLength=1.5;
    c.amplitude=1e-4;c.endTime=1.1/std::sqrt(1.4*physics->equation().pressure(physics->exterior())/physics->equation().density(physics->exterior()));
    for(int d=0;d<3;++d) {
      c.direction=d;const auto pulse=verify::run(c,comm);
      require(pulse.time>pulse.mainExitTime && pulse.steps>5 && pulse.final.outgoing>1e-3 &&
          pulse.incomingMainAfterExit<.01 && pulse.final.pMin>0 && pulse.final.tMin>0,
          "Packet did not cross the stretched join or generated excessive incoming waves in this regression");
      if(mpi.isRoot())std::cout<<"Buffer packet direction "<<d<<": steps="<<pulse.steps<<", initial A-="<<pulse.initialIncoming
        <<", post-exit main A- peak="<<pulse.incomingMainAfterExit<<'\n';
    }
    auto linear=c;linear.direction=0;linear.distribution="linear";
    const auto linearPulse=verify::run(linear,comm);
    require(linearPulse.time>linearPulse.mainExitTime && linearPulse.incomingMainAfterExit<.01 &&
        linearPulse.final.outgoing>1e-3 && linearPulse.final.pMin>0 && linearPulse.final.tMin>0,
        "Packet failed to cross the linear-width stretched join");
    auto far=c;far.direction=0;far.endTime=-1;
    const auto transmitted=verify::run(far,comm);
    require(transmitted.time>transmitted.mainExitTime && transmitted.final.outgoing<.2 &&
        transmitted.incomingPeak<.01 && transmitted.final.pMin>0,
        "Packet failed to leave the actual remote farfield or generated excessive returning waves");
    if(mpi.isRoot())std::cout<<"Remote-face transmission: steps="<<transmitted.steps
      <<", incoming peak="<<transmitted.incomingPeak<<", remaining outgoing="<<transmitted.final.outgoing<<'\n';
    c.direction=0;c.bufferElements=0;c.bufferLength=0;c.outlet="pressure";
    const auto reflection=verify::run(c,comm);
    require(reflection.incomingMainAfterExit>.05,"Incoming-wave detector missed a known pressure-outlet reflection");
    if(mpi.isRoot())std::cout<<"Pressure-outlet positive control, post-exit main A- peak="<<reflection.incomingMainAfterExit<<'\n';
    c.outlet="farfield";c.bufferElements=3;c.bufferLength=1.5;c.problem="compression";c.amplitude=.1;
    const auto compression=verify::run(c,comm);
    require(compression.steps>5 && compression.final.pMin>0 && compression.final.tMin>0 &&
        std::isfinite(compression.incomingMainAfterExit),"Finite-amplitude packet failed in the stretched buffer");
    if(mpi.isRoot())std::cout<<"Stretched buffer: axis closure, root metrics, coarse/fine NS, theta, MPI, uniform state, wave crossing and positive reflection control passed\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
