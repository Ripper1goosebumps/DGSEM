#pragma once
#include "adaptive_wu_air_sf6_implosion_3d.hpp"
#include "wu_stretched_buffer_3d.hpp"
#include <chrono>
#include <iostream>

namespace dgsem::examples::wu_sf6::buffer_verification {
struct Config {
  int degree=3,mainElements=16,transverseElements=2,bufferElements=12,direction=0;
  double mainLength=.157,bufferLength=1.8,cfl=.12,cflV=.1,endTime=-1,amplitude=1e-4;
  int logInterval=100,maxSteps=1000000;
  std::string problem="pulse",transport="inviscid",outlet="farfield",distribution="geometric";
  bool vtk=false;
  void validate() const {
    if(degree<1 || degree>6 || mainElements<1 || mainElements>4096 || transverseElements<1 ||
        transverseElements>64 || bufferElements<0 || bufferElements>256 || direction<0 || direction>2 ||
        !std::isfinite(mainLength) || mainLength<=0 || !std::isfinite(bufferLength) || bufferLength<0 ||
        !std::isfinite(endTime) || (endTime<0 && endTime!=-1) || !std::isfinite(amplitude) || amplitude<=0 || amplitude>.3 ||
        !std::isfinite(cfl) || cfl<=0 || cfl>1 || !std::isfinite(cflV) || cflV<=0 || cflV>1 ||
        logInterval<0 || maxSteps<1 || (problem!="uniform" && problem!="pulse" && problem!="compression") ||
        (transport!="inviscid" && transport!="chapman-enskog") || (outlet!="farfield" && outlet!="pressure"))
      throw std::invalid_argument("Invalid stretched buffer verification configuration");
    bufferAxis(mainLength,mainElements,bufferElements,bufferLength,distribution);
    if(1LL*(mainElements+bufferElements)*transverseElements*transverseElements>1000000)
      throw std::invalid_argument("Verification root count exceeds one million");
  }
};
struct Metrics {
  double rhoMin=0,rhoMax=0,pMin=0,pMax=0,tMin=0,tMax=0,uniformError=0;
  double incoming=0,incomingMain=0,outgoing=0;
};
struct Result {
  Metrics final;
  State balance=State::Zero();
  double time=0,mainExitTime=0,incomingPeak=0,incomingMainAfterExit=0,initialIncoming=0;
  std::uint64_t steps=0,rejected=0;
};
inline Result run(const Config& c,MPI_Comm comm,const std::filesystem::path& output={},std::ostream* log=nullptr) {
  adaptiveMPICollectiveTry3D(comm,"Buffer verification options",[&]{c.validate();});
  const int rank=amr_mpi3d::rank(comm);const auto started=std::chrono::steady_clock::now();
  const auto elapsed=[&]{return std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();};
  Parameters parameters;parameters.problem="uniform";parameters.sponge=false;parameters.transport=c.transport;
  parameters.stretchedBuffer=c.bufferElements>0;
  parameters.length=c.mainLength;parameters.radius=.4*c.mainLength;
  auto problem=std::make_shared<Problem>(parameters);
  const State background=problem->exterior();const double rho0=problem->equation().density(background);
  const double p0=problem->equation().pressure(background),gamma=1+1/background(6);
  const double a0=std::sqrt(gamma*p0/rho0),impedance=rho0*a0;
  const double center=.35*c.mainLength,width=.15*c.mainLength;
  const double end=c.endTime<0?1.3*(c.mainLength+c.bufferLength-center+width)/a0:c.endTime;
  Result result;result.mainExitTime=(c.mainLength-center+width)/a0;
  OrthonormalLegendre3D ref(c.degree);
  BufferRootMesh3D roots;
  std::array<int,3> counts{{c.transverseElements,c.transverseElements,c.transverseElements}};
  counts[c.direction]=c.mainElements;
  for(int d=0;d<3;++d)roots.axes[d]=bufferAxis(c.mainLength,counts[d],
      d==c.direction?c.bufferElements:0,d==c.direction?c.bufferLength:0.,c.distribution);
  for(int d=0;d<3;++d)for(std::size_t i=1;i<roots.axes[d].size();++i)
    roots.largestSpacing[d]=std::max(roots.largestSpacing[d],roots.axes[d][i]-roots.axes[d][i-1]);
  const auto& normalAxis=roots.axes[c.direction];
  if(c.bufferElements>1)roots.growth[c.direction]=(normalAxis[c.mainElements+2]-normalAxis[c.mainElements+1])/
      (normalAxis[c.mainElements+1]-normalAxis[c.mainElements]);
  roots.mesh=std::make_unique<UnstructuredHexMesh3D>(CartesianHexMeshGenerator3D::buildTopology(
      roots.axes[0],roots.axes[1],roots.axes[2],ref.numFaceNodes()),ref);
  auto setup=discretization(ref,*roots.mesh,problem,false);
  setup.boundary=std::make_shared<HyperbolicBoundaryRegistry3D>();
  auto parabolicBoundary=std::make_shared<ParabolicBoundaryRegistry3D>();
  setup.recipe.boundary=setup.boundary;setup.recipe.parabolicBoundary=parabolicBoundary;
  const std::array<const char*,6> names{{"left","right","bottom","top","back","front"}};
  for(int f=0;f<6;++f) {
    if(f==2*c.direction+1) {
      auto pair=c.outlet=="farfield"?makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(Eigen::VectorXd(background)):
          makePressureOutflowPressureEquilibriumNSBoundary3D(p0,[background](const Eigen::Vector3d&,double)->Eigen::VectorXd{return background;});
      pair.registerBoundary(names[f],*setup.boundary,*parabolicBoundary);
    }else {
      setup.boundary->registerBoundary(names[f],std::make_shared<PressureEquilibriumSlipWallBoundary3D>());
      parabolicBoundary->registerBoundary(
          names[f],std::make_shared<PressureEquilibriumSymmetryParabolicBoundary3D>());
    }
  }
  auto forest=discoverDistributedOctForest3D(roots.mesh->topology(),uniformDistributedLeaves3D(roots.mesh->numElements(),0,comm),comm);
  auto h=std::make_unique<DistributedAdaptiveDGSpatialOperator3D>(ref,*roots.mesh,std::move(forest),
      setup.recipe.equation,setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
  auto initial=h->sample([&](double x,double y,double z)->Eigen::VectorXd {
    const Eigen::Vector3d point(x,y,z);const double s=(point(c.direction)-center)/width;
    const double shape=std::abs(s)<1?std::pow(std::cos(.5*pi*s),4):0.;
    const double factor=1+(c.problem=="uniform"?0:c.amplitude*shape);
    const double rho=rho0*std::pow(factor,1/gamma),a=a0*std::pow(factor,(gamma-1)/(2*gamma));
    State q=background;q(4)=rho;q(5)=0;q.head<3>().setZero();q(c.direction)=rho*2*(a-a0)/(gamma-1);
    q(3)=p0*factor*q(6)+.5*q.head<3>().squaredNorm()/rho;return q;
  });h.reset();
  DistributedAdaptiveRuntime3D runtime(setup.recipe,std::move(initial),comm);
  DistributedAdaptivePressureEquilibriumPositivityHook3D positive({},1e-7);
  auto state=runtime.state();positive.apply(runtime.hyperbolic(),state);runtime.acceptState(std::move(state));
  const auto cache=mechanics::snapshotCache(runtime.hyperbolic(),*roots.mesh);
  const State baseline=runtime.hyperbolic().integral(runtime.state());State boundary=State::Zero();
  const double eps=128*std::numeric_limits<double>::epsilon()*std::max(end,1e-9);
  std::ofstream history;
  adaptiveMPICollectiveTry3D(comm,"Buffer verification output",[&]{if(rank==0) {
    std::ostringstream description;
    description<<std::setprecision(17)<<"DGSEM 3D stretched-buffer MPI verification\nProblem: "<<c.problem
      <<"; direction="<<c.direction<<"; degree="<<c.degree<<"; MPI ranks="<<amr_mpi3d::size(comm)
      <<"\nTransport: "<<c.transport<<"; pressure-equilibrium seven-variable NS; center assignment OFF; damping OFF"
      <<"\nGrid: main="<<c.mainElements<<", buffer="<<c.bufferElements<<", transverse="<<c.transverseElements
      <<"; main length="<<c.mainLength<<", buffer length="<<c.bufferLength
      <<", distribution="<<c.distribution<<", first_width_ratio="<<roots.growth[c.direction]
      <<"\nElements: "<<roots.mesh->numElements()<<"; dofs="<<1ULL*roots.mesh->numElements()*ref.numNodes()*7
      <<"\nBackground: rho="<<rho0<<", p="<<p0<<", T="<<problem->temperature(background)
      <<", theta="<<background(6)<<", velocity=(0,0,0), sound speed="<<a0
      <<"\nOutlet: "<<c.outlet<<", actual far face at "<<normalAxis.back()<<"; matched BR1; other faces mirror"
      <<"\nPacket: relative pressure amplitude="<<(c.problem=="uniform"?0:c.amplitude)<<", center="<<center<<", half-width="<<width
      <<"\nTime span: [0,"<<decimal(end)<<"]; estimated main exit="<<decimal(result.mainExitTime)
      <<"\nDiagnostics: A-=abs(dp-Z0*u_normal)/(2*p0*amplitude), A+ analog; monitor every accepted step"
      <<"\nA- includes initialization, mesh, nonlinear and boundary effects; not a pure reflection coefficient"
      <<"\nCSV: time/steps/rho,p,T ranges/A+/A-/main A-/post-main-exit peak/six-variable balance/dt/retries/wall time"
      <<"\nFinal profile: separate element-side LGL values, transverse quadrature averages"
      <<"\nNo exact-error/convergence judgement; no automatic physical PASS/FAIL\n";
    if(log)*log<<description.str()<<std::flush;
    if(!output.empty()) {
      std::filesystem::create_directories(output);std::ofstream info(output/"parameters.txt");info<<description.str();
      if(!info)throw std::runtime_error("Cannot write buffer verification parameters");
      writeBufferAxes(output/"buffer_grid_axes.csv",roots,counts);
      history.open(output/"buffer_history.csv");
      history<<"sample,time,steps,degree,mpi_ranks,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,uniform_error,incoming_max,incoming_main_max,outgoing_max,incoming_peak,incoming_main_after_exit_peak,dt,rejected_attempts,wall_time";
      for(const char* v:{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_SF6"})history<<",balance_"<<v;
      history<<'\n';if(!history)throw std::runtime_error("Cannot open buffer history");
    }
  }});
  auto observe=[&] {
    Metrics m;m.rhoMin=m.pMin=m.tMin=std::numeric_limits<double>::infinity();
    m.rhoMax=m.pMax=m.tMax=-m.rhoMin;
    const auto& op=runtime.hyperbolic();const auto& g=op.localGeometry().elements();
    adaptiveMPICollectiveTry3D(comm,"Buffer wave observation",[&] {
      for(int e=0;e<op.numElements();++e)for(int n=0;n<ref.numNodes();++n) {
        const State q=mechanics::node(runtime.state().values(),n,e);const double rho=q(4)+q(5),p=problem->equation().pressure(q),t=problem->temperature(q);
        const double un=q(c.direction)/rho,minus=std::abs(p-p0-impedance*un)/(2*p0*c.amplitude),plus=std::abs(p-p0+impedance*un)/(2*p0*c.amplitude);
        const int k=op.localKnownIndex(e);const double x=c.direction==0?g.x(n,k):c.direction==1?g.y(n,k):g.z(n,k);
        m.rhoMin=std::min(m.rhoMin,rho);m.rhoMax=std::max(m.rhoMax,rho);m.pMin=std::min(m.pMin,p);m.pMax=std::max(m.pMax,p);
        m.tMin=std::min(m.tMin,t);m.tMax=std::max(m.tMax,t);m.incoming=std::max(m.incoming,minus);m.outgoing=std::max(m.outgoing,plus);
        if(x<=c.mainLength)m.incomingMain=std::max(m.incomingMain,minus);
        for(int v=0;v<7;++v)m.uniformError=std::max(m.uniformError,std::abs(q(v)-background(v))/std::max(1.,std::abs(background(v))));
      }
    });
    m.rhoMin=mpiAllReduceMin(m.rhoMin,comm);m.pMin=mpiAllReduceMin(m.pMin,comm);m.tMin=mpiAllReduceMin(m.tMin,comm);
    m.rhoMax=mpiAllReduceMax(m.rhoMax,comm);m.pMax=mpiAllReduceMax(m.pMax,comm);m.tMax=mpiAllReduceMax(m.tMax,comm);
    m.incoming=mpiAllReduceMax(m.incoming,comm);m.outgoing=mpiAllReduceMax(m.outgoing,comm);
    m.incomingMain=mpiAllReduceMax(m.incomingMain,comm);m.uniformError=mpiAllReduceMax(m.uniformError,comm);
    if(c.problem!="uniform")m.uniformError=std::numeric_limits<double>::quiet_NaN();
    result.incomingPeak=std::max(result.incomingPeak,m.incoming);
    if(result.time>=result.mainExitTime)result.incomingMainAfterExit=std::max(result.incomingMainAfterExit,m.incomingMain);
    result.final=m;
  };
  auto report=[&](const char* sample,double dt) {
    result.balance=runtime.hyperbolic().integral(runtime.state())-baseline+boundary;
    const double seconds=mpiAllReduceMax(elapsed(),comm);const auto& m=result.final;
    adaptiveMPICollectiveTry3D(comm,"Buffer history",[&]{if(rank==0) {
      if(log)*log<<sample<<": time = "<<decimal(result.time)<<", steps = "<<result.steps
        <<", rho_range = ["<<m.rhoMin<<','<<m.rhoMax<<"], p_range = ["<<m.pMin<<','<<m.pMax
        <<"], T_range = ["<<m.tMin<<','<<m.tMax<<"], incoming_main = "<<m.incomingMain
        <<", incoming_main_after_exit_peak = "<<result.incomingMainAfterExit<<", energy_balance = "<<result.balance(3)<<", wall_time = "<<seconds<<" s\n"<<std::flush;
      if(history.is_open()) {
        history<<sample<<','<<decimal(result.time)<<','<<result.steps<<','<<c.degree<<','<<amr_mpi3d::size(comm)<<','<<std::setprecision(17)
          <<m.rhoMin<<','<<m.rhoMax<<','<<m.pMin<<','<<m.pMax<<','<<m.tMin<<','<<m.tMax<<','<<m.uniformError<<','<<m.incoming<<','<<m.incomingMain<<','<<m.outgoing
          <<','<<result.incomingPeak<<','<<result.incomingMainAfterExit<<','<<dt<<','<<result.rejected<<','<<seconds;
        for(int v=0;v<6;++v)history<<','<<result.balance(v);history<<'\n';history.flush();
        if(!history)throw std::runtime_error("Cannot write buffer history");
      }
    }});
  };
  observe();result.initialIncoming=result.incomingPeak;report("Initial",0);
  double lastDt=0;
  while(result.time<end-eps) {
    if(result.steps>=std::uint64_t(c.maxSteps))throw std::runtime_error("Buffer verification maximum steps reached");
    const double dh=runtime.hyperbolic().estimateHyperbolicDt(runtime.state(),c.cfl);
    const double dv=c.transport=="inviscid"?std::numeric_limits<double>::infinity():runtime.parabolic()->estimateParabolicDt(runtime.state(),c.cflV);
    auto step=advance(runtime,result.time,std::min({dh,dv,end-result.time}),positive,cache,setup,*problem,{});
    lastDt=step.dt;boundary+=step.boundary;result.rejected+=step.rejected;runtime.acceptState(std::move(step.state));
    result.time+=lastDt;if(std::abs(result.time-end)<=eps)result.time=end;++result.steps;
    observe();if(c.logInterval && result.steps%std::uint64_t(c.logInterval)==0 && result.time<end-eps)report("Progress",lastDt);
  }
  report("Final",lastDt);
  if(!output.empty()) {
    const auto& op=runtime.hyperbolic();const auto& g=op.localGeometry().elements();const int np=c.degree+1;
    const int sampleCount=int(normalAxis.size()-1)*np;
    Eigen::VectorXd profile=Eigen::VectorXd::Zero(sampleCount*8);
    adaptiveMPICollectiveTry3D(comm,"Buffer transverse profile",[&] {
      const int nx=int(roots.axes[0].size())-1,ny=int(roots.axes[1].size())-1;
      for(int e=0;e<op.numElements();++e) {
        const int root=int(op.layout().cell(e).rootId());const int r=c.direction==0?root%nx:c.direction==1?(root/nx)%ny:root/(nx*ny);
        int stride=1;for(int d=0;d<c.direction;++d)stride*=np;
        for(int n=0;n<ref.numNodes();++n) {
          const int s=r*np+(n/stride)%np;const State q=mechanics::node(runtime.state().values(),n,e);
          const double weight=ref.weights()(n)*op.ownedJacobians()(n,e),rho=q(4)+q(5);
          Eigen::Matrix<double,8,1> row;row<<1,rho,problem->equation().pressure(q),problem->temperature(q),q(c.direction)/rho,q(5)/rho,q(6),problem->closureError(q);
          profile.segment<8>(8*s)+=weight*row;
        }
      }
    });profile=mechanics::globalVector(profile,comm);
    adaptiveMPICollectiveTry3D(comm,"Buffer final profile output",[&]{if(rank==0) {
      std::ofstream out(output/"buffer_final_profile.csv");out<<"normal_element,lgl_node,coordinate,in_buffer,rho,pressure,temperature,normal_velocity,Y_SF6,theta,closure_relative\n"<<std::setprecision(17);
      for(int e=0;e<int(normalAxis.size()-1);++e)for(int n=0;n<np;++n) {
        const double x=.5*((1-ref.rNodes()(n))*normalAxis[e]+(1+ref.rNodes()(n))*normalAxis[e+1]);
        const int s=e*np+n;out<<e<<','<<n<<','<<x<<','<<(e>=c.mainElements);
        for(int j=1;j<8;++j)out<<','<<profile(8*s+j)/profile(8*s);out<<'\n';
      }
      if(!out)throw std::runtime_error("Cannot write buffer final profile");
    }});
    if(c.vtk) {
      auto fields=plotField(op,runtime.state(),*problem);
      writeDistributedAdaptiveSolutionVtu3D(output/"buffer_final.pvtu",op,fields,plotNames(),result.time,runtime.meshRevision());
    }
  }
  return result;
}
} // namespace dgsem::examples::wu_sf6::buffer_verification
