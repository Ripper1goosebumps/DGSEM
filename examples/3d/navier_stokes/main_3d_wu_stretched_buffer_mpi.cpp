#include "wu_buffer_verification_3d.hpp"
#include <map>

int main(int argc,char** argv) {
  using namespace dgsem;namespace verify=examples::wu_sf6::buffer_verification;
  MPIEnvironment mpi(argc,argv);
  try {
    verify::Config c;std::string output="docs/results/3d/navier_stokes/wu_stretched_buffer_mpi";
    std::map<std::string,std::string> options;
    auto real=[](const std::string& s){std::size_t n=0;const double x=std::stod(s,&n);if(n!=s.size() || !std::isfinite(x))throw std::invalid_argument("Expected finite real");return x;};
    auto integer=[](const std::string& s){std::size_t n=0;const int x=std::stoi(s,&n);if(n!=s.size())throw std::invalid_argument("Expected integer");return x;};
    adaptiveMPICollectiveTry3D(mpi.communicator(),"Buffer CLI",[&] {
      for(int i=1;i<argc;++i) {
        const std::string a=argv[i];
        if(a=="--help")continue;
        const auto pos=a.find('=');
        if(a.rfind("--",0)!=0 || pos==std::string::npos || !options.emplace(a.substr(2,pos-2),a.substr(pos+1)).second)
          throw std::invalid_argument("Use each --key=value once");
      }
      for(const auto& [k,v]:options) {
        if(k=="problem")c.problem=v;
        else if(k=="degree")c.degree=integer(v);
        else if(k=="main-elements")c.mainElements=integer(v);
        else if(k=="transverse-elements")c.transverseElements=integer(v);
        else if(k=="buffer-elements")c.bufferElements=integer(v);
        else if(k=="main-length")c.mainLength=real(v);
        else if(k=="buffer-length")c.bufferLength=real(v);
        else if(k=="buffer-distribution")c.distribution=v;
        else if(k=="direction"){if(v!="x" && v!="y" && v!="z")throw std::invalid_argument("direction: x/y/z");c.direction=v=="x"?0:v=="y"?1:2;}
        else if(k=="amplitude")c.amplitude=real(v);
        else if(k=="transport")c.transport=v;
        else if(k=="outlet")c.outlet=v;
        else if(k=="t-end")c.endTime=real(v);
        else if(k=="cfl")c.cfl=real(v);
        else if(k=="cfl-parabolic")c.cflV=real(v);
        else if(k=="log-interval")c.logInterval=integer(v);
        else if(k=="max-steps")c.maxSteps=integer(v);
        else if(k=="vtk"){if(v!="true" && v!="false")throw std::invalid_argument("vtk: true/false");c.vtk=v=="true";}
        else if(k=="output-dir")output=v;
        else throw std::invalid_argument("Unknown buffer option --"+k);
      }
      if(c.problem=="compression" && !options.count("amplitude"))c.amplitude=.1;
      if(output.empty())throw std::invalid_argument("Output directory is empty");
      c.validate();
    });
    for(int i=1;i<argc;++i)if(std::string(argv[i])=="--help") {
      if(mpi.isRoot())std::cout<<"Independent stretched Cartesian buffer MPI verification, center OFF, damping OFF\n"
        <<"--problem=uniform|pulse|compression --degree=3 --main-elements=16 --transverse-elements=2\n"
        <<"--main-length=0.157 --buffer-length=1.8 --buffer-elements=12 --buffer-distribution=geometric|linear --direction=x|y|z\n"
        <<"--amplitude=0.0001 (compression default 0.1) --outlet=farfield|pressure\n"
        <<"--transport=inviscid|chapman-enskog --t-end=-1 (automatic outgoing-packet window)\n"
        <<"--cfl=0.12 --cfl-parabolic=0.1 --log-interval=100 --max-steps=1000000 --vtk=false --output-dir=PATH\n"
        <<"Use --buffer-elements=0 --buffer-length=0 for the same main grid with its outlet at the join.\n";
      return 0;
    }
    const auto result=verify::run(c,mpi.communicator(),output,mpi.isRoot()?&std::cout:nullptr);
    if(mpi.isRoot())std::cout<<"Completed stretched buffer verification at time = "<<examples::wu_sf6::decimal(result.time)
      <<", steps = "<<result.steps<<", rejected = "<<result.rejected<<"\nOutput directory: "<<output<<'\n';
    return 0;
  }catch(const std::exception& e){std::cerr<<"rank "<<mpi.rank()<<": "<<e.what()<<'\n';return 1;}
}
