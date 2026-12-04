#pragma once

#include "imploding_shock_bubble_2d.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace dgsem::examples::imploding_bubble_2d {

enum Quantity { kRho,kU,kV,kPressure,kTemperature,kY,kX,kTheta,kClosure,
  kRadialVelocity,kTangentialVelocity,kVorticity,kDensityGradient,kAir,kHelium,kAlpha,kQuantities };
inline const std::array<const char*,kQuantities> quantityNames{{"rho","u","v","pressure","temperature",
  "Y_He","X_He","theta","pressure_closure_relative","radial_velocity","tangential_velocity",
  "vorticity_z","density_gradient","rho_air","rho_He","hg_alpha"}};

struct NodalData {
  std::array<Eigen::MatrixXd,kQuantities> values;
};
inline NodalData nodalData(const System& system,const DistributedAdaptiveAMRState2D& state) {
  NodalData d;const auto& u=state.localSolution();const auto& g=state.localMesh().ownedGeometry();
  for(auto& m:d.values)m.resize(u.numNodesPerElement(),u.numElements());
  const auto& eq=system.problem.equation();
  const auto alpha=system.indicator.computeAlphaDistributedAdaptive(system.reference,
      state.localMesh().connectivity(),eq,u,state.directory(),state.traceExchange());
  mpiCollectiveTry(system.comm,"implosion nodal diagnostics",[&] {
    for(int e=0;e<u.numElements();++e) {
      for(int q=0;q<u.numNodesPerElement();++q) {
        const auto s=stateAt(u,q,e);const double rho=eq.density(s),p=eq.pressure(s),x=g.x(q,e),y=g.y(q,e),r=std::hypot(x,y);
        const double vx=eq.velocityX(s),vy=eq.velocityY(s);
        d.values[kRho](q,e)=rho;d.values[kU](q,e)=vx;d.values[kV](q,e)=vy;
        d.values[kPressure](q,e)=p;d.values[kTemperature](q,e)=eq.temperature(s);
        d.values[kY](q,e)=s(4)/rho;d.values[kX](q,e)=system.problem.moleFraction(s);
        d.values[kTheta](q,e)=s(5);d.values[kClosure](q,e)=eq.pressureClosureMismatch(s)/p;
        d.values[kRadialVelocity](q,e)=r>0?(vx*x+vy*y)/r:0.;
        d.values[kTangentialVelocity](q,e)=r>0?(-vx*y+vy*x)/r:0.;
        d.values[kAir](q,e)=s(3);d.values[kHelium](q,e)=s(4);d.values[kAlpha](q,e)=alpha(e);
      }
      const auto& dr=system.reference.differentiationMatrixR();const auto& ds=system.reference.differentiationMatrixS();
      const Eigen::VectorXd uy=(dr*d.values[kU].col(e)).array()*g.ry.col(e).array()+(ds*d.values[kU].col(e)).array()*g.sy.col(e).array();
      const Eigen::VectorXd vx=(dr*d.values[kV].col(e)).array()*g.rx.col(e).array()+(ds*d.values[kV].col(e)).array()*g.sx.col(e).array();
      d.values[kVorticity].col(e)=vx-uy;
      const Eigen::VectorXd rr=dr*d.values[kRho].col(e),rs=ds*d.values[kRho].col(e);
      const Eigen::ArrayXd rx=rr.array()*g.rx.col(e).array()+rs.array()*g.sx.col(e).array();
      const Eigen::ArrayXd ry=rr.array()*g.ry.col(e).array()+rs.array()*g.sy.col(e).array();
      d.values[kDensityGradient].col(e)=(rx.square()+ry.square()).sqrt();
    }
  });
  return d;
}

// Tensor-product Lagrange evaluation. Fixed Cartesian roots have a unique
// owner even when a sample falls on a DG interface (choose the +x/+y trace).
inline Eigen::VectorXd lagrangeWeights(const Eigen::VectorXd& nodes,double x) {
  Eigen::VectorXd w(nodes.size());
  for(int i=0;i<nodes.size();++i) {
    double v=1.;for(int j=0;j<nodes.size();++j)if(i!=j)v*=(x-nodes(j))/(nodes(i)-nodes(j));w(i)=v;
  }
  return w;
}

struct InterfaceDiagnostics {
  int valid=0,multiple=0;
  double mean=std::numeric_limits<double>::quiet_NaN(),minimum=mean,maximum=mean,cosine=mean,sine=mean,amplitude=mean;
  std::vector<double> radii;
  std::vector<int> crossings;
};

class RaySampler {
 public:
  struct Sample { int local=0,index=0;Eigen::VectorXd weight; };
  RaySampler(const System& system,const DistributedAdaptiveAMRState2D& state) : p_(system.problem.parameters()),comm_(system.comm) {
    std::vector<int> local(p_.nx*p_.ny,-1);
    for(const auto& leaf:state.directory().localRecords())local.at(leaf.cell.rootId())=leaf.ownerLocalIndex;
    const double hx=2*p_.halfWidth/p_.nx,hy=2*p_.halfWidth/p_.ny;const int n=system.reference.numNodes1D();
    for(int a=0;a<p_.angles;++a)for(int j=0;j<p_.radialSamples;++j) {
      const double angle=2*pi*a/p_.angles,r=p_.analysisRadius*j/(p_.radialSamples-1);
      const double x=r*std::cos(angle),y=r*std::sin(angle);
      const int ix=std::clamp(int(std::floor((x+p_.halfWidth)/hx)),0,p_.nx-1);
      const int iy=std::clamp(int(std::floor((y+p_.halfWidth)/hy)),0,p_.ny-1),e=local[ix+p_.nx*iy];
      if(e<0)continue;
      const auto wx=lagrangeWeights(system.reference.nodes1D(),2*((x+p_.halfWidth)/hx-ix)-1);
      const auto wy=lagrangeWeights(system.reference.nodes1D(),2*((y+p_.halfWidth)/hy-iy)-1);
      Sample sample;sample.local=e;sample.index=a*p_.radialSamples+j;sample.weight.resize(n*n);
      for(int v=0;v<n;++v)for(int u=0;u<n;++u)sample.weight(u+n*v)=wx(u)*wy(v);
      samples_.push_back(std::move(sample));
    }
  }
  // rho,p,T,ur,Y_He,X_He,theta; nodal diagnostics interpolated for analysis,
  // never fed back to the time integrator or used as a reference solution.
  Eigen::MatrixXd sample(const NodalData& data) const {
    Eigen::MatrixXd local=Eigen::MatrixXd::Zero(7,p_.angles*p_.radialSamples);
    constexpr int fields[]={kRho,kPressure,kTemperature,kRadialVelocity,kY,kX,kTheta};
    for(const auto& s:samples_)for(int v=0;v<7;++v)local(v,s.index)=s.weight.dot(data.values[fields[v]].col(s.local));
#if DGSEM_USE_MPI
    Eigen::MatrixXd global(local.rows(),local.cols());
    MPI_Allreduce(local.data(),global.data(),static_cast<int>(local.size()),MPI_DOUBLE,MPI_SUM,comm_);return global;
#else
    return local;
#endif
  }
  InterfaceDiagnostics interface(const Eigen::MatrixXd& rays) const {
    InterfaceDiagnostics d;const double nan=std::numeric_limits<double>::quiet_NaN();
    d.radii.assign(p_.angles,nan);d.crossings.assign(p_.angles,0);
    double sum=0,cosine=0,sine=0,minimum=p_.analysisRadius,maximum=0;
    for(int a=0;a<p_.angles;++a) {
      double outer=nan;
      for(int j=1;j<p_.radialSamples;++j) {
        const double left=rays(5,a*p_.radialSamples+j-1),right=rays(5,a*p_.radialSamples+j);
        if((left>=.5 && right<.5)||(left<.5 && right>=.5)) {
          ++d.crossings[a];
          if(left>=.5 && right<.5)outer=p_.analysisRadius*(j-1+(left-.5)/(left-right))/(p_.radialSamples-1);
        }
      }
      if(d.crossings[a]>1)++d.multiple;
      d.radii[a]=outer;
      if(std::isfinite(outer)) {
        ++d.valid;sum+=outer;minimum=std::min(minimum,outer);maximum=std::max(maximum,outer);
        const double phase=2*pi*p_.mode*a/p_.angles+p_.phase;
        cosine+=outer*std::cos(phase);sine+=outer*std::sin(phase);
      }
    }
    // A Fourier coefficient from an incomplete angular set is misleading.
    if(d.valid==p_.angles) {
      d.mean=sum/p_.angles;d.minimum=minimum;d.maximum=maximum;
      d.cosine=2*cosine/p_.angles;d.sine=2*sine/p_.angles;d.amplitude=std::hypot(d.cosine,d.sine);
    }
    return d;
  }
 private:
  Parameters p_;MPI_Comm comm_;std::vector<Sample> samples_;
};

struct Diagnostics {
  Eigen::Matrix<double,5,1> integrals=Eigen::Matrix<double,5,1>::Zero(); // mx,my,E,air,He
  std::array<double,3> minimum{{1.e300,1.e300,1.e300}},maximum{{-1.e300,-1.e300,-1.e300}};
  double closure=0,area=0,mixedArea=0,meanAlpha=0,alphaMax=0,absVorticity=0,enstrophy=0;
  double heliumX=0,heliumY=0,yMin=1,yMax=0,limited=0,redistributed=0,fallback=0;
};
inline Diagnostics analyze(const System& system,const DistributedAdaptiveAMRState2D& state,const NodalData& data) {
  Diagnostics d;const auto& g=state.localMesh().ownedGeometry();
  for(int e=0;e<state.localSolution().numElements();++e) {
    d.meanAlpha+=data.values[kAlpha](0,e);d.alphaMax=std::max(d.alphaMax,data.values[kAlpha](0,e));
    for(int q=0;q<system.reference.numNodes();++q) {
      const double w=system.reference.weights()(q)*g.jacobian(q,e),he=data.values[kHelium](q,e),x=data.values[kX](q,e);
      d.integrals+=w*stateAt(state.localSolution(),q,e).head<5>();
      for(int j=0;j<3;++j) {
        const int v=j==0?kRho:j==1?kPressure:kTemperature;
        d.minimum[j]=std::min(d.minimum[j],data.values[v](q,e));d.maximum[j]=std::max(d.maximum[j],data.values[v](q,e));
      }
      d.yMin=std::min(d.yMin,data.values[kY](q,e));d.yMax=std::max(d.yMax,data.values[kY](q,e));
      d.closure=std::max(d.closure,std::abs(data.values[kClosure](q,e)));
      d.area+=w*x;d.mixedArea+=w*4*x*(1-x);d.heliumX+=w*he*g.x(q,e);d.heliumY+=w*he*g.y(q,e);
      if(std::hypot(g.x(q,e),g.y(q,e))<=system.problem.parameters().analysisRadius) {
        const double omega=data.values[kVorticity](q,e);
        d.absVorticity+=w*std::abs(omega);d.enstrophy+=.5*w*omega*omega;
      }
    }
  }
  for(int v=0;v<5;++v)d.integrals(v)=mpiAllReduceSum(d.integrals(v),system.comm);
  for(int j=0;j<3;++j){d.minimum[j]=mpiAllReduceMin(d.minimum[j],system.comm);d.maximum[j]=mpiAllReduceMax(d.maximum[j],system.comm);}
  for(double* value:{&d.area,&d.mixedArea,&d.heliumX,&d.heliumY,&d.meanAlpha,&d.absVorticity,&d.enstrophy})*value=mpiAllReduceSum(*value,system.comm);
  d.meanAlpha/=state.numGlobalLeaves();d.closure=mpiAllReduceMax(d.closure,system.comm);d.alphaMax=mpiAllReduceMax(d.alphaMax,system.comm);
  d.yMin=mpiAllReduceMin(d.yMin,system.comm);d.yMax=mpiAllReduceMax(d.yMax,system.comm);
  if(d.integrals(4)>0){d.heliumX/=d.integrals(4);d.heliumY/=d.integrals(4);}
  d.limited=mpiAllReduceSum(system.positivity->changedElements,system.comm);
  d.redistributed=mpiAllReduceSum(system.positivity->heliumMeanRedistributed,system.comm);
  d.fallback=mpiAllReduceSum(double(system.flux->fallbackCount()),system.comm);
  return d;
}

inline void historyHeader(std::ostream& out) {
  out<<"time_s,steps,dt_s,rejected_attempts,rho_min,rho_max,pressure_min,pressure_max,temperature_min,temperature_max,"
    "helium_mass_per_length,helium_mass_relative_change,total_mass_change_per_length,energy_change_per_length,"
    "helium_centroid_x,helium_centroid_y,helium_area_proxy,equivalent_radius,mixed_area_proxy,"
    "interface_valid_angles,interface_multiple_crossing_angles,interface_radius_mean,interface_radius_min,interface_radius_max,"
    "mode_cosine,mode_sine,mode_amplitude,mode_cosine_over_a0,mode_amplitude_over_radius,pressure_closure_relative_max,Y_He_min,Y_He_max,"
    "abs_vorticity_integral,enstrophy,hg_alpha_mean,hg_alpha_max,positivity_changed_elements,"
    "helium_mean_redistributed_per_length,hllc_fallbacks,wall_time_s\n";
}
inline void historyRow(std::ostream& out,const Parameters& p,const Diagnostics& d,const Diagnostics& initial,
    const InterfaceDiagnostics& shape,double time,std::size_t steps,double dt,std::size_t retries,double wall) {
  out<<std::fixed<<std::setprecision(12)<<time<<','<<steps<<','<<dt<<','<<retries<<std::scientific;
  for(int j=0;j<3;++j)out<<','<<d.minimum[j]<<','<<d.maximum[j];
  out<<','<<d.integrals(4)<<','<<(d.integrals(4)/initial.integrals(4)-1)
    <<','<<(d.integrals(3)+d.integrals(4)-initial.integrals(3)-initial.integrals(4))
    <<','<<d.integrals(2)-initial.integrals(2)<<','<<d.heliumX<<','<<d.heliumY<<','<<d.area<<','<<std::sqrt(d.area/pi)
    <<','<<d.mixedArea<<','<<shape.valid<<','<<shape.multiple<<','<<shape.mean<<','<<shape.minimum<<','<<shape.maximum
    <<','<<shape.cosine<<','<<shape.sine<<','<<shape.amplitude<<','<<(p.amplitude>0?shape.cosine/p.amplitude:std::numeric_limits<double>::quiet_NaN())
    <<','<<shape.amplitude/shape.mean<<','<<d.closure<<','<<d.yMin<<','<<d.yMax<<','<<d.absVorticity<<','<<d.enstrophy<<','<<d.meanAlpha<<','<<d.alphaMax
    <<','<<d.limited<<','<<d.redistributed<<','<<d.fallback<<','<<wall<<'\n';out.flush();
  if(!out)throw std::runtime_error("Failed to write implosion history.");
}

inline std::string snapshotStem(int index) {
  std::ostringstream out;out<<"imploding_bubble_"<<std::setw(4)<<std::setfill('0')<<index;return out.str();
}
inline std::string rankStem(int rank) {
  std::ostringstream out;out<<"_rank"<<std::setw(5)<<std::setfill('0')<<rank;return out.str();
}
inline void writeSnapshot(const std::filesystem::path& dir,const System& system,
    const DistributedAdaptiveAMRState2D& state,const NodalData& data,const Eigen::MatrixXd& rays,
    const InterfaceDiagnostics& shape,double time,int index,int rank,int ranks,bool csv,bool vtk) {
  const std::string stem=snapshotStem(index),piece=stem+rankStem(rank);const auto& p=system.problem.parameters();
  const auto& g=state.localMesh().ownedGeometry();const int nq=system.reference.numNodes(),ne=state.localSolution().numElements();
  mpiCollectiveTry(system.comm,"implosion snapshot pieces",[&] {
    if(csv) {
      std::ofstream out(dir/(piece+".csv"));out<<std::setprecision(17)<<"time_s,rank,global_element,node,x_m,y_m";
      for(const char* name:quantityNames)out<<','<<name;out<<'\n';
      for(const auto& leaf:state.directory().localRecords())for(int q=0;q<nq;++q) {
        const int e=leaf.ownerLocalIndex;
        out<<std::fixed<<std::setprecision(12)<<time<<','<<rank<<','<<leaf.cell.rootId()<<','<<q<<std::scientific<<std::setprecision(17)<<','<<g.x(q,e)<<','<<g.y(q,e);
        for(const auto& m:data.values)out<<','<<m(q,e);out<<'\n';
      }
      out.close();if(!out)throw std::runtime_error("Snapshot CSV write failed: "+piece);
    }
    if(vtk) {
      const int n=system.reference.numNodes1D(),cells=ne*(n-1)*(n-1);
      std::ofstream out(dir/(piece+".vtu"));
      out<<std::setprecision(17)<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\"><UnstructuredGrid>\n"
        <<"<FieldData><DataArray type=\"Float64\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"ascii\">"<<time<<"</DataArray></FieldData>\n"
        <<"<Piece NumberOfPoints=\""<<nq*ne<<"\" NumberOfCells=\""<<cells<<"\"><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";
      for(int e=0;e<ne;++e)for(int q=0;q<nq;++q)out<<g.x(q,e)<<' '<<g.y(q,e)<<" 0\n";
      out<<"</DataArray></Points><Cells><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
      for(int e=0;e<ne;++e)for(int j=0;j<n-1;++j)for(int i=0;i<n-1;++i) {
        const int a=e*nq+i+n*j;out<<a<<' '<<a+1<<' '<<a+n+1<<' '<<a+n<<'\n';
      }
      out<<"</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";
      for(int c=1;c<=cells;++c)out<<4*c<<' ';
      out<<"</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
      for(int c=0;c<cells;++c)out<<"9 ";out<<"</DataArray></Cells><PointData>\n";
      for(int v=0;v<kQuantities;++v) {
        out<<"<DataArray type=\"Float64\" Name=\""<<quantityNames[v]<<"\" format=\"ascii\">\n";
        for(int e=0;e<ne;++e)for(int q=0;q<nq;++q)out<<data.values[v](q,e)<<' ';
        out<<"</DataArray>\n";
      }
      out<<"</PointData></Piece></UnstructuredGrid></VTKFile>\n";
      out.close();if(!out)throw std::runtime_error("VTU write failed: "+piece);
    }
  });
  mpiCollectiveTry(system.comm,"implosion snapshot index",[&] {
    if(rank!=0)return;
    if(csv) {
      std::ofstream out(dir/(stem+"_manifest.csv"));out<<"time_s,rank,file\n";
      for(int r=0;r<ranks;++r)out<<std::fixed<<std::setprecision(12)<<time<<','<<r<<','<<stem+rankStem(r)+".csv"<<'\n';
      out.close();if(!out)throw std::runtime_error("Snapshot manifest write failed.");
    }
    if(vtk) {
      std::ofstream out(dir/(stem+".pvtu"));out<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\"><PUnstructuredGrid GhostLevel=\"0\"><PPointData>\n";
      for(const char* name:quantityNames)out<<"<PDataArray type=\"Float64\" Name=\""<<name<<"\"/>\n";
      out<<"</PPointData><PPoints><PDataArray type=\"Float64\" NumberOfComponents=\"3\"/></PPoints>\n";
      for(int r=0;r<ranks;++r)out<<"<Piece Source=\""<<stem+rankStem(r)+".vtu"<<"\"/>\n";
      out<<"</PUnstructuredGrid></VTKFile>\n";out.close();if(!out)throw std::runtime_error("PVTU write failed.");
    }
    std::ofstream out(dir/(stem+"_interface.csv"));
    out<<"time_s,angle_rad,initial_radius_m,radius_m,crossings,x_m,y_m\n";
    for(int a=0;a<p.angles;++a) {
      const double angle=2*pi*a/p.angles,r=shape.radii[a];
      out<<std::fixed<<std::setprecision(12)<<time<<std::scientific<<std::setprecision(17)<<','<<angle<<','<<system.problem.interfaceRadius(angle)
        <<','<<r<<','<<shape.crossings[a]<<','<<r*std::cos(angle)<<','<<r*std::sin(angle)<<'\n';
    }
    out.close();if(!out)throw std::runtime_error("Interface CSV write failed.");
    std::ofstream ray(dir/(stem+"_rays.csv"));ray<<"time_s,angle_rad,radius_m,rho,pressure,temperature,radial_velocity,Y_He,X_He,theta\n";
    for(int a=0;a<p.angles;++a)for(int j=0;j<p.radialSamples;++j) {
      ray<<std::fixed<<std::setprecision(12)<<time<<std::scientific<<std::setprecision(17)<<','<<2*pi*a/p.angles<<','<<p.analysisRadius*j/(p.radialSamples-1);
      for(int v=0;v<7;++v)ray<<','<<rays(v,a*p.radialSamples+j);ray<<'\n';
    }
    ray.close();if(!ray)throw std::runtime_error("Ray CSV write failed.");
  });
}

}  // namespace dgsem::examples::imploding_bubble_2d
