#pragma once
#include "pullin_air_helium_implosion_3d.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace dgsem::examples::pullin_implosion {
inline std::string decimal(double time) {
  std::ostringstream out;out<<std::fixed<<std::setprecision(17)<<time;auto s=out.str();
  while(s.size()>1 && s.back()=='0')s.pop_back();if(s.back()=='.')s+='0';return s;
}
struct BackgroundRange {double temperatureMinimum=std::numeric_limits<double>::infinity(),temperatureMaximum=0,
    entropyMinimum=std::numeric_limits<double>::infinity(),entropyMaximum=0;};
inline BackgroundRange backgroundRange(const Problem& problem,double time) {
  BackgroundRange range;const auto& p=problem.parameters();const auto& e=problem.equation();
  const double upstreamDensity=p.pressure/(p.gasAir()*p.temperature),rs=problem.backgroundRadius(time);
  for(int i=0;i<=512;++i) {
    const double r=rs+(std::sqrt(3.)*p.halfWidth-rs)*i/512;
    const State q=problem.background({r,0,0},time);const double temperature=e.temperature(q);
    const double entropy=e.pressure(q)/p.pressure*std::pow(upstreamDensity/e.density(q),p.gammaAir);
    range.temperatureMinimum=std::min(range.temperatureMinimum,temperature);range.temperatureMaximum=std::max(range.temperatureMaximum,temperature);
    range.entropyMinimum=std::min(range.entropyMinimum,entropy);range.entropyMaximum=std::max(range.entropyMaximum,entropy);
  }
  return range;
}
inline constexpr int plotVariables=20;
inline const std::vector<std::string> plotNames{
  "density","velocity_x","velocity_y","velocity_z","pressure","temperature","Y_He","X_He","theta",
  "rho_air","rho_helium","closure_relative","alpha","vorticity_x","vorticity_y","vorticity_z",
  "vorticity_magnitude","mu","kappa","D_He"};
inline Eigen::Matrix<double,plotVariables,1> plotValues(const Problem& p,const State& q,
    const Eigen::VectorXd& dx,const Eigen::VectorXd& dy,const Eigen::VectorXd& dz,double alpha) {
  const auto& e=p.equation();const auto velocity=e.velocity(q);
  const Eigen::Vector3d omega(dy(3)-dz(2),dz(1)-dx(3),dx(2)-dy(1));
  const auto properties=p.diffusion()->transportProperties(p.diffusion()->gradientVariables(q));
  Eigen::Matrix<double,plotVariables,1> v;
  v<<e.density(q),velocity,e.pressure(q),e.temperature(q),e.massFractions(q)(1),p.moleFraction(q),
      e.theta(q),q(4),q(5),e.pressureClosureMismatch(q)/e.pressure(q),alpha,omega,omega.norm(),
      properties.dynamicViscosity,properties.thermalConductivity,properties.speciesDiffusivities(1);return v;
}
inline Field3D plotField(const Problem& p,const Field3D& u,const ParabolicGradient3D& gradient,const Eigen::VectorXd& alpha) {
  Field3D field(plotVariables,u.numNodesPerElement(),u.numElements());
  for(int e=0;e<u.numElements();++e)for(int q=0;q<u.numNodesPerElement();++q) {
    const auto v=plotValues(p,stateAt(u,q,e),columnAt(gradient.dWdx(),q,e),columnAt(gradient.dWdy(),q,e),columnAt(gradient.dWdz(),q,e),alpha(e));
    for(int a=0;a<plotVariables;++a)field.var(a)(q,e)=v(a);
  }
  return field;
}

struct Diagnostics {
  Budget integral=Budget::Zero(),rate=Budget::Zero(),outward=Budget::Zero();
  Eigen::Matrix<double,plotVariables,1> minimum=Eigen::Matrix<double,plotVariables,1>::Constant(std::numeric_limits<double>::infinity());
  Eigen::Matrix<double,plotVariables,1> maximum=-minimum;
  Eigen::Vector3d heliumCenter=Eigen::Vector3d::Zero(),hotCoordinate=Eigen::Vector3d::Zero();
  double volume=0,heliumMoleVolume=0,alphaMean=0,activeFraction=0,closureRms=0,coreVolume=0,corePressure=0;
};
inline Diagnostics analyze(const Problem& problem,const System& system,const Field3D& u,double time,
    const ParabolicGradient3D& gradient,const Eigen::VectorXd& alpha,const StaticLocalMesh3D& local,
    const MPIInterfaceExchangeCache3D& exchange) {
  const auto comm=exchange.communicator();const auto& h=*system.hyperbolic;const auto& br1=*system.br1;
  const auto& ref=h.reference();const auto& mesh=local.mesh();const auto& eq=problem.equation();
  const Field3D rhs=system.coupled?system.coupled->computeRHSWithMPIInterfaceFaces(u,time,local,exchange):
      h.computeHyperbolicRHSWithMPIInterfaceFaces(u,time,local,exchange);
  Diagnostics d;double hotKey=std::numeric_limits<double>::infinity(),hotTemperature=-1;
  mpiCollectiveTry(comm,"Pullin diagnostics and boundary budgets",[&] {
    for(int e=0;e<u.numElements();++e) {
      d.alphaMean+=alpha(e);d.activeFraction+=alpha(e)>0;
      for(int q=0;q<ref.numNodes();++q) {
        const auto state=stateAt(u,q,e);
        const auto v=plotValues(problem,state,columnAt(gradient.dWdx(),q,e),columnAt(gradient.dWdy(),q,e),columnAt(gradient.dWdz(),q,e),alpha(e));
        const double weight=ref.weights()(q)*mesh.jacobians()(q,e);
        const Eigen::Vector3d x(mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e));
        if(v(5)>hotTemperature){hotTemperature=v(5);hotKey=double(local.globalElement(e))*ref.numNodes()+q;d.hotCoordinate=x;}
        d.minimum=d.minimum.cwiseMin(v);d.maximum=d.maximum.cwiseMax(v);
        d.integral+=weight*state.head<6>();d.rate+=weight*stateAt(rhs,q,e).head<6>();d.volume+=weight;
        d.heliumCenter+=weight*state(5)*x;d.heliumMoleVolume+=weight*v(7);d.closureRms+=weight*v(11)*v(11);
        if(x.norm()<=.25*problem.parameters().radius){d.coreVolume+=weight;d.corePressure+=weight*v(4);}
      }
    }
    const Field3D w=br1.computeGradientVariables(u);
    for(const auto& face:br1.meshCache().boundaryFaces) {
      if(face.boundaryName.rfind("mpi_",0)==0)continue;
      for(int a=0;a<ref.numFaceNodes();++a) {
        const int e=face.element,q=ref.faceNodeIndices()(face.localFace,a),row=face.localFace*ref.numFaceNodes()+a;
        HyperbolicFaceGeometry3D f;f.boundaryName=face.boundaryName;f.element=e;f.localFace=face.localFace;f.localNode=a;
        f.coordinate={mesh.faceNodeX()(row,e),mesh.faceNodeY()(row,e),mesh.faceNodeZ()(row,e)};
        f.outwardNormal={mesh.faceNormalsX()(row,e),mesh.faceNormalsY()(row,e),mesh.faceNormalsZ()(row,e)};
        f.surfaceJacobian=mesh.faceJacobians()(row,e);
        const auto adv=h.hyperbolicBoundary().numericalFlux(eq,h.numericalFlux(),f,stateAt(u,q,e),time);
        Eigen::VectorXd visc=Eigen::VectorXd::Zero(7);
        if(system.coupled) {
          ParabolicFaceGeometry3D pf;pf.boundaryName=f.boundaryName;pf.element=e;pf.localFace=f.localFace;pf.localNode=a;
          pf.coordinate=f.coordinate;pf.outwardNormal=f.outwardNormal;pf.surfaceJacobian=f.surfaceJacobian;
          visc=br1.parabolicBoundary().normalViscousFluxWithState(br1.diffusion(),pf,stateAt(u,q,e),columnAt(w,q,e),
              columnAt(gradient.dWdx(),q,e),columnAt(gradient.dWdy(),q,e),columnAt(gradient.dWdz(),q,e),time);
        }
        d.outward+=ref.faceWeights()(a)*f.surfaceJacobian*(adv-visc).head<6>();
      }
    }
  });
  d.volume=mpiAllReduceSum(d.volume,comm);d.heliumMoleVolume=mpiAllReduceSum(d.heliumMoleVolume,comm);
  d.coreVolume=mpiAllReduceSum(d.coreVolume,comm);d.corePressure=mpiAllReduceSum(d.corePressure,comm);
  if(d.coreVolume>0)d.corePressure/=d.coreVolume;else d.corePressure=std::numeric_limits<double>::quiet_NaN();
  d.closureRms=std::sqrt(mpiAllReduceSum(d.closureRms,comm)/d.volume);
  const double hotMax=mpiAllReduceMax(hotTemperature,comm);
  const double key=mpiAllReduceMin(hotTemperature==hotMax?hotKey:std::numeric_limits<double>::infinity(),comm);
  if(hotKey!=key)d.hotCoordinate.setZero();
  for(int a=0;a<3;++a) {d.hotCoordinate(a)=mpiAllReduceSum(d.hotCoordinate(a),comm);d.heliumCenter(a)=mpiAllReduceSum(d.heliumCenter(a),comm);}
  for(int a=0;a<6;++a){d.integral(a)=mpiAllReduceSum(d.integral(a),comm);d.rate(a)=mpiAllReduceSum(d.rate(a),comm);d.outward(a)=mpiAllReduceSum(d.outward(a),comm);}
  for(int a=0;a<plotVariables;++a){d.minimum(a)=mpiAllReduceMin(d.minimum(a),comm);d.maximum(a)=mpiAllReduceMax(d.maximum(a),comm);}
  if(d.integral(5)>0)d.heliumCenter/=d.integral(5);
  d.alphaMean=mpiAllReduceSum(d.alphaMean,comm)/local.partition().numGlobalElements();
  d.activeFraction=mpiAllReduceSum(d.activeFraction,comm)/local.partition().numGlobalElements();return d;
}

// Positive-side Cartesian trace. Profiles retain convex subcell interpolation;
// interface contours below also expose the actual element-local DG polynomial.
inline int pointElement(double half,int k,const Eigen::Vector3d& x,Eigen::Vector3d& logical) {
  int cell[3];for(int d=0;d<3;++d) {
    double s=(x(d)+half)/(2*half)*k,nearest=std::round(s);
    if(std::abs(s-nearest)<128*std::numeric_limits<double>::epsilon()*k)s=nearest;
    if(s<0 || s>k)throw std::invalid_argument("Pullin sample point outside the cube.");
    cell[d]=std::min(k-1,static_cast<int>(std::floor(s)));logical(d)=2*(s-cell[d])-1;
  }
  return cell[0]+k*(cell[1]+k*cell[2]);
}
inline State interpolate(const Field3D& u,const OrthonormalLegendre3D& ref,int element,const Eigen::Vector3d& logical) {
  int low[3];double fraction[3];const int n=ref.numNodes1D();
  for(int d=0;d<3;++d) {
    low[d]=std::clamp(int(std::upper_bound(ref.nodes1D().data(),ref.nodes1D().data()+n,logical(d))-ref.nodes1D().data())-1,0,n-2);
    fraction[d]=std::clamp((logical(d)-ref.nodes1D()(low[d]))/(ref.nodes1D()(low[d]+1)-ref.nodes1D()(low[d])),0.,1.);
  }
  State sum=State::Zero();for(int b=0;b<8;++b) {
    int index[3];double weight=1;for(int d=0;d<3;++d){const int offset=(b>>d)&1;index[d]=low[d]+offset;weight*=offset?fraction[d]:1-fraction[d];}
    sum+=weight*stateAt(u,index[0]+n*(index[1]+n*index[2]),element);
  }
  return sum;
}

inline State interpolateDG(const Field3D& u,const OrthonormalLegendre3D& ref,int element,const Eigen::Vector3d& logical) {
  const int n=ref.numNodes1D();Eigen::Matrix<double,Eigen::Dynamic,3> basis(n,3);
  for(int d=0;d<3;++d)for(int i=0;i<n;++i) {
    double value=1;for(int j=0;j<n;++j)if(j!=i)value*=(logical(d)-ref.nodes1D()(j))/(ref.nodes1D()(i)-ref.nodes1D()(j));
    basis(i,d)=value;
  }
  State sum=State::Zero();for(int k=0;k<n;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i)
    sum+=basis(i,0)*basis(j,1)*basis(k,2)*stateAt(u,i+n*(j+n*k),element);
  return sum;
}

struct InterfaceRays {
  struct Piece {int ray,element;double begin,end;Eigen::Vector3d cellCenter;};
  std::vector<AngularNode> directions;std::vector<Piece> ownedPieces;double half=0,h=0;int elements=0,polarCount=0,azimuthalCount=0;
  InterfaceRays(double halfWidth,int k,const StaticLocalMesh3D& local,int polar,int azimuthal)
      :directions(angularGrid(polar,azimuthal)),half(halfWidth),h(2*halfWidth/k),elements(k),polarCount(polar),azimuthalCount(azimuthal) {
    for(int a=0;a<int(directions.size());++a) {
      const auto& n=directions[a].direction;std::vector<double> cuts{0,half};
      for(int d=0;d<3;++d)if(std::abs(n(d))>1e-14)
        for(int j=1;j<k;++j){const double r=(-half+j*h)/n(d);if(r>0 && r<half)cuts.push_back(r);}
      std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end(),[&](double a,double b){return std::abs(a-b)<1e-13*h;}),cuts.end());
      for(std::size_t j=1;j<cuts.size();++j) {
        Eigen::Vector3d logical;const Eigen::Vector3d x=.5*(cuts[j-1]+cuts[j])*n;
        const int global=pointElement(half,k,x,logical);
        if(local.partition().ownsGlobalElement(global)) {
          const int ix=global%k,iy=(global/k)%k,iz=global/(k*k);
          ownedPieces.push_back({a,local.localElement(global),cuts[j-1],cuts[j],
              {-half+(ix+.5)*h,-half+(iy+.5)*h,-half+(iz+.5)*h}});
        }
      }
    }
  }
  std::vector<double> radii(const Field3D& u,const OrthonormalLegendre3D& ref,MPI_Comm comm,bool polynomial=true) const {
    const std::size_t countRays=directions.size();
    std::vector<double> local(2*countRays,0),global(local.size());
    mpiCollectiveTry(comm,"Pullin distributed mass-fraction contours",[&] {
      for(const auto& piece:ownedPieces) {
        const auto& direction=directions[piece.ray].direction;
        const auto valueAt=[&](double r) {
          const Eigen::Vector3d logical=2*(r*direction-piece.cellCenter)/h;
          const State q=polynomial?interpolateDG(u,ref,piece.element,logical):interpolate(u,ref,piece.element,logical);
          return .5*(q(5)-q(4)); // Y_He=1/2 without division by interpolated density
        };
        const int count=std::max(2,static_cast<int>(std::ceil((piece.end-piece.begin)/(h/(4*ref.degree()+4)))));
        double previous=0,previousR=piece.begin;
        for(int i=0;i<=count;++i) {
          const double r=piece.begin+(piece.end-piece.begin)*i/count;
          const double value=valueAt(r);
          if(i==count && std::abs(piece.end-half)<1e-12*h && value>=0)
            local[countRays+piece.ray]=1; // contour exits the diagnostic sphere: censored, not radius=L
          if(value>=0)local[piece.ray]=std::max(local[piece.ray],r);
          if(i && previous*value<0) {
            double left=previousR,right=r,fl=previous;
            // Both modes solve their reconstructed contour, rather than taking
            // a secant between two coarse ray samples of a nonlinear polynomial.
            for(int iteration=0;iteration<40;++iteration) {
              const double middle=.5*(left+right),fm=valueAt(middle);
              if((fl>0)==(fm>0)){left=middle;fl=fm;}else right=middle;
            }
            const double root=.5*(left+right);
            local[piece.ray]=std::max(local[piece.ray],root);
          }
          previous=value;previousR=r;
        }
      }
    });
#if DGSEM_USE_MPI
    MPI_Allreduce(local.data(),global.data(),static_cast<int>(local.size()),MPI_DOUBLE,MPI_MAX,comm);
#else
    global=local;
#endif
    for(std::size_t i=0;i<countRays;++i)if(global[countRays+i]>0)global[i]=0;
    global.resize(countRays);
    return global;
  }
};
struct InterfaceStatistics {double mean=0,rms=0,minimum=0,maximum=0,validWeight=0;int valid=0;};
template <class Rays>
inline InterfaceStatistics interfaceStatistics(const Rays& rays,const std::vector<double>& radii) {
  InterfaceStatistics d;d.minimum=std::numeric_limits<double>::infinity();
  for(std::size_t i=0;i<radii.size();++i)if(radii[i]>0) {
    ++d.valid;d.validWeight+=rays.directions[i].weight;d.mean+=rays.directions[i].weight*radii[i];
    d.minimum=std::min(d.minimum,radii[i]);d.maximum=std::max(d.maximum,radii[i]);
  }
  if(d.validWeight>0) {
    d.mean/=d.validWeight;
    for(std::size_t i=0;i<radii.size();++i)if(radii[i]>0)d.rms+=rays.directions[i].weight*std::pow(radii[i]-d.mean,2);
    d.rms=std::sqrt(d.rms/d.validWeight);
  } else d.minimum=d.mean=d.rms=d.maximum=std::numeric_limits<double>::quiet_NaN();
  return d;
}

inline void writeInitializationAudit(const std::filesystem::path& directory,const Problem& problem,
    const Field3D& u,const OrthonormalLegendre3D& ref,const Mesh3D& mesh,const InitializationAudit& audit,
    const InterfaceRays& rays,const std::vector<double>& radii,const MPIEnvironment& mpi) {
  const auto comm=mpi.communicator();const auto& p=problem.parameters();State integral=State::Zero(),target;
  double pressureError=0,temperatureError=0,closureError=0;long long contactCells=0;
  mpiCollectiveTry(comm,"Pullin initial nodal equilibrium audit",[&] {
    const int n=ref.numNodes1D(),last=ref.numNodes()-1;
    for(int e=0;e<mesh.numElements();++e) {
      const Eigen::Vector3d lo(mesh.x()(0,e),mesh.y()(0,e),mesh.z()(0,e));
      const Eigen::Vector3d hi(mesh.x()(last,e),mesh.y()(last,e),mesh.z()(last,e));
      const double volume=(hi-lo).prod();double rmax2=0;
      for(int d=0;d<3;++d)rmax2+=std::max(lo(d)*lo(d),hi(d)*hi(d));
      const bool contact=rmax2<std::pow(p.radius*p.shockRatio,2);if(contact)++contactCells;
      for(int k=0;k<n;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i) {
        const State q=stateAt(u,i+n*(j+n*k),e);const auto& eq=problem.equation();
        integral+=volume*ref.weights1D()(i)*ref.weights1D()(j)*ref.weights1D()(k)/8*q;
        if(contact) {
          pressureError=std::max(pressureError,std::abs(eq.pressure(q)/p.pressure-1));
          temperatureError=std::max(temperatureError,std::abs(eq.temperature(q)/p.temperature-1));
          closureError=std::max(closureError,std::abs(eq.pressureClosureMismatch(q)/eq.pressure(q)));
        }
      }
    }
  });
  for(int v=0;v<7;++v){integral(v)=mpiAllReduceSum(integral(v),comm);target(v)=mpiAllReduceSum(audit.targetIntegral(v),comm);}
  pressureError=mpiAllReduceMax(pressureError,comm);temperatureError=mpiAllReduceMax(temperatureError,comm);
  closureError=mpiAllReduceMax(closureError,comm);
  const auto contacts=mpiAllReduceSum(contactCells,comm),limited=mpiAllReduceSum(audit.limitedShockElements,comm);
  if(contacts==0)pressureError=temperatureError=closureError=std::numeric_limits<double>::quiet_NaN();
  double residual=mpiAllReduceMax(audit.maximumMeanResidual,comm),correction=mpiAllReduceMax(audit.maximumFractionCorrection,comm);
  if(p.initialization!="conservative-nodal")residual=correction=std::numeric_limits<double>::quiet_NaN();
  const auto linear=rays.radii(u,ref,comm,false);
  mpiCollectiveTry(comm,"Pullin initial interface and integral audit output",[&] {
    if(!mpi.isRoot())return;
    std::ofstream surface(directory/"initial_interface_audit.csv"),summary(directory/"initialization_audit.csv");
    if(!surface || !summary)throw std::runtime_error("Cannot create initial-state audit.");
    surface<<"direction_x,direction_y,direction_z,weight,prescribed_radius,dg_radius,trilinear_radius,dg_valid,trilinear_valid\n"<<std::setprecision(17);
    summary<<"quantity,value\n"<<std::setprecision(17);
    double bias=0,square=0,weight=0;
    for(std::size_t a=0;a<radii.size();++a) {
      const auto& node=rays.directions[a];const double prescribed=problem.interface().radius(node.direction);
      surface<<node.direction.x()<<','<<node.direction.y()<<','<<node.direction.z()<<','<<node.weight<<','<<prescribed<<','
          <<radii[a]<<','<<linear[a]<<','<<(radii[a]>0)<<','<<(linear[a]>0)<<'\n';
      if(radii[a]>0){weight+=node.weight;bias+=node.weight*(radii[a]-prescribed);square+=node.weight*std::pow(radii[a]-prescribed,2);}
    }
    const auto dg=interfaceStatistics(rays,radii),trilinear=interfaceStatistics(rays,linear);
    summary<<"field_variance,"<<problem.interface().fieldVariance()<<"\ncontact_elements,"<<contacts
        <<"\nlimited_shock_elements,"<<limited<<"\ncontact_pressure_relative_linf,"<<pressureError
        <<"\ncontact_temperature_relative_linf,"<<temperatureError<<"\ncontact_closure_relative_linf,"<<closureError
        <<"\ncell_mean_scaled_linf_before_stage_hook,"<<residual<<"\nmaximum_nodal_mole_fraction_correction,"<<correction
        <<"\ndg_valid_weight,"<<dg.validWeight<<"\ndg_mean_radius,"<<dg.mean<<"\ndg_radius_rms,"<<dg.rms
        <<"\ntrilinear_valid_weight,"<<trilinear.validWeight<<"\ntrilinear_mean_radius,"<<trilinear.mean
        <<"\ntrilinear_radius_rms,"<<trilinear.rms<<"\ndg_prescribed_radius_mean_bias,"<<(weight>0?bias/weight:std::numeric_limits<double>::quiet_NaN())
        <<"\ndg_prescribed_radius_rms_error,"<<(weight>0?std::sqrt(square/weight):std::numeric_limits<double>::quiet_NaN())<<'\n';
    const std::array<const char*,7> names{"momentum_x","momentum_y","momentum_z","energy","mass_air","mass_helium","theta"};
    for(int v=0;v<7;++v) {
      summary<<"nodal_integral_"<<names[v]<<','<<integral(v)<<'\n';
      if(p.initialization=="conservative-nodal")summary<<"quadrature_target_"<<names[v]<<','<<target(v)
          <<"\nprojection_integral_difference_"<<names[v]<<','<<integral(v)-target(v)<<'\n';
    }
    surface.close();summary.close();if(!surface || !summary)throw std::runtime_error("Failed writing initial-state audit.");
    std::cout<<std::scientific<<std::setprecision(6)<<"Initialization audit: contact_elements = "<<contacts
        <<", contact_p_relative_linf = "<<pressureError<<", contact_T_relative_linf = "<<temperatureError
        <<", cell_mean_scaled_linf = "<<residual;
    if(p.initialization=="conservative-nodal")std::cout<<", He_mass_projection_difference = "<<integral(5)-target(5);
    std::cout<<"; files: initialization_audit.csv, initial_interface_audit.csv\n"<<std::flush;
  });
}

inline std::vector<Eigen::Vector3d> profileDirections() {
  std::vector<Eigen::Vector3d> rays;for(int k=-1;k<=1;++k)for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i)
    if(i||j||k)rays.push_back(Eigen::Vector3d(i,j,k).normalized());return rays;
}
// rho,u_r,p,T,Y_He,X_He,theta,alpha; only this small diagnostic sample is reduced.
inline Eigen::MatrixXd radialProfiles(const Problem& problem,const Field3D& u,const Eigen::VectorXd& alpha,
    const OrthonormalLegendre3D& ref,const StaticLocalMesh3D& local,int k,int points,MPI_Comm comm) {
  const auto rays=profileDirections();Eigen::MatrixXd owned=Eigen::MatrixXd::Zero(9,points*rays.size()),all(owned.rows(),owned.cols());
  mpiCollectiveTry(comm,"Pullin radial profile sampling",[&] {
    for(int a=0;a<int(rays.size());++a)for(int j=0;j<points;++j) {
      const double r=problem.parameters().halfWidth*j/(points-1);Eigen::Vector3d logical;
      const int global=pointElement(problem.parameters().halfWidth,k,r*rays[a],logical);
      if(!local.partition().ownsGlobalElement(global))continue;
      const int e=local.localElement(global),column=a*points+j;const State q=interpolate(u,ref,e,logical);const auto& eq=problem.equation();
      owned.col(column)<<eq.density(q),eq.velocity(q).dot(rays[a]),eq.pressure(q),eq.temperature(q),
          eq.massFractions(q)(1),problem.moleFraction(q),eq.theta(q),alpha(e),1;
    }
  });
#if DGSEM_USE_MPI
  MPI_Allreduce(owned.data(),all.data(),static_cast<int>(all.size()),MPI_DOUBLE,MPI_SUM,comm);
#else
  all=owned;
#endif
  if((all.row(8).array()!=1).any())throw std::runtime_error("Missing or duplicate MPI sample ownership.");return all;
}
struct WaveStatistics {double airRadius=0,heliumRadius=0,outwardRadius=0;int airRays=0,heliumRays=0,outwardRays=0;};
inline WaveStatistics waves(const Problem& problem,const Eigen::MatrixXd& profiles,int points) {
  WaveStatistics result;const double dr=problem.parameters().halfWidth/(points-1),threshold=.05*problem.parameters().pressure/problem.parameters().radius;
  for(int a=0;a<26;++a) {
    double bestAir=threshold,bestHe=threshold,bestOut=threshold,air=0,helium=0,out=0;
    for(int j=1;j<points-1;++j) {
      const int q=a*points+j;const double dp=(profiles(2,q+1)-profiles(2,q-1))/(2*dr);
      const double du=(profiles(1,q+1)-profiles(1,q-1))/(2*dr),r=j*dr;
      if(du>=0)continue;
      if(dp>bestAir && profiles(4,q)<.05){bestAir=dp;air=r;}
      if(dp>bestHe && profiles(4,q)>.9){bestHe=dp;helium=r;}
      if(-dp>bestOut){bestOut=-dp;out=r;}
    }
    if(air>0){result.airRadius+=air;++result.airRays;}
    if(helium>0){result.heliumRadius+=helium;++result.heliumRays;}
    if(out>0){result.outwardRadius+=out;++result.outwardRays;}
  }
  const double nan=std::numeric_limits<double>::quiet_NaN();
  result.airRadius=result.airRays?result.airRadius/result.airRays:nan;
  result.heliumRadius=result.heliumRays?result.heliumRadius/result.heliumRays:nan;
  result.outwardRadius=result.outwardRays?result.outwardRadius/result.outwardRays:nan;return result;
}

template <class Rays>
inline void writeGeometry(const std::filesystem::path& directory,const Problem& problem,const Rays& rays) {
  std::ofstream coefficients(directory/"initial_spherical_harmonics.csv"),surface(directory/"initial_interface_surface.csv"),
      background(directory/("initial_"+problem.parameters().background+"_background.csv")),ranges(directory/"analytic_background_diagnostics.csv");
  if(!coefficients || !surface || !background || !ranges)throw std::runtime_error("Cannot create independent Pullin initialization diagnostics.");
  coefficients<<"degree,real_mode,coefficient,degree_power\n"<<std::setprecision(17);
  for(int l=problem.interface().lowDegree();l<=problem.interface().highDegree();++l)
    for(int m=0;m<=2*l;++m)coefficients<<l<<','<<m<<','<<problem.interface().coefficients()[l][m]<<','<<problem.interface().degreePowers()[l]<<'\n';
  surface<<"direction_x,direction_y,direction_z,weight,field,radius,x,y,z\n"<<std::setprecision(17);
  for(const auto& node:rays.directions) {
    const double radius=problem.interface().radius(node.direction);const auto x=radius*node.direction;
    surface<<node.direction.x()<<','<<node.direction.y()<<','<<node.direction.z()<<','<<node.weight<<','<<problem.interface().field(node.direction)<<','<<radius<<','<<x.x()<<','<<x.y()<<','<<x.z()<<'\n';
  }
  background<<"radius,density,radial_velocity,pressure,temperature,entropy_indicator\n"<<std::setprecision(17);
  for(int j=0;j<=1024;++j) {
    const double r=std::sqrt(3.)*problem.parameters().halfWidth*j/1024;const auto q=problem.background({r,0,0},0);const auto& e=problem.equation();
    const double rho0=problem.parameters().pressure/(problem.parameters().gasAir()*problem.parameters().temperature);
    background<<r<<','<<e.density(q)<<','<<e.velocityX(q)<<','<<e.pressure(q)<<','<<e.temperature(q)<<','
        <<e.pressure(q)/problem.parameters().pressure*std::pow(rho0/e.density(q),problem.parameters().gammaAir)<<'\n';
  }
  ranges<<"time,background_T_min,background_T_max,entropy_indicator_min,entropy_indicator_max\n"<<std::setprecision(17);
  for(double time:{0.,problem.parameters().endTime}) {
    const auto r=backgroundRange(problem,time);ranges<<decimal(time)<<','<<r.temperatureMinimum<<','<<r.temperatureMaximum<<','<<r.entropyMinimum<<','<<r.entropyMaximum<<'\n';
  }
  coefficients.close();surface.close();background.close();ranges.close();
  if(!coefficients || !surface || !background || !ranges)throw std::runtime_error("Failed writing Pullin initialization diagnostics.");
  if(problem.parameters().background=="ponchaut") {
    std::ofstream trajectory(directory/"ponchaut_background_trajectory.csv");
    trajectory<<"time,radius,mach,radial_speed\n"<<std::setprecision(17);
    for(const auto& f:problem.finiteBackground().frames())
      trajectory<<decimal(f.time)<<','<<f.radius<<','<<f.mach<<','<<problem.finiteBackground().speed(f.time)<<'\n';
    trajectory.close();if(!trajectory)throw std::runtime_error("Cannot write generated Ponchaut trajectory.");
  }
}
template <class Rays>
inline void writeSnapshotCsv(const std::filesystem::path& directory,const std::string& stem,double time,
    const Problem& problem,const Rays& rays,const std::vector<double>& radii,const Eigen::MatrixXd& profiles,int points,bool writeSpectrum=true) {
  std::ofstream surface(directory/(stem+"_interface.csv")),radial(directory/(stem+"_rays.csv")),spectrum;
  if(writeSpectrum)spectrum.open(directory/(stem+"_spectrum.csv"));
  if(!surface || !radial || (writeSpectrum && !spectrum))throw std::runtime_error("Cannot open Pullin CSV snapshot.");
  surface<<"time,direction_x,direction_y,direction_z,weight,initial_radius,radius,valid,x,y,z\n"<<std::setprecision(17);
  const bool complete=std::all_of(radii.begin(),radii.end(),[](double r){return r>0;});
  const int maximumDegree=2*problem.parameters().dominantDegree;std::vector<double> modal((maximumDegree+1)*(maximumDegree+1),0);
  for(std::size_t i=0;i<radii.size();++i) {
    const auto& node=rays.directions[i];const auto x=radii[i]*node.direction;
    surface<<decimal(time)<<','<<node.direction.x()<<','<<node.direction.y()<<','<<node.direction.z()<<','<<node.weight<<','<<problem.interface().radius(node.direction)<<','<<radii[i]<<','<<(radii[i]>0)<<','<<x.x()<<','<<x.y()<<','<<x.z()<<'\n';
    if(writeSpectrum && complete)harmonics(node.direction,maximumDegree,[&](int l,int m,double y){modal[l*l+m]+=4*pi*node.weight*radii[i]*y;});
  }
  if(writeSpectrum)spectrum<<"time,degree,power,complete_surface,angular_grid_resolves_degree\n"<<std::setprecision(17);
  for(int l=0;writeSpectrum && l<=maximumDegree;++l) {
    double power=0;for(int m=0;m<=2*l;++m)power+=modal[l*l+m]*modal[l*l+m];
    // The angular integral is approximate for the nonlinear abs-field and evolved surface.
    spectrum<<decimal(time)<<','<<l<<','<<(complete?power:std::numeric_limits<double>::quiet_NaN())<<','<<complete<<','
        <<(rays.polarCount>=l+1 && rays.azimuthalCount>=2*l+1)<<'\n';
  }
  radial<<"time,ray,direction_x,direction_y,direction_z,radius,density,radial_velocity,pressure,temperature,Y_He,X_He,theta,alpha\n"<<std::setprecision(17);
  const auto directions=profileDirections();for(int a=0;a<26;++a)for(int j=0;j<points;++j) {
    radial<<decimal(time)<<','<<a<<','<<directions[a].x()<<','<<directions[a].y()<<','<<directions[a].z()<<','<<problem.parameters().halfWidth*j/(points-1);
    for(int v=0;v<8;++v)radial<<','<<profiles(v,a*points+j);radial<<'\n';
  }
  surface.close();radial.close();if(writeSpectrum)spectrum.close();
  if(!surface || !radial || (writeSpectrum && !spectrum))throw std::runtime_error("Failed writing Pullin CSV snapshot.");
}
}  // namespace dgsem::examples::pullin_implosion
