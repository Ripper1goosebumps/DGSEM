#pragma once

#include "../euler/spherical_implosion_output_3d.hpp"
#include "../euler/concentric_bubble_profile.hpp"

namespace dgsem::examples::spherical_implosion {

// Geometric sphere/cuboid volume fraction. Integrate one direction analytically
// and the other two with symmetric 16-point Gauss quadrature, then average all
// three permutations to avoid privileging an axis. Interior/exterior cuboids are exact;
// cut cuboids are approximate, so initial helium mass error is always reported.
inline double sphereVolumeFraction(const Eigen::Vector3d& low,const Eigen::Vector3d& high,double radius) {
  double nearest=0,farthest=0;
  for(int d=0;d<3;++d) {
    const double a=low(d),b=high(d);
    nearest+=a>0?a*a:b<0?b*b:0;farthest+=std::max(a*a,b*b);
  }
  if(nearest>=radius*radius)return 0;if(farthest<=radius*radius)return 1;
  constexpr double x[]={.09501250983763744,.2816035507792589,.4580167776572274,.6178762444026438,
    .755404408355003,.8656312023878318,.9445750230732326,.9894009349916499};
  constexpr double w[]={.1894506104550685,.1826034150449236,.1691565193950025,.1495959888165767,
    .1246289712555339,.09515851168249278,.06225352393864789,.02715245941175409};
  const Eigen::Vector3d mid=.5*(low+high),half=.5*(high-low);double fraction=0;
  for(int axis=0;axis<3;++axis)for(int i=0;i<8;++i)for(int si:{-1,1})for(int j=0;j<8;++j)for(int sj:{-1,1}) {
    const int d=(axis+1)%3,e=(axis+2)%3;
    const double a=mid(d)+si*half(d)*x[i],b=mid(e)+sj*half(e)*x[j];
    const double z2=radius*radius-a*a-b*b;if(z2<=0)continue;
    const double z=std::sqrt(z2),length=std::max(0.,std::min(high(axis),z)-std::max(low(axis),-z));
    fraction+=w[i]*w[j]*length/(12*(high(axis)-low(axis)));
  }
  return std::clamp(fraction,0.,1.);
}

inline Field3D sampleConcentricBubble(const Problem& problem,const OrthonormalLegendre3D& ref,const Mesh3D& mesh) {
  const int n=ref.numNodes1D();Eigen::VectorXd edges(n+1);edges(0)=0;
  for(int i=0;i<n;++i)edges(i+1)=edges(i)+.5*ref.weights1D()(i);edges(n)=1;
  Field3D u(7,ref.numNodes(),mesh.numElements());
  constexpr double nodes[]={-.7745966692414834,0,.7745966692414834},weights[]={5./9,8./9,5./9};
  const auto& p=problem.parameters();const auto& physics=problem.physics();
  const auto atRest=[&](const MixturePrimitive& w){return problem.map(w,Eigen::Vector3d::UnitX());};
  const State air=atRest(physics.upstream()),helium=atRest(physics.helium()),post=atRest(physics.downstream());
  for(int e=0;e<mesh.numElements();++e) {
    const Eigen::Vector3d low(mesh.x()(0,e),mesh.y()(0,e),mesh.z()(0,e));const int last=ref.numNodes()-1;
    const Eigen::Vector3d high(mesh.x()(last,e),mesh.y()(last,e),mesh.z()(last,e)),width=high-low;
    for(int k=0;k<n;++k)for(int j=0;j<n;++j)for(int i=0;i<n;++i) {
      const int q=i+n*(j+n*k);
      const Eigen::Vector3d a=low+width.cwiseProduct(Eigen::Vector3d(edges(i),edges(j),edges(k)));
      const Eigen::Vector3d b=low+width.cwiseProduct(Eigen::Vector3d(edges(i+1),edges(j+1),edges(k+1)));
      const Eigen::Vector3d mid=.5*(a+b),half=.5*(b-a);State state=State::Zero();
      if(problem.startTime()==0) {
        const double s=1-sphereVolumeFraction(a,b,p.shockRadius);
        const double f=problem.perturbed()?std::clamp(problem.perturbation().volumeFraction(a,b),0.,1-s):sphereVolumeFraction(a,b,p.bubbleRadius);
        state=f*helium+(1-f-s)*air+s*post;
        // Average radial direction without recomputing E or theta. Spherical
        // shocks have a direction varying across every finite cuboid.
        Eigen::Vector3d normal=Eigen::Vector3d::Zero();double normWeight=0;
        for(int z=0;z<3;++z)for(int y=0;y<3;++y)for(int x=0;x<3;++x) {
          const Eigen::Vector3d point=mid+half.cwiseProduct(Eigen::Vector3d(nodes[x],nodes[y],nodes[z]));
          if(point.norm()<p.shockRadius)continue;
          const double weight=weights[x]*weights[y]*weights[z]/8;normal+=weight*point.normalized();normWeight+=weight;
        }
        if(normWeight>0)normal/=normWeight;else normal=mid.norm()>0?Eigen::Vector3d(mid.normalized()):Eigen::Vector3d::Zero();
        state.head<3>()=s*physics.downstream()(0)*physics.downstream()(1)*normal;
      } else {
        // Full seven-variable subcell-volume projection of THIS bubble's
        // pre-evolved reference. Independent theta is averaged, never reset.
        for(int z=0;z<3;++z)for(int y=0;y<3;++y)for(int x=0;x<3;++x) {
          const Eigen::Vector3d point=mid+half.cwiseProduct(Eigen::Vector3d(nodes[x],nodes[y],nodes[z]));
          state+=(weights[x]*weights[y]*weights[z]/8)*problem.background(point,problem.startTime());
        }
      }
      for(int v=0;v<7;++v)u.var(v)(q,e)=state(v);
    }
  }
  return u;
}

struct BubbleDiagnostics3D {
  double volume=0,referenceVolume=0,referenceHeliumMass=0,referenceHeliumSameQuadrature=0,heliumRadiusRms=0,yMin=1,yMax=0,thetaMin=1e100,thetaMax=0;
  Eigen::Vector3d heliumCenter=Eigen::Vector3d::Zero(),temperaturePeak=Eigen::Vector3d::Zero();
  double peakRho=0,peakPressure=0,peakY=0,peakTheta=0,peakAlpha=0;
  double interfaceRadius=0,interfaceMin=0,interfaceMax=0,interfaceWidth=0,validRays=0;
  double incident=0,transmitted=0,outward=0,incidentRays=0,transmittedRays=0,outwardRays=0,incidentMach=0;
  BubbleProfile referenceProfile;
};
inline BubbleDiagnostics3D analyzeBubble(const Problem& p,const Field3D& u,const Eigen::VectorXd& alpha,
    const OrthonormalLegendre3D& ref,const StaticLocalMesh3D& local,const Rays& rays,
    const Diagnostics& d,double time,const MPIEnvironment& mpi) {
  BubbleDiagnostics3D b;const auto comm=mpi.communicator();const auto& mesh=local.mesh();double key=1e100;
  mpiCollectiveTry(comm,"concentric bubble diagnostics",[&] {
    for(int e=0;e<u.numElements();++e)for(int q=0;q<ref.numNodes();++q) {
      const auto state=stateAt(u,q,e);const auto& eq=p.equation();const double rho=eq.density(state),y=state(5)/rho;
      const Eigen::Vector3d x(mesh.x()(q,e),mesh.y()(q,e),mesh.z()(q,e));const double w=ref.weights()(q)*mesh.jacobians()(q,e);
      const auto exact=p.reference().evaluateMixture(x.norm(),time);
      b.volume+=w*heliumMoleFraction(p.parameters(),y);b.referenceVolume+=w*heliumMoleFraction(p.parameters(),exact(3));
      b.referenceHeliumSameQuadrature+=w*exact(0)*exact(3);b.heliumCenter+=w*state(5)*x;b.heliumRadiusRms+=w*state(5)*x.squaredNorm();
      b.yMin=std::min(b.yMin,y);b.yMax=std::max(b.yMax,y);b.thetaMin=std::min(b.thetaMin,state(6));b.thetaMax=std::max(b.thetaMax,state(6));
      if(eq.temperature(state)==d.maximum(2))key=std::min(key,double(local.globalElement(e))*ref.numNodes()+q);
    }
  });
  for(auto* v:{&b.volume,&b.referenceVolume,&b.referenceHeliumSameQuadrature,&b.heliumRadiusRms})*v=mpiAllReduceSum(*v,comm);
  b.referenceHeliumMass=referenceHeliumMass(p.reference(),time);
  for(int v=0;v<3;++v)b.heliumCenter(v)=mpiAllReduceSum(b.heliumCenter(v),comm);
  if(d.integral(5)>0){b.heliumCenter/=d.integral(5);b.heliumRadiusRms=std::sqrt(b.heliumRadiusRms/d.integral(5));}
  b.yMin=mpiAllReduceMin(b.yMin,comm);b.yMax=mpiAllReduceMax(b.yMax,comm);
  b.thetaMin=mpiAllReduceMin(b.thetaMin,comm);b.thetaMax=mpiAllReduceMax(b.thetaMax,comm);key=mpiAllReduceMin(key,comm);
  Eigen::Matrix<double,8,1> peak=Eigen::Matrix<double,8,1>::Zero();
  const int global=int(key/ref.numNodes()),node=int(key-double(global)*ref.numNodes());
  if(local.partition().ownsGlobalElement(global)) {
    const int e=local.localElement(global);const auto q=stateAt(u,node,e);
    peak<<mesh.x()(node,e),mesh.y()(node,e),mesh.z()(node,e),p.equation().density(q),p.equation().pressure(q),
      q(5)/p.equation().density(q),q(6),alpha(e);
  }
  for(int i=0;i<8;++i)peak(i)=mpiAllReduceSum(peak(i),comm);
  b.temperaturePeak=peak.head<3>();b.peakRho=peak(3);b.peakPressure=peak(4);b.peakY=peak(5);b.peakTheta=peak(6);b.peakAlpha=peak(7);
  b.interfaceMin=1e100;
  const int support=std::max(2,int(std::ceil((2*p.halfWidth()/local.partition().globalElementShape()[0]/ref.numNodes1D())/(rays.radii[1]-rays.radii[0]))));
  // Ray data are already globally assembled on every rank; do not reduce again.
  for(std::size_t direction=0;direction<directions().size();++direction) {
    std::vector<MixturePrimitive> w;w.reserve(rays.radii.size());
    for(std::size_t i=0;i<rays.radii.size();++i) {
      const auto& q=rays.mixtureProfiles[direction*rays.radii.size()+i];MixturePrimitive value;value<<q.head<3>(),q(4),q(5);w.push_back(value);
    }
    const auto v=bubbleProfile(p.parameters(),rays.radii,w,support);
    if(v.hasInterface){++b.validRays;b.interfaceRadius+=v.radius;b.interfaceMin=std::min(b.interfaceMin,v.radius);b.interfaceMax=std::max(b.interfaceMax,v.radius);b.interfaceWidth+=v.width;}
    if(v.incident>0){++b.incidentRays;b.incident+=v.incident;b.incidentMach+=v.incidentMach;}
    if(v.transmitted>0){++b.transmittedRays;b.transmitted+=v.transmitted;}
    if(v.outward>0){++b.outwardRays;b.outward+=v.outward;}
  }
  if(b.validRays>0){b.interfaceRadius/=b.validRays;b.interfaceWidth/=b.validRays;}else b.interfaceMin=0;
  if(b.incidentRays>0){b.incident/=b.incidentRays;b.incidentMach/=b.incidentRays;}
  if(b.transmittedRays>0)b.transmitted/=b.transmittedRays;if(b.outwardRays>0)b.outward/=b.outwardRays;
  std::vector<MixturePrimitive> reference;for(double r:rays.radii)reference.push_back(p.reference().evaluateMixture(r,time));
  b.referenceProfile=bubbleProfile(p.parameters(),rays.radii,reference,2);return b;
}
} // namespace dgsem::examples::spherical_implosion
