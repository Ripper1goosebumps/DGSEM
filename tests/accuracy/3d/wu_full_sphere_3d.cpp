#include "examples/3d/navier_stokes/wu_full_center_diagnostics_3d.hpp"
#include <iostream>

int main(int argc,char** argv) {
  using namespace dgsem;
  namespace model=examples::wu_sf6;
  namespace common=examples::adaptive_shock_bubble;
  MPIEnvironment mpi(argc,argv);const auto comm=mpi.communicator();
  auto require=[&](bool ok,const char* message) {
    if(mpiAllReduceMin(ok?1.:0.,comm)==0)throw std::runtime_error(message);
  };
  try {
    model::Parameters p;
    model::FullSphereSpectrum s;
    auto surface=std::make_shared<model::FullSphereInterface3D>(p,s,comm);
    auto physics=std::make_shared<model::Problem>(p,model::fullGeometry(surface));
    double v=0,m1=0,m2=0;
    for(const auto& q:model::sh::angularGrid(84,169)) {
      const double r=physics->radiusAt(q.direction);
      m1+=q.weight*r;m2+=q.weight*r*r;v+=q.weight*std::pow(r/p.radius,3);
    }
    require(std::abs(v-1)<2e-13 && std::abs(std::sqrt(m2-m1*m1)-s.rms)<2e-13,
        "Independent angular quadrature failed the sharp-volume/RMS check");
    const Eigen::Vector3d d(.2,.3,-.7);
    const double r=surface->radius(d);
    require(mpiAllReduceMin(r,comm)==mpiAllReduceMax(r,comm),"Ranks disagree about interface");
    for(int i=0;i<3;++i) {
      auto mirror=d;mirror(i)*=-1;
      require(std::abs(surface->radius(mirror)-r)>1e-8,"Random field unexpectedly mirror folded");
      const Eigen::Vector3d x=Eigen::Vector3d::Unit(i)*.19;
      require(physics->sigma(x)>0 && physics->sigma(x)==physics->sigma(-x),"Asymmetric outer layer");
    }
    model::FullSphereInterface3D repeat(p,s,comm);
    ++s.seed;model::FullSphereInterface3D changed(p,s,comm);
    require(repeat.radius(d)==r && std::abs(changed.radius(d)-r)>1e-8,"Seed reproducibility");
    p.perturbation=false;
    model::FullSphereInterface3D off(p,s,comm);
    require(off.radius(d)==p.radius && off.rms()==0,"Disabled perturbation is not spherical");

    OrthonormalLegendre3D ref(3);
    CartesianHexMesh3D roots(-.2,.2,-.2,.2,-.2,.2,2,2,2,ref);
    auto setup=model::discretization(ref,roots,physics,false);
    auto forest=discoverDistributedOctForest3D(roots.topology(),uniformDistributedLeaves3D(8,0,comm),comm);
    DistributedAdaptiveDGSpatialOperator3D h(ref,roots,std::move(forest),setup.recipe.equation,
        setup.flux,setup.boundary,setup.recipe.volume,setup.recipe.source,comm);
    model::FullCenterDiagnostics3D diag(h,*physics,{{2,2,2}},0);
    auto u=h.sample([&](double,double,double)->Eigen::VectorXd{return physics->exterior();});
    diag.observe(u,0,true);
    const double pressure=physics->equation().pressure(physics->exterior());
    for(double m:diag.row().mean)require(std::abs(m/pressure-1)<1e-12,"Constant pressure ball integral");
    const double expectedEnergy=physics->exterior()(3)*4*model::pi/3*std::pow(.02,3);
    require(std::abs(diag.row().energy/expectedEnergy-1)<1e-12,"Ball energy integral");
    const auto cache=common::snapshotCache(h,roots);
    bool exterior=true;
    for(const auto& b:cache.boundary) {
      // A supersonic outward state must leave any of the six faces. This
      // distinguishes an accidentally retained octant wall from a farfield.
      auto q=physics->exterior();
      q.head<3>()=q(4)*1500*b.face.outwardNormal;
      q(3)+=.5*q.head<3>().squaredNorm()/q(4);
      const auto flux=setup.boundary->numericalFlux(h.equation(),*setup.flux,b.face,q,0);
      exterior=exterior && std::abs(b.face.coordinate.cwiseAbs().maxCoeff()-.2)<1e-12 &&
          std::abs(flux(4)/(1500*q(4))-1)<1e-12;
    }
    require(exterior && cache.boundary.size()<=6*4*16,"Unexpected interior wall or non-open exterior face");
    require(mpiAllReduceSum(double(cache.boundary.size()),comm)==6*4*16,"Missing exterior faces");
    for(int e=0;e<h.numElements();++e) {
      const auto& box=cache.boxes[e];
      int octant=0;
      for(int k=0;k<3;++k)if(box.low(k)+box.high(k)>0)octant|=1<<k;
      for(int n=0;n<ref.numNodes();++n)u.var(3)(n,e)*=(1.+octant);
    }
    diag.observe(u,1e-8,false);
    diag.observe(u,2e-8,true);
    for(int i=0;i<8;++i)require(std::abs(diag.row().vertex[i]/pressure-(i+1))<1e-12,
        "A vertex trace is missing, duplicated or mislabelled");
    require(std::abs(diag.row().spread-7./4.5)<1e-12 && diag.peak().time==1e-8 &&
        std::abs(diag.peak().pressure/pressure-8)<1e-12,"Intermediate pressure peak or spread lost");
    model::CenterAssignment3D nearest(h,.005,model::CenterAssignment3D::Domain::Full);
    model::State donor=physics->exterior();donor.head<3>()<<.01,.02,-.03;
    auto moving=h.sample([&](double x,double y,double z)->Eigen::VectorXd {
      return Eigen::Vector3d(x,y,z).norm()<.005?physics->exterior():donor;
    });
    nearest.apply(h,moving);
    bool ok=true;
    for(int e=0;e<h.numElements();++e)for(int n=0;n<ref.numNodes();++n)
      ok=ok && (common::node(moving.values(),n,e)-donor).isZero(0);
    require(ok && nearest.targetNodes()==8,"Full-sphere assignment projected donor momentum");
    if(mpi.isRoot())std::cout<<"Wu full sphere: angular spectrum, six faces, center traces, means and donors OK\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 1;
  }
}
