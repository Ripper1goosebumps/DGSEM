#pragma once
#include "wu_full_sphere_interface_3d.hpp"
#include <map>

namespace dgsem::examples::wu_sf6 {

// Fixed-mesh observer. Origin traces are kept separate, including at MPI interfaces.
class FullCenterDiagnostics3D {
  using Operator=DistributedAdaptiveDGSpatialOperator3D;
  struct Node {int e,n,slot;Eigen::Vector3d x;};
  struct WeightedNode {int e,n;std::array<double,3> w;};
  static constexpr std::array<double,3> radii{{.01,.02,.04}};
 public:
  struct Peak {
    double pressure=-1,time=0;
    Eigen::Vector3d x=Eigen::Vector3d::Zero();
  };
  struct Observation {
    Peak current;
    std::array<double,8> vertex{};
    std::array<double,3> mean{};
    double spread=0,temperature=0,density=0,alpha=0,energy=0;
  };
  FullCenterDiagnostics3D(const Operator& h,const Problem& p,const std::array<int,3>& base,int levels)
      : h_(h),problem_(p),comm_(h.communicator()) {
    std::vector<double> checks(11);
    adaptiveMPICollectiveTry3D(comm_,"Wu full center stencils",[&]{
      const auto& g=h.localGeometry().elements();
      bool touches=false;
      for(int e=0;e<h.numElements();++e) {
        const auto box=adaptiveCartesianCellBounds3D(h,e);
        const double distance=box.low.cwiseMax(-box.high).cwiseMax(0.).norm();
        if(distance>radii.back()+1e-13)continue;
        touches=true;
        if(distance>radii[1]+1e-13)continue;
        const int k=h.localKnownIndex(e);
        for(int n=0;n<h.reference().numNodes();++n) {
          Eigen::Vector3d x(g.x(n,k),g.y(n,k),g.z(n,k));
          if(x.norm()>radii[1]+1e-13)continue;
          int slot=-1;
          if(x.norm()<1e-13) {
            slot=0;x.setZero();
            for(int d=0;d<3;++d)if(box.low(d)+box.high(d)>0)slot|=1<<d;
            ++checks[slot];
          }
          nodes_.push_back({e,n,slot,x});
        }
      }
      if(touches)buildWeights(base,levels);
      for(const auto& n:weights_)for(int j=0;j<3;++j)checks[8+j]+=n.w[j];
    });
    checks=amr_mpi3d::reduceVector(checks,comm_);
    for(int i=0;i<8;++i)if(checks[i]!=1)throw std::runtime_error("Expected one DG trace per octant at the origin");
    for(int i=8;i<11;++i)if(std::abs(checks[i]-1)>1e-10)throw std::runtime_error("Incomplete fixed-volume pressure quadrature");
  }

  // The pointwise pressure maximum is tracked at every accepted state,
  // even when no CSV or VTK event is due. Ties prefer the smallest radius.
  void observe(const AdaptiveField3D& u,double time,bool detailed) {
    Peak local;local.time=time;
    double density=0,temperature=0;
    auto earlier=[](const Eigen::Vector3d& a,const Eigen::Vector3d& b) {
      return std::array<double,4>{{a.squaredNorm(),a.x(),a.y(),a.z()}} <
             std::array<double,4>{{b.squaredNorm(),b.x(),b.y(),b.z()}};
    };
    for(const auto& n:nodes_) {
      const State q=mechanics::node(u.values(),n.n,n.e);
      const double pressure=problem_.equation().pressure(q);
      if(pressure>local.pressure || (pressure==local.pressure && earlier(n.x,local.x)))
        local={pressure,time,n.x};
      if(detailed) {
        density=std::max(density,q(4)+q(5));
        temperature=std::max(temperature,problem_.temperature(q));
      }
    }
    const double pmax=mpiAllReduceMax(local.pressure,comm_);
    if(!detailed && pmax<=peak_.pressure)return;
    bool chosen=local.pressure==pmax;
    Peak current;current.pressure=pmax;current.time=time;
    const double inf=std::numeric_limits<double>::infinity();
    const double r2=mpiAllReduceMin(chosen?local.x.squaredNorm():inf,comm_);
    chosen=chosen && local.x.squaredNorm()==r2;
    for(int d=0;d<3;++d) {
      current.x[d]=mpiAllReduceMin(chosen?local.x[d]:inf,comm_);
      chosen=chosen && local.x[d]==current.x[d];
    }
    if(pmax>peak_.pressure)peak_=current;
    if(!detailed)return;
    row_.current=current;
    const auto alpha=h_.computeBlendingWeights(u);
    double maxAlpha=0;
    std::vector<double> sums(12);
    for(const auto& n:nodes_) {
      maxAlpha=std::max(maxAlpha,alpha(n.e));
      if(n.slot>=0)sums[n.slot]=problem_.equation().pressure(mechanics::node(u.values(),n.n,n.e));
    }
    for(const auto& n:weights_) {
      const State q=mechanics::node(u.values(),n.n,n.e);
      const double pressure=problem_.equation().pressure(q);
      for(int j=0;j<3;++j)sums[8+j]+=n.w[j]*pressure;
      sums[11]+=n.w[1]*q(3);
    }
    sums=amr_mpi3d::reduceVector(sums,comm_);
    std::copy_n(sums.begin(),8,row_.vertex.begin());
    std::copy_n(sums.begin()+8,3,row_.mean.begin());
    const auto extrema=std::minmax_element(row_.vertex.begin(),row_.vertex.end());
    const double mean=std::accumulate(row_.vertex.begin(),row_.vertex.end(),0.)/8;
    row_.spread=(*extrema.second-*extrema.first)/mean;
    row_.energy=sums[11]*(4*pi/3)*std::pow(radii[1],3);
    const auto maxima=amr_mpi3d::reduceVector({density,temperature,maxAlpha},comm_,true);
    row_.density=maxima[0];row_.temperature=maxima[1];row_.alpha=maxima[2];
  }
  const Observation& row() const {return row_;}
  const Peak& peak() const {return peak_;}
  static void header(std::ostream& out) {
    out<<"time,steps,dt,rejected_attempts,center_pressure_max,center_temperature_max,center_density_max,"
       <<"center_pressure_mean_r10,center_pressure_mean_r20,center_pressure_mean_r40,center_energy_r20,"
       <<"center_hg_alpha_max,center_vertex_pressure_spread";
    for(int i=0;i<8;++i)out<<",vertex_pressure_"<<i;
    out<<",pmax_x,pmax_y,pmax_z,pmax_r,peak_pressure_to_date,focus_time,focus_x,focus_y,focus_z,focus_r\n";
  }
  void write(std::ostream& out,std::uint64_t steps,double dt,std::uint64_t rejected) const {
    out<<decimal(row_.current.time)<<','<<steps<<','<<std::setprecision(17)<<dt<<','<<rejected
       <<','<<row_.current.pressure<<','<<row_.temperature<<','<<row_.density;
    for(double m:row_.mean)out<<','<<m;
    out<<','<<row_.energy<<','<<row_.alpha<<','<<row_.spread;
    for(double p:row_.vertex)out<<','<<p;
    for(int d=0;d<3;++d)out<<','<<row_.current.x[d];
    out<<','<<row_.current.x.norm()<<','<<peak_.pressure<<','<<decimal(peak_.time);
    for(int d=0;d<3;++d)out<<','<<peak_.x[d];
    out<<','<<peak_.x.norm()<<'\n';out.flush();
    if(!out)throw std::runtime_error("Cannot write center diagnostics");
  }
 private:
  // Integrate the piecewise trilinear nodal fields over physical balls.
  // Collapse angular/radial cubature into local nodal weights just once.
  void buildWeights(const std::array<int,3>& base,int levels) {
    const auto& lgl=h_.reference().nodes1D();
    const Eigen::Vector3d half=Eigen::Vector3d::Constant(problem_.parameters().length);
    const auto radial=WuMirrorPerturbation3D::quadrature(4);
    const auto angular=sh::angularGrid(20,40);
    std::map<std::pair<int,int>,std::array<double,3>> aggregate;
    for(int j=0;j<3;++j) {
      const int panels=int(std::ceil(radii[j]/.001));
      for(int i=0;i<panels;++i)for(int k=0;k<4;++k)for(const auto& dir:angular) {
        const double s=(i+radial.nodes[k])/panels;
        const auto point=mechanics::locate(h_.layout(),-half,half,base,levels,radii[j]*s*dir.direction);
        if(point.element<0)continue;
        int low[3];double fraction[3];
        for(int d=0;d<3;++d) {
          const double v=point.logical(d);
          low[d]=std::clamp(int(std::upper_bound(lgl.data(),lgl.data()+lgl.size(),v)-lgl.data())-1,0,int(lgl.size())-2);
          fraction[d]=std::clamp((v-lgl(low[d]))/(lgl(low[d]+1)-lgl(low[d])),0.,1.);
        }
        for(int b=0;b<8;++b) {
          int ix[3];double w=3*s*s*dir.weight*radial.weights[k]/panels;
          for(int d=0;d<3;++d) {
            const int bit=(b>>d)&1;ix[d]=low[d]+bit;w*=bit?fraction[d]:1-fraction[d];
          }
          const int n=h_.reference().volumeNodeIndex(ix[0],ix[1],ix[2]);
          aggregate[{point.element,n}][j]+=w;
        }
      }
    }
    for(const auto& item:aggregate)weights_.push_back({item.first.first,item.first.second,item.second});
  }
  const Operator& h_;
  const Problem& problem_;
  MPI_Comm comm_;
  std::vector<Node> nodes_;
  std::vector<WeightedNode> weights_;
  Observation row_;
  Peak peak_;
};
} // namespace dgsem::examples::wu_sf6
