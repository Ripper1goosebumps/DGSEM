#pragma once
#include "wu_air_sf6_implosion_3d.hpp"
#include "dgsem/operators/3d/distributed_adaptive_runtime_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <tuple>

namespace dgsem::examples::wu_sf6 {

struct CenterAssignmentAudit3D {
  State change=State::Zero();
  // Sum of quadrature-weighted absolute POINT changes, before MPI reduction.
  State absolute=State::Zero();
};
struct CenterStepAudit3D {
  State change=State::Zero(),absolute=State::Zero(),rawAbsolute=State::Zero();
  State positivity=State::Zero();
  std::uint64_t calls=0;
};
inline State localIntegral(const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& u) {
  State value=State::Zero();
  for(int e=0;e<h.numElements();++e)for(int n=0;n<h.reference().numNodes();++n)
    for(int v=0;v<7;++v)
      value(v)+=h.reference().weights()(n)*h.ownedJacobians()(n,e)*u.var(v)(n,e);
  return value;
}
inline CenterStepAudit3D globalCenterAudit(CenterStepAudit3D a,MPI_Comm comm) {
  std::vector<double> values;
  for(const State* s:{&a.change,&a.absolute,&a.rawAbsolute,&a.positivity})
    for(int v=0;v<7;++v)values.push_back((*s)(v));
  values=amr_mpi3d::reduceVector(values,comm);int k=0;
  for(State* s:{&a.change,&a.absolute,&a.rawAbsolute,&a.positivity})
    for(int v=0;v<7;++v)(*s)(v)=values[k++];
  return a;
}

// A numerical core extension, NOT an immersed reflecting wall. Geometry-only
// donor requests are rebuilt after AMR/migration. Stages exchange only selected
// complete donor states; neither the global mesh nor its nodal values gather.
class CenterAssignment3D {
  struct Point {
    Eigen::Vector3d x;
    CellId3D cell;
    int e=0,n=0;
  };
  struct Target {Point point;double weight=0;int owner=-1;std::size_t slot=0;double distance=0;};
  struct Tree {int point=-1,left=-1,right=-1,axis=0;};
 public:
  enum class Domain {Octant,Full};
  CenterAssignment3D(const DistributedAdaptiveDGSpatialOperator3D& h,double radius,
                     Domain domain=Domain::Octant)
      :layout_(h.layout()),radius_(radius),nodes_(h.reference().numNodes()),domain_(domain) {
    const auto comm=h.communicator();const int ranks=amr_mpi3d::size(comm);
    adaptiveMPICollectiveTry3D(comm,"Wu center geometry",[&] {
      if(!std::isfinite(radius) || radius<0 || (radius>0 &&
          !std::isnormal(radius*radius*std::numeric_limits<double>::epsilon())))
        throw std::invalid_argument("Invalid center assignment radius");
      requests_.resize(ranks);receiveSizes_.resize(ranks);
    });
    if(mpiAllReduceMin(radius,comm)!=mpiAllReduceMax(radius,comm))
      throw std::invalid_argument("All ranks must use the same center assignment radius");
    if(radius==0)return;
    double minimum=std::numeric_limits<double>::infinity();
    std::uint64_t elements=0;
    const auto& g=h.localGeometry().elements();
    adaptiveMPICollectiveTry3D(comm,"Wu center targets",[&] {
      for(int e=0;e<h.numElements();++e) {
        bool touched=false;const int k=h.localKnownIndex(e);
        for(int n=0;n<nodes_;++n) {
          Point p{{g.x(n,k),g.y(n,k),g.z(n,k)},h.layout().cell(e),e,n};
          const double r=p.x.norm();
          if(r<radius) {
            const double weight=h.reference().weights()(n)*h.ownedJacobians()(n,e);
            targets_.push_back({p,weight});volume_+=weight;touched=true;
          }else minimum=std::min(minimum,r);
        }
        elements+=touched;
      }
    });
    const auto counts=amr_mpi3d::gatherWords({targets_.size(),elements},comm);
    for(std::size_t i=0;i<counts.size();i+=2){targetNodes_+=counts[i];targetElements_+=counts[i+1];}
    volume_=mpiAllReduceSum(volume_,comm);
    if(!targetNodes_)return;
    minimum=mpiAllReduceMin(minimum,comm);
    if(!std::isfinite(minimum))throw std::invalid_argument("Center assignment has no exterior donor node");
    donorMinimumRadius_=minimum;
    // A donor at minimum radius provides distance <= minimum+|target|.
    // Reverse triangle inequality therefore excludes every r>minimum+2*Rc.
    const double band=minimum+2*radius;
    std::vector<Point> candidates;std::vector<Tree> tree;
    Eigen::Vector3d low=Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()),high=-low;
    adaptiveMPICollectiveTry3D(comm,"Wu center local donor tree",[&] {
      for(int e=0;e<h.numElements();++e) {
        const int k=h.localKnownIndex(e);
        for(int n=0;n<nodes_;++n) {
          const Eigen::Vector3d x(g.x(n,k),g.y(n,k),g.z(n,k));const double r=x.norm();
          if(r>=radius && r<=band+64*std::numeric_limits<double>::epsilon()*band) {
            candidates.push_back({x,h.layout().cell(e),e,n});low=low.cwiseMin(x);high=high.cwiseMax(x);
          }
        }
      }
      if(candidates.size()>std::size_t(std::numeric_limits<int>::max()))
        throw std::overflow_error("Too many local center donor nodes");
      std::vector<int> order(candidates.size());std::iota(order.begin(),order.end(),0);
      buildTree(candidates,order,0,int(order.size()),0,tree);
    });
    std::vector<std::uint64_t> box{candidates.size()};
    for(int d=0;d<3;++d)box.push_back(word(low(d)));
    for(int d=0;d<3;++d)box.push_back(word(high(d)));
    const auto boxes=amr_mpi3d::gatherWords(box,comm);
    std::vector<std::vector<double>> query(ranks);
    adaptiveMPICollectiveTry3D(comm,"Wu center donor queries",[&] {
      for(std::size_t i=0;i<targets_.size();++i) {
        const auto& x=targets_[i].point.x;const double bound=std::pow(minimum+x.norm(),2);
        for(int p=0;p<ranks;++p)if(boxes[7*p]) {
          double distance=0;
          for(int d=0;d<3;++d){const double delta=std::max({number(boxes[7*p+1+d])-x(d),0.,x(d)-number(boxes[7*p+4+d])});distance+=delta*delta;}
          if(distance<=bound+tolerance(bound))
            query[p].insert(query[p].end(),{double(i),x(0),x(1),x(2)});
        }
      }
    });
    const auto incoming=amr_mpi3d::exchange(query,comm,2910);
    std::vector<std::vector<std::uint64_t>> reply(ranks);
    std::vector<std::vector<double>> distances(ranks);
    adaptiveMPICollectiveTry3D(comm,"Wu center nearest donor search",[&] {
      for(int p=0;p<ranks;++p)for(std::size_t i=0;i<incoming[p].size();i+=4) {
        const Eigen::Vector3d x(incoming[p][i+1],incoming[p][i+2],incoming[p][i+3]);
        int best=-1;double distance=std::numeric_limits<double>::infinity();
        nearest(candidates,tree,0,x,best,distance);
        if(best<0)throw std::logic_error("Empty queried center donor tree");
        const auto& b=candidates[best];
        reply[p].insert(reply[p].end(),{std::uint64_t(incoming[p][i]),std::uint64_t(b.e),std::uint64_t(b.n),b.cell.rootId(),b.cell.mortonPath(),std::uint64_t(b.cell.level())});
        distances[p].push_back(distance);
      }
    });
    const auto answers=amr_mpi3d::exchange(reply,comm,2911);
    const auto answerDistances=amr_mpi3d::exchange(distances,comm,2912);
    adaptiveMPICollectiveTry3D(comm,"Wu center compile donor requests",[&] {
      std::vector<Point> best(targets_.size());std::vector<double> bestDistance(targets_.size(),std::numeric_limits<double>::infinity());
      for(int p=0;p<ranks;++p)for(std::size_t j=0;j<answers[p].size();j+=6) {
        const auto& a=answers[p];const auto i=std::size_t(a[j]);
        Point donor{{0,0,0},CellId3D(a[j+3],a[j+4],int(a[j+5])),int(a[j+1]),int(a[j+2])};
        const double d=answerDistances[p][j/6];
        if(targets_[i].owner<0 || better(d,donor,bestDistance[i],best[i])) {
          best[i]=donor;bestDistance[i]=d;targets_[i].owner=p;
        }
      }
      for(std::size_t i=0;i<targets_.size();++i) {
        auto& t=targets_[i];if(t.owner<0)throw std::logic_error("Missing center exterior donor");
        t.distance=std::sqrt(bestDistance[i]);maximumDistance_=std::max(maximumDistance_,t.distance);
        requests_[t.owner].push_back(std::uint64_t(best[i].e)*nodes_+best[i].n);
      }
      for(auto& r:requests_){std::sort(r.begin(),r.end());r.erase(std::unique(r.begin(),r.end()),r.end());}
      for(std::size_t i=0;i<targets_.size();++i) {
        auto& t=targets_[i];const auto& r=requests_[t.owner];
        t.slot=std::lower_bound(r.begin(),r.end(),std::uint64_t(best[i].e)*nodes_+best[i].n)-r.begin();
      }
      for(int p=0;p<ranks;++p)receiveSizes_[p]=7*requests_[p].size();
    });
    incomingRequests_=amr_mpi3d::exchange(requests_,comm,2913);
    double remote=0;for(const auto& t:targets_)remote+=t.owner!=amr_mpi3d::rank(comm);
    remoteTargets_=std::uint64_t(mpiAllReduceSum(remote,comm));
    maximumDistance_=mpiAllReduceMax(maximumDistance_,comm);
  }
  double radius() const {return radius_;}
  std::uint64_t targetNodes() const {return targetNodes_;}
  std::uint64_t targetElements() const {return targetElements_;}
  std::uint64_t remoteTargetNodes() const {return remoteTargets_;}
  double quadratureVolume() const {return volume_;}
  double maximumDonorDistance() const {return maximumDistance_;}
  double donorMinimumRadius() const {return donorMinimumRadius_;}
  double distance(int element,int node) const {
    // Targets are stored in element/node order.
    const auto i=std::lower_bound(targets_.begin(),targets_.end(),std::pair<int,int>{element,node},
      [](const Target& t,const auto& key){return std::pair<int,int>{t.point.e,t.point.n}<key;});
    return i!=targets_.end() && i->point.e==element && i->point.n==node?i->distance:0.;
  }
  CenterAssignmentAudit3D apply(const DistributedAdaptiveDGSpatialOperator3D& h,
      AdaptiveField3D& u) const {
    CenterAssignmentAudit3D audit;
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu center layout",[&] {
      if(u.layout()!=layout_ || h.layout()!=layout_ || u.numVars()!=7 || u.numNodesPerElement()!=nodes_)
        throw std::invalid_argument("Rebuild center assignment after mesh/ownership changes");
    });
    if(!targetNodes_)return audit;
    std::vector<std::vector<double>> send(incomingRequests_.size());
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu center donor states",[&] {
      for(std::size_t p=0;p<send.size();++p)for(auto index:incomingRequests_[p]) {
        const int e=int(index/nodes_),n=int(index%nodes_);
        for(int v=0;v<7;++v)send[p].push_back(u.var(v)(n,e));
      }
    });
    // Complete the snapshot exchange before overwriting ANY target node.
    const auto values=amr_mpi3d::exchangeKnown(send,receiveSizes_,h.communicator(),2914);
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu center assignment",[&] {
      for(const auto& t:targets_) {
        State q;for(int v=0;v<7;++v)q(v)=values[t.owner][7*t.slot+v];
        const double rho=q(4)+q(5);
        if(!q.allFinite() || q(4)<0 || q(5)<0 || !std::isfinite(rho) || rho<=0 || q(6)<=0)
          throw HyperbolicPositivityFailure3D("Wu center exterior donor is inadmissible");
        const double internal=q(3)-.5*q.head<3>().squaredNorm()/rho;
        // A mirror-plane node must not inherit a donor's normal momentum.
        // Remove only that kinetic energy, retaining donor p,T,Y and theta.
        bool projected=false;
        if(domain_==Domain::Octant)for(int d=0;d<3;++d)if(std::abs(t.point.x(d))<=64*std::numeric_limits<double>::epsilon()*radius_ && q(d)!=0) {
          q(d)=0;projected=true;
        }
        if(projected)q(3)=internal+.5*q.head<3>().squaredNorm()/rho;
        if(!q.allFinite() || !std::isfinite(internal) || internal<=0)
          throw HyperbolicPositivityFailure3D("Wu center exterior donor is inadmissible");
        for(int v=0;v<7;++v) {
          const double delta=q(v)-u.var(v)(t.point.n,t.point.e);
          audit.change(v)+=t.weight*delta;audit.absolute(v)+=t.weight*std::abs(delta);
          u.var(v)(t.point.n,t.point.e)=q(v);
        }
      }
    });return audit;
  }
 private:
  static std::uint64_t word(double v){std::uint64_t result;std::memcpy(&result,&v,sizeof(v));return result;}
  static double number(std::uint64_t v){double result;std::memcpy(&result,&v,sizeof(v));return result;}
  double tolerance(double distance) const {return 64*std::numeric_limits<double>::epsilon()*std::max(radius_*radius_,distance);}
  bool better(double d,const Point& p,double old,const Point& q) const {
    if(!std::isfinite(old))return true;
    // Quantize distance for a transitive, partition-independent tie rule.
    const double unit=64*std::numeric_limits<double>::epsilon()*radius_*radius_;
    const double a=std::floor(d/unit),b=std::floor(old/unit);
    if(a!=b)return a<b;
    return p.cell<q.cell || (p.cell==q.cell && p.n<q.n);
  }
  static int buildTree(const std::vector<Point>& points,std::vector<int>& order,
      int lo,int hi,int depth,std::vector<Tree>& tree) {
    if(lo==hi)return -1;const int axis=depth%3,mid=lo+(hi-lo)/2;
    std::nth_element(order.begin()+lo,order.begin()+mid,order.begin()+hi,
      [&](int a,int b){return points[a].x(axis)<points[b].x(axis);});
    const int index=int(tree.size());tree.push_back({order[mid],-1,-1,axis});
    const int left=buildTree(points,order,lo,mid,depth+1,tree),right=buildTree(points,order,mid+1,hi,depth+1,tree);
    tree[index].left=left;tree[index].right=right;return index;
  }
  void nearest(const std::vector<Point>& points,const std::vector<Tree>& tree,
      int index,const Eigen::Vector3d& x,int& best,double& distance) const {
    if(index<0 || tree.empty())return;const auto& t=tree[index];const auto& p=points[t.point];
    const double d=(p.x-x).squaredNorm();
    if(best<0 || better(d,p,distance,points[best])){best=t.point;distance=d;}
    const double delta=x(t.axis)-p.x(t.axis);
    nearest(points,tree,delta<0?t.left:t.right,x,best,distance);
    if(delta*delta<=distance+tolerance(distance))nearest(points,tree,delta<0?t.right:t.left,x,best,distance);
  }
  AdaptiveLeafLayout3D layout_;double radius_;int nodes_;Domain domain_;
  std::uint64_t targetNodes_=0,targetElements_=0,remoteTargets_=0;
  double volume_=0,maximumDistance_=0,donorMinimumRadius_=0;
  std::vector<Target> targets_;
  std::vector<std::vector<std::uint64_t>> requests_,incomingRequests_;
  std::vector<std::uint64_t> receiveSizes_;
};
} // namespace dgsem::examples::wu_sf6
