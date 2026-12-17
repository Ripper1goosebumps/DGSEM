#pragma once
#include "adaptive_wu_air_sf6_implosion_3d.hpp"
#include "wu_stretched_buffer_3d.hpp"
#include <iterator>

namespace dgsem::examples::wu_sf6 {
struct ImplosionDiagnosticConfig3D {
  int radialPoints=257,angularDegree=5,volumeDegree=3;
  double minimumRadius=.0075,focusRadius=.02,pressureJump=.005,compression=1e-8;
  std::vector<double> pressureRadii{.01,.02,.04};
  void validate(double maximum) const {
    if(radialPoints<17 || radialPoints>4097 || angularDegree<2 || angularDegree>12 ||
        volumeDegree<2 || volumeDegree>16 || !std::isfinite(minimumRadius) || minimumRadius<=0 ||
        !std::isfinite(focusRadius) || focusRadius<=minimumRadius || focusRadius>=maximum ||
        !std::isfinite(pressureJump) || pressureJump<=0 || pressureJump>=1 ||
        !std::isfinite(compression) || compression<0 || pressureRadii.empty() || pressureRadii.size()>16)
      throw std::invalid_argument("Invalid implosion probe/tracker configuration");
    for(double r:pressureRadii)if(!std::isfinite(r) || r<=0 || r>maximum)
      throw std::invalid_argument("Fixed pressure radii must lie in the sampled main region");
  }
};

// Canonical positive-side trace on arbitrary rectilinear roots. Only OWNED
// leaves are searched. Root/child ties do not depend on rank or leaf ordering.
inline mechanics::Located locateRectilinear(const AdaptiveLeafLayout3D& layout,
    const std::array<std::vector<double>,3>& axes,int maximumLevel,const Eigen::Vector3d& x) {
  int root[3],counts[3];Eigen::Vector3d t;
  for(int d=0;d<3;++d) {
    const auto& a=axes[d];counts[d]=int(a.size())-1;
    double value=x(d);const double eps=64*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(a.back()));
    auto near=std::lower_bound(a.begin(),a.end(),value);
    if(near!=a.end() && std::abs(*near-value)<=eps)value=*near;
    else if(near!=a.begin() && std::abs(*std::prev(near)-value)<=eps)value=*std::prev(near);
    if(value<a.front() || value>a.back())throw std::invalid_argument("Implosion probe outside root axes");
    root[d]=std::clamp(int(std::upper_bound(a.begin(),a.end(),value)-a.begin())-1,0,counts[d]-1);
    t(d)=(value-a[root[d]])/(a[root[d]+1]-a[root[d]]);
  }
  auto id=CellId3D::root(root[0]+counts[0]*(root[1]+counts[1]*root[2]));
  for(int level=0;level<=maximumLevel;++level) {
    if(layout.contains(id))return {layout.elementIndex(id),2*t-Eigen::Vector3d::Ones(),id};
    int digit=0;
    for(int d=0;d<3;++d) {
      double v=2*t(d);if(std::abs(v-std::round(v))<64*std::numeric_limits<double>::epsilon())v=std::round(v);
      const int bit=std::clamp(int(std::floor(v)),0,1);digit|=bit<<d;t(d)=v-bit;
    }
    if(level<maximumLevel)id=id.child(static_cast<OctChild3D>(digit));
  }
  return {};
}

struct WaveCandidate3D {double radius=0,strength=0,compression=0,width=0;int direction=0;};
struct EventBracket3D {
  double time=std::numeric_limits<double>::quiet_NaN(),lower=time,upper=time;
};
struct WaveTrack3D {
  double inward=std::numeric_limits<double>::quiet_NaN(),outward=inward,interfaceRadius=inward;
  int inwardStatus=0,outwardStatus=0,inwardCandidates=0,outwardCandidates=0;
};
class RadialWaveTracker3D {
 public:
  RadialWaveTracker3D(ImplosionDiagnosticConfig3D config,double initialShock,double dr)
      :config_(std::move(config)),initialShock_(initialShock),dr_(dr),lastIn_(initialShock) {}
  WaveTrack3D update(double time,const Eigen::MatrixXd& profile,double speed,
      const std::vector<WaveCandidate3D>& candidates) {
    WaveTrack3D row;
    for(int j=0;j+1<profile.rows();++j)if(profile(j,3)>=.5 && profile(j+1,3)<.5)
      row.interfaceRadius=dr_*(j+(profile(j,3)-.5)/(profile(j,3)-profile(j+1,3)));
    for(const auto& c:candidates)if(c.direction<0)++row.inwardCandidates;else ++row.outwardCandidates;
    auto select=[&](bool outward,double previous,double lastTime,bool started,int& status) {
      double best=-1,second=-1,radius=std::numeric_limits<double>::quiet_NaN();
      const double travel=std::max(4*dr_,2*std::max(speed,lastSpeed_)*std::max(0.,time-lastTime));
      for(const auto& c:candidates) {
        if(c.direction!=(outward?1:-1) || c.radius<config_.minimumRadius)continue;
        bool eligible;
        if(!outward && !started)eligible=std::abs(c.radius-initialShock_)<=std::max(travel,.2*initialShock_);
        else if(outward && !started)eligible=c.radius<=config_.focusRadius+travel;
        else eligible=outward?(c.radius>=previous-2*dr_ && c.radius<=previous+travel):
            (c.radius<=previous+2*dr_ && c.radius>=previous-travel);
        if(!eligible)continue;
        const double anchor=outward && !started?config_.minimumRadius:previous;
        const double score=c.strength/(1+std::abs(c.radius-anchor)/travel);
        if(score>best){second=best;best=score;radius=c.radius;}else second=std::max(second,score);
      }
      status=best<0?0:second>=.8*best?2:1;
      return status==1?radius:std::numeric_limits<double>::quiet_NaN();
    };
    row.inward=select(false,lastIn_,lastInTime_,inStarted_,row.inwardStatus);
    if(std::isfinite(row.inward)) {
      if(std::isfinite(row.interfaceRadius))crossing(firstImpact_,inGap_,inGapTime_,time,row.inward-row.interfaceRadius,false);
      lastIn_=row.inward;lastInTime_=time;inStarted_=true;
      if(row.inward<=config_.focusRadius && !std::isfinite(focusTime_))focusTime_=time;
    }
    if(std::isfinite(focusTime_)) {
      row.outward=select(true,lastOut_,outStarted_?lastOutTime_:focusTime_,outStarted_,row.outwardStatus);
      if(std::isfinite(row.outward)) {
        if(!outStarted_)outFirstSeen_=time;
        if(std::isfinite(row.interfaceRadius))crossing(reshock_,outGap_,outGapTime_,time,row.outward-row.interfaceRadius,true);
        lastOut_=row.outward;lastOutTime_=time;outStarted_=true;
      }
    }else row.outwardStatus=-1;
    lastSpeed_=speed;return row;
  }
  const EventBracket3D& firstImpact() const {return firstImpact_;}
  const EventBracket3D& reshock() const {return reshock_;}
  double focusTime() const {return focusTime_;}
  double outwardFirstSeen() const {return outFirstSeen_;}
 private:
  static void crossing(EventBracket3D& event,double& old,double& oldTime,
      double time,double gap,bool increasing) {
    if(!std::isfinite(event.time) && std::isfinite(old) && time>oldTime &&
        (increasing?(old<0 && gap>=0):(old>0 && gap<=0))) {
      event.lower=oldTime;event.upper=time;event.time=oldTime+(time-oldTime)*old/(old-gap);
    }
    old=gap;oldTime=time;
  }
  ImplosionDiagnosticConfig3D config_;double initialShock_,dr_,lastIn_,lastInTime_=0,lastOut_=0,lastOutTime_=0,lastSpeed_=0;
  bool inStarted_=false,outStarted_=false;
  double inGap_=std::numeric_limits<double>::quiet_NaN(),outGap_=inGap_,inGapTime_=0,outGapTime_=0;
  double focusTime_=inGap_,outFirstSeen_=inGap_;
  EventBracket3D firstImpact_,reshock_;
};

inline std::vector<WaveCandidate3D> radialCompressionCandidates(const Eigen::MatrixXd& p,
    double dr,double speed,const ImplosionDiagnosticConfig3D& config,bool initial) {
  std::vector<WaveCandidate3D> result;int last=-100;
  for(int j=0;j+1<p.rows();++j) {
    const double dp=p(j+1,1)-p(j,1),du=p(j+1,4)-p(j,4);
    const double strength=std::abs(dp)/std::max(1e-300,.5*(p(j+1,1)+p(j,1)));
    const double compression=-du/std::max(1.,speed);const int direction=dp>0?-1:1;
    if(strength<config.pressureJump || (!initial && compression<config.compression))continue;
    const double radius=(j+.5)*dr;
    if(!result.empty() && j<=last+2 && result.back().direction==direction) {
      result.back().width+=dr*(j-last);
      if(strength>result.back().strength){result.back().radius=radius;result.back().strength=strength;result.back().compression=compression;}
    }else result.push_back({radius,strength,compression,dr,direction});
    last=j;
  }
  return result;
}

class ImplosionDiagnostics3D {
  struct Direction {Eigen::Vector3d value;double weight;};
  struct Stencil {std::size_t point;int element;std::array<int,8> nodes;std::array<double,8> weights;};
 public:
  static std::vector<std::string> channels(){return {"mean","x","y","z","xy","xz","yz","xyz"};}
  const char* eventScope(int channel) const {
    return problem_.parameters().perturbation?(channel==0?"angular_mean_proxy":"directional_ray_proxy"):"unperturbed_radial_proxy";
  }
  ImplosionDiagnostics3D(ImplosionDiagnosticConfig3D config,const BufferRootMesh3D& roots,
      const Problem& problem,int maximumLevel,double maximumRadius)
      :config_(std::move(config)),axes_(roots.axes),problem_(problem),maximumLevel_(maximumLevel),maximum_(maximumRadius) {
    config_.validate(maximum_);dr_=maximum_/(config_.radialPoints-1);
    OrthonormalLegendre1D angles(config_.angularDegree);
    for(int i=0;i<angles.numNodes();++i)for(int j=0;j<angles.numNodes();++j) {
      const double mu=.5*(1+angles.nodes()(i)),phi=.25*pi*(1+angles.nodes()(j)),s=std::sqrt(std::max(0.,1-mu*mu));
      directions_.push_back({{s*std::cos(phi),s*std::sin(phi),mu},.25*angles.weights()(i)*angles.weights()(j)});
    }
    angularCount_=directions_.size();
    for(const Eigen::Vector3d& d:std::vector<Eigen::Vector3d>{{1,0,0},{0,1,0},{0,0,1},{1,1,0},{1,0,1},{0,1,1},{1,1,1}})
      directions_.push_back({d.normalized(),0});
    for(const auto& d:directions_)for(int j=0;j<config_.radialPoints;++j)points_.push_back(j*dr_*d.value);
    ballStart_=points_.size();OrthonormalLegendre1D radial(config_.volumeDegree);
    for(double r:config_.pressureRadii) {
      ballOffsets_.push_back(ballWeights_.size());
      const int segments=std::max(1,int(std::ceil(r/dr_)));
      if(points_.size()+angularCount_*segments*radial.numNodes()>2000000)
        throw std::invalid_argument("Implosion diagnostics exceed two million probes; reduce quadrature/probe counts");
      for(std::size_t d=0;d<angularCount_;++d)for(int cell=0;cell<segments;++cell)
        for(int k=0;k<radial.numNodes();++k) {
          const double s=(cell+.5*(1+radial.nodes()(k)))/segments;points_.push_back(r*s*directions_[d].value);
          ballWeights_.push_back(1.5*radial.weights()(k)*s*s*directions_[d].weight/segments);
        }
    }
    ballOffsets_.push_back(ballWeights_.size());
    for(int c=0;c<8;++c)trackers_.emplace_back(config_,problem.parameters().radius*problem.parameters().shockRatio,dr_);
    pressureMean_.resize(config_.pressureRadii.size());pressurePeak_.assign(pressureMean_.size(),-std::numeric_limits<double>::infinity());
    pressurePeakTime_.assign(pressureMean_.size(),0);
  }
  void open(const std::filesystem::path& output,MPI_Comm comm) {
    adaptiveMPICollectiveTry3D(comm,"Wu diagnostic files",[&]{if(amr_mpi3d::rank(comm)==0) {
      tracks_.open(output/"wave_tracks.csv");candidates_.open(output/"wave_candidates.csv");pressure_.open(output/"fixed_radius_pressure.csv");
      tracks_<<"time,steps,revision,channel,inward_radius_proxy,outward_radius_proxy,interface_radius_proxy,inward_status,outward_status,inward_candidates,outward_candidates,first_impact_estimate,focus_gate_time,outward_first_seen,reshock_estimate,reshock_lower,reshock_upper,probe_dr,interface_perturbed,event_scope\n";
      candidates_<<"time,steps,revision,channel,direction,radius,relative_pressure_jump,normalized_compression,cluster_width,selected_inward,selected_outward\n";
      pressure_<<"time,steps,revision,radius,octant_volume,quadrature_weight_sum,mean_pressure,pressure_integral,peak_mean_pressure,peak_time\n";
      if(!tracks_ || !candidates_ || !pressure_)throw std::runtime_error("Cannot open implosion diagnostics");
    }});
  }
  void observe(const DistributedAdaptiveDGSpatialOperator3D& h,const AdaptiveField3D& u,
      std::uint64_t revision,double time,std::uint64_t steps) {
    if(time==lastTime_ && revision==lastRevision_)return;
    if(revision!=lastRevision_ || !cacheReady_)buildCache(h);
    std::vector<double> values(9*points_.size(),0);
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu fixed physical probes",[&] {
      for(const auto& s:stencils_) {
        for(int k=0;k<8;++k) {
          const State q=mechanics::node(u.values(),s.nodes[k],s.element);const double rho=q(4)+q(5);
          const double p=problem_.equation().pressure(q);
          // Match the solver's wave-speed closure (gamma_mix with p_theta),
          // rather than rebuilding a different EOS from averaged probes.
          const double waveSpeed=q.head<3>().norm()/rho+problem_.equation().soundSpeed(q);
          const std::array<double,8> primitive{{rho,p,problem_.temperature(q),q(5)/rho,q(0)/rho,q(1)/rho,q(2)/rho,waveSpeed}};
          for(int v=0;v<8;++v)values[9*s.point+v]+=s.weights[k]*primitive[v];
        }
        values[9*s.point+8]=1;
      }
    });
    values=amr_mpi3d::reduceVector(values,h.communicator());
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu probe coverage",[&] {
      for(std::size_t j=0;j<points_.size();++j)if(values[9*j+8]!=1)
        throw std::runtime_error("Implosion probe missing or multiply owned after AMR");
    });
    profiles_.assign(8,Eigen::MatrixXd::Zero(config_.radialPoints,5));angularRMS_=Eigen::VectorXd::Zero(config_.radialPoints);
    auto primitive=[&](std::size_t direction,int j) {
      const std::size_t i=(direction*config_.radialPoints+j)*9;
      Eigen::Matrix<double,5,1> v;v<<values[i],values[i+1],values[i+2],values[i+3],
          values[i+4]*directions_[direction].value(0)+values[i+5]*directions_[direction].value(1)+values[i+6]*directions_[direction].value(2);return v;
    };
    for(int j=0;j<config_.radialPoints;++j) {
      for(std::size_t d=0;d<angularCount_;++d)profiles_[0].row(j)+=directions_[d].weight*primitive(d,j).transpose();
      for(int d=0;d<7;++d)profiles_[d+1].row(j)=primitive(angularCount_+d,j).transpose();
      for(std::size_t d=0;d<angularCount_;++d)angularRMS_(j)+=directions_[d].weight*std::pow(primitive(d,j)(1)-profiles_[0](j,1),2);
      angularRMS_(j)=std::sqrt(angularRMS_(j));
    }
    const auto names=channels();rows_.clear();const bool initial=lastTime_<0;
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu wave tracking/output",[&] {
      for(int c=0;c<8;++c) {
        double speed=1;
        const std::size_t firstDirection=c==0?0:angularCount_+c-1;
        const std::size_t endDirection=c==0?angularCount_:firstDirection+1;
        for(std::size_t d=firstDirection;d<endDirection;++d)for(int j=0;j<config_.radialPoints;++j)
          speed=std::max(speed,values[9*(d*config_.radialPoints+j)+7]);
        const auto candidates=radialCompressionCandidates(profiles_[c],dr_,speed,config_,initial);
        const auto row=trackers_[c].update(time,profiles_[c],speed,candidates);rows_.push_back(row);
        if(amr_mpi3d::rank(h.communicator())==0 && tracks_.is_open()) {
          const auto& t=trackers_[c];tracks_<<decimal(time)<<','<<steps<<','<<revision<<','<<names[c]<<','<<std::setprecision(17)
            <<row.inward<<','<<row.outward<<','<<row.interfaceRadius<<','<<row.inwardStatus<<','<<row.outwardStatus<<','<<row.inwardCandidates<<','<<row.outwardCandidates
            <<','<<t.firstImpact().time<<','<<t.focusTime()<<','<<t.outwardFirstSeen()<<','<<t.reshock().time<<','<<t.reshock().lower<<','<<t.reshock().upper<<','<<dr_
            <<','<<problem_.parameters().perturbation<<','<<eventScope(c)<<'\n';
          for(const auto& candidate:candidates)candidates_<<decimal(time)<<','<<steps<<','<<revision<<','<<names[c]<<','<<candidate.direction<<','<<candidate.radius<<','<<candidate.strength
            <<','<<candidate.compression<<','<<candidate.width<<','<<(candidate.radius==row.inward)<<','<<(candidate.radius==row.outward)<<'\n';
        }
      }
      for(std::size_t i=0;i<pressureMean_.size();++i) {
        double p=0,weightSum=0;
        for(std::size_t j=ballOffsets_[i];j<ballOffsets_[i+1];++j) {
          p+=ballWeights_[j]*values[9*(ballStart_+j)+1];weightSum+=ballWeights_[j];
        }
        pressureMean_[i]=p;
        if(p>pressurePeak_[i]){pressurePeak_[i]=p;pressurePeakTime_[i]=time;}
        const double radius=config_.pressureRadii[i],volume=pi*radius*radius*radius/6;
        if(amr_mpi3d::rank(h.communicator())==0 && pressure_.is_open())pressure_<<decimal(time)<<','<<steps<<','<<revision<<','<<std::setprecision(17)<<radius<<','<<volume<<','<<weightSum
            <<','<<p<<','<<p*volume<<','<<pressurePeak_[i]<<','<<pressurePeakTime_[i]<<'\n';
      }
      if(amr_mpi3d::rank(h.communicator())==0 && tracks_.is_open()) {
        tracks_.flush();candidates_.flush();pressure_.flush();
        if(!tracks_ || !candidates_ || !pressure_)throw std::runtime_error("Cannot write implosion diagnostic files");
      }
    });lastTime_=time;lastRevision_=revision;
  }
  void writeProfiles(const std::filesystem::path& path,MPI_Comm comm) const {
    adaptiveMPICollectiveTry3D(comm,"Wu probe profile output",[&]{if(amr_mpi3d::rank(comm)==0) {
      std::ofstream out(path);out<<"channel,radius,rho,pressure,temperature,Y_SF6,radial_velocity,pressure_angular_rms\n"<<std::setprecision(17);
      const auto names=channels();
      for(int c=0;c<8;++c)for(int j=0;j<config_.radialPoints;++j) {
        out<<names[c]<<','<<j*dr_;for(int k=0;k<5;++k)out<<','<<profiles_[c](j,k);
        out<<','<<(c?std::numeric_limits<double>::quiet_NaN():angularRMS_(j))<<'\n';
      }
      if(!out)throw std::runtime_error("Cannot write implosion ray profiles");
    }});
  }
  const std::vector<double>& pressureMean() const {return pressureMean_;}
  const std::vector<double>& pressurePeak() const {return pressurePeak_;}
  const std::vector<double>& pressurePeakTime() const {return pressurePeakTime_;}
  const std::vector<WaveTrack3D>& rows() const {return rows_;}
  const RadialWaveTracker3D& tracker(int channel=0) const {return trackers_.at(channel);}
  const Eigen::MatrixXd& profile(int channel=0) const {return profiles_.at(channel);}
  double time() const {return lastTime_;}
  void writeEvents(const std::filesystem::path& path,MPI_Comm comm) const {
    adaptiveMPICollectiveTry3D(comm,"Wu wave event summary",[&]{if(amr_mpi3d::rank(comm)==0) {
      std::ofstream out(path);out<<"channel,first_impact_estimate,first_impact_lower,first_impact_upper,focus_gate_time,outward_first_seen,reshock_estimate,reshock_lower,reshock_upper,interface_perturbed,event_scope\n";
      const auto names=channels();
      for(int c=0;c<8;++c) {
        const auto& t=trackers_[c];out<<names[c]<<','<<decimal(t.firstImpact().time)<<','<<decimal(t.firstImpact().lower)<<','<<decimal(t.firstImpact().upper)
          <<','<<decimal(t.focusTime())<<','<<decimal(t.outwardFirstSeen())<<','<<decimal(t.reshock().time)<<','<<decimal(t.reshock().lower)<<','<<decimal(t.reshock().upper)
          <<','<<problem_.parameters().perturbation<<','<<eventScope(c)<<'\n';
      }
      if(!out)throw std::runtime_error("Cannot write Wu wave events");
    }});
  }
 private:
  void buildCache(const DistributedAdaptiveDGSpatialOperator3D& h) {
    adaptiveMPICollectiveTry3D(h.communicator(),"Wu diagnostic stencil rebuild",[&] {
      stencils_.clear();const auto& nodes=h.reference().nodes1D();
      for(std::size_t i=0;i<points_.size();++i) {
        const auto location=locateRectilinear(h.layout(),axes_,maximumLevel_,points_[i]);
        if(location.element<0)continue;
        int low[3];double fraction[3];
        for(int d=0;d<3;++d) {
          low[d]=std::clamp(int(std::upper_bound(nodes.data(),nodes.data()+nodes.size(),location.logical(d))-nodes.data())-1,0,int(nodes.size())-2);
          fraction[d]=std::clamp((location.logical(d)-nodes(low[d]))/(nodes(low[d]+1)-nodes(low[d])),0.,1.);
        }
        Stencil s;s.point=i;s.element=location.element;
        for(int b=0;b<8;++b) {
          int index[3];double weight=1;
          for(int d=0;d<3;++d){const int bit=(b>>d)&1;index[d]=low[d]+bit;weight*=bit?fraction[d]:1-fraction[d];}
          s.nodes[b]=h.reference().volumeNodeIndex(index[0],index[1],index[2]);s.weights[b]=weight;
        }
        stencils_.push_back(s);
      }
    });cacheReady_=true;
  }
  ImplosionDiagnosticConfig3D config_;std::array<std::vector<double>,3> axes_;const Problem& problem_;
  int maximumLevel_;double maximum_,dr_=0,lastTime_=-1;
  std::uint64_t lastRevision_=std::numeric_limits<std::uint64_t>::max();bool cacheReady_=false;
  std::size_t angularCount_=0,ballStart_=0;
  std::vector<Direction> directions_;std::vector<Eigen::Vector3d> points_;std::vector<double> ballWeights_;
  std::vector<std::size_t> ballOffsets_;
  std::vector<Stencil> stencils_;std::vector<RadialWaveTracker3D> trackers_;std::vector<WaveTrack3D> rows_;
  std::vector<Eigen::MatrixXd> profiles_;Eigen::VectorXd angularRMS_;
  std::vector<double> pressureMean_,pressurePeak_,pressurePeakTime_;
  std::ofstream tracks_,candidates_,pressure_;
};
} // namespace dgsem::examples::wu_sf6
