#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace dgsem::examples::pullin_implosion {

struct PonchautOptions {
  int intervals=2048,tableIntervals=512,timeIntervals=128;
  double launchMach=1.005,maximumXi=32,cfl=.3,recordLogStep=.002;
  void validate() const {
    if(intervals<64 || intervals>16384 || tableIntervals<32 || tableIntervals>intervals ||
        timeIntervals<2 || timeIntervals>4096 || !std::isfinite(launchMach) || launchMach<1.002 || launchMach>1.1 ||
        !std::isfinite(maximumXi) || maximumXi<4 || maximumXi>1024 || cfl<=0 || cfl>.4 ||
        !std::isfinite(cfl) || !std::isfinite(recordLogStep) || recordLogStep<=0 || recordLogStep>.02)
      throw std::invalid_argument("Invalid Ponchaut characteristic preparation settings.");
  }
};

// Finite-strength, shock-fitted spherical Euler characteristics, inspired by
// Ponchaut et al., JFM 560 (2006), Sections 2 and 4. This implementation uses
// x=log(r/Rs), ell=log(Rlaunch/Rs), rather than the paper's eta/theta mesh.
// Q=(log(p/p0), u/a0, log[(p/p0)/(rho/rho0)^gamma]). Exact finite-Mach RH
// values are imposed on the tracked shock at EVERY RK stage. No strong-shock
// density/pressure shape is rescaled and no temperature/entropy clipping is used.
class PonchautBackground {
 public:
  using Values=std::array<double,3>;
  struct Frame {double time=0,radius=0,mach=0;std::vector<Values> values;};
  PonchautBackground()=default;
  PonchautBackground(double gamma,double density,double pressure,double sound,
      double radius,double shockRatio,double targetMach,double endTime,double maximumRadius,
      PonchautOptions options={})
      :options_(options),gamma_(gamma),rho0_(density),p0_(pressure),sound_(sound),radius_(radius),
        initialRadius_(radius*shockRatio),targetMach_(targetMach),endTime_(endTime),maximumRadius_(maximumRadius) {
    options_.validate();
    if(gamma<=1 || density<=0 || pressure<=0 || sound<=0 || radius<=0 || shockRatio<=1 ||
        targetMach<=options.launchMach || targetMach>2 || endTime<0 || maximumRadius<=initialRadius_)
      throw std::invalid_argument("Invalid finite-strength spherical background specification (launch Mach < target Mach <= 2).");
    build(shockRatio);
  }
  const PonchautOptions& options() const {return options_;}
  double initialMach() const {return frames_.front().mach;}
  double nominalImpactTime() const {return impactTime_;}
  double coverageTime() const {return frames_.back().time;}
  double radius(double time) const {return bracket(time).radius;}
  double mach(double time) const {return bracket(time).mach;}
  double speed(double time) const {return -sound_*mach(time);}
  double weakTimeRatio() const {return weakTimeRatio_;}
  int preparationSteps() const {return preparationSteps_;}
  int frameCount() const {return static_cast<int>(frames_.size());}
  const std::vector<Frame>& frames() const {return frames_;}
  // rho, radial velocity, p. Cubic log-p/u interpolation gives smooth radial
  // gradients; entropy stays linear to retain its advected bounds. Density and
  // pressure stay positive. The shock node is reconstructed from exact RH.
  Values radial(double r,double time) const {
    const auto b=bracket(time);
    if(r<b.radius)return {rho0_,0,p0_};
    const double x=std::log(std::max(1.,r/b.radius)),limit=std::log(options_.maximumXi);
    if(x>limit+1e-12)throw std::invalid_argument("Ponchaut profile does not cover this radius; increase background-xi-max.");
    const double s=std::clamp(x/limit*options_.tableIntervals,0.,double(options_.tableIntervals));
    const int j=std::min(options_.tableIntervals-1,static_cast<int>(s));const double f=s-j;
    const auto node=[&](int k){return k==0?shock(b.mach):sample(frames_,b,k);};
    const auto a=node(j),c=node(j+1);Values q{};
    for(int v=0;v<2;++v) {
      const double left=j==0?(-3*a[v]+4*c[v]-node(2)[v])/2:(c[v]-node(j-1)[v])/2;
      const double right=j+1==options_.tableIntervals?(3*c[v]-4*a[v]+node(j-1)[v])/2:(node(j+2)[v]-a[v])/2;
      const double f2=f*f,f3=f2*f;
      q[v]=(2*f3-3*f2+1)*a[v]+(f3-2*f2+f)*left+(-2*f3+3*f2)*c[v]+(f3-f2)*right;
    }
    q[2]=(1-f)*a[2]+f*c[2];
    return {rho0_*std::exp((q[0]-q[2])/gamma_),sound_*q[1],p0_*std::exp(q[0])};
  }
  // Compact in-memory MPI payload. These are newly generated background data,
  // never read from an older example or from a physical reference CSV.
  std::vector<double> pack() const {
    std::vector<double> data{1,gamma_,rho0_,p0_,sound_,radius_,initialRadius_,targetMach_,endTime_,maximumRadius_,
      impactTime_,weakTimeRatio_,double(preparationSteps_),double(options_.intervals),double(options_.tableIntervals),
      double(options_.timeIntervals),options_.launchMach,options_.maximumXi,options_.cfl,options_.recordLogStep,double(frames_.size())};
    data.reserve(21+frames_.size()*(3+3*(options_.tableIntervals+1)));
    for(const auto& frame:frames_) {
      data.insert(data.end(),{frame.time,frame.radius,frame.mach});
      for(const auto& q:frame.values)data.insert(data.end(),q.begin(),q.end());
    }
    return data;
  }
  void unpack(const std::vector<double>& data) {
    if(data.size()<21 || data[0]!=1)throw std::invalid_argument("Invalid generated Ponchaut payload.");
    gamma_=data[1];rho0_=data[2];p0_=data[3];sound_=data[4];radius_=data[5];initialRadius_=data[6];targetMach_=data[7];endTime_=data[8];maximumRadius_=data[9];
    impactTime_=data[10];weakTimeRatio_=data[11];preparationSteps_=static_cast<int>(data[12]);
    options_.intervals=static_cast<int>(data[13]);options_.tableIntervals=static_cast<int>(data[14]);options_.timeIntervals=static_cast<int>(data[15]);
    options_.launchMach=data[16];options_.maximumXi=data[17];options_.cfl=data[18];options_.recordLogStep=data[19];options_.validate();
    const int count=static_cast<int>(data[20]);
    if(count<2 || data.size()!=21+std::size_t(count)*(3+3*(options_.tableIntervals+1)))throw std::invalid_argument("Truncated Ponchaut payload.");
    frames_.resize(count);std::size_t offset=21;
    for(auto& frame:frames_) {
      frame.time=data[offset++];frame.radius=data[offset++];frame.mach=data[offset++];frame.values.resize(options_.tableIntervals+1);
      for(auto& q:frame.values)for(double& v:q)v=data[offset++];
    }
  }
 private:
  struct Bracket {int lo,hi;double f,radius,mach;};
  struct Raw {double ell,time,mach;std::vector<Values> values;};
  Values shock(double m) const {
    const double pressure=1+2*gamma_/(gamma_+1)*(m*m-1);
    const double compression=(gamma_+1)*m*m/((gamma_-1)*m*m+2);
    return {std::log(pressure),-2/(gamma_+1)*(m-1/m),std::log(pressure)-gamma_*std::log(compression)};
  }
  static Values sample(const std::vector<Frame>& frames,const Bracket& b,int j) {
    Values q{};for(int v=0;v<3;++v)q[v]=(1-b.f)*frames[b.lo].values[j][v]+b.f*frames[b.hi].values[j][v];return q;
  }
  Bracket bracket(double t) const {
    if(frames_.size()<2 || !std::isfinite(t) || t< -1e-16 || t>coverageTime()+1e-15)
      throw std::invalid_argument("Ponchaut time outside generated pre-reflection coverage.");
    t=std::clamp(t,frames_.front().time,frames_.back().time);
    const auto found=std::upper_bound(frames_.begin(),frames_.end(),t,[](double x,const Frame& f){return x<f.time;});
    const int hi=std::clamp(int(found-frames_.begin()),1,int(frames_.size())-1),lo=hi-1;
    const double dt=frames_[hi].time-frames_[lo].time,f=(t-frames_[lo].time)/dt;
    const double f2=f*f,f3=f2*f,r0=frames_[lo].radius,r1=frames_[hi].radius;
    const double v0=-sound_*frames_[lo].mach,v1=-sound_*frames_[hi].mach;
    const double r=(2*f3-3*f2+1)*r0+(f3-2*f2+f)*dt*v0+(-2*f3+3*f2)*r1+(f3-f2)*dt*v1;
    const double velocity=((6*f2-6*f)*r0+(-6*f2+6*f)*r1)/dt+(3*f2-4*f+1)*v0+(3*f2-2*f)*v1;
    return {lo,hi,f,r,-velocity/sound_};
  }
  // Characteristic compatibility at the tracked shock determines dM/dell.
  // For C-: du - c/gamma d(log p) = 2*c*u/r dt.
  double rhs(const std::vector<Values>& q,double m,double ell,std::vector<Values>& out,
      const std::vector<double>& inverseXi,double dx,double& timeRate,double& maximumSpeed) const {
    const int n=options_.intervals;maximumSpeed=0;const auto s=shock(m);
    const double cs=std::exp(.5*((gamma_-1)*s[0]+s[2])/gamma_);
    const double dp=(-3*q[0][0]+4*q[1][0]-q[2][0])/(2*dx),du=(-3*q[0][1]+4*q[1][1]-q[2][1])/(2*dx);
    const double denominator=-2/(gamma_+1)*(1+1/(m*m))-cs/gamma_*4*gamma_*m/((gamma_+1)*std::exp(s[0]));
    const double dm=(2*cs*s[1]+(-m-s[1]+cs)*(du-cs/gamma_*dp))/(m*denominator);
    timeRate=std::exp(-ell)/m;out[0]={0,0,0};
    for(int j=1;j<=n;++j) {
      const double c=std::exp(.5*((gamma_-1)*q[j][0]+q[j][2])/gamma_);
      const double a=1+q[j][1]*inverseXi[j]/m,plus=a+c*inverseXi[j]/m,minus=a-c*inverseXi[j]/m;
      if(!(a>0) || (j==n && minus<0))throw std::runtime_error("Ponchaut outer characteristic is not outgoing; increase maximum xi.");
      maximumSpeed=std::max(maximumSpeed,plus);
      Values backward{},forward{};
      for(int v=0;v<2;++v) {
        backward[v]=j>=2?(3*q[j][v]-4*q[j-1][v]+q[j-2][v])/(2*dx):(q[j][v]-q[j-1][v])/dx;
        forward[v]=j+2<=n?(-3*q[j][v]+4*q[j+1][v]-q[j+2][v])/(2*dx):
            j<n?(q[j+1][v]-q[j][v])/dx:backward[v];
      }
      const auto& minusDerivative=minus>=0?backward:forward;
      const double gp=backward[0]+gamma_/c*backward[1],gm=minusDerivative[0]-gamma_/c*minusDerivative[1];
      out[j][0]=-.5*(plus*gp+minus*gm)-2*gamma_*q[j][1]*inverseXi[j]/m;
      out[j][1]=-c/(2*gamma_)*(plus*gp-minus*gm);
      // Monotone entropy transport, not clipping. SSPRK3 preserves its bounds.
      out[j][2]=-a*(q[j][2]-q[j-1][2])/dx;
    }
    const double a0=1+s[1]/m;maximumSpeed=std::max(maximumSpeed,a0+cs/m);return dm;
  }
  Raw snapshot(const std::vector<Values>& q,double ell,double time,double mach) const {
    Raw f{ell,time,mach,{}};f.values.resize(options_.tableIntervals+1);
    for(int j=0;j<=options_.tableIntervals;++j) {
      const double x=double(j)*options_.intervals/options_.tableIntervals;
      const int lo=std::min(options_.intervals-1,static_cast<int>(x));const double a=x-lo;
      for(int v=0;v<3;++v)f.values[j][v]=(1-a)*q[lo][v]+a*q[lo+1][v];
    }
    return f;
  }
  static Raw interpolateRaw(const std::vector<Raw>& raw,double ell) {
    const auto it=std::upper_bound(raw.begin(),raw.end(),ell,[](double x,const Raw& f){return x<f.ell;});
    const int hi=std::clamp(int(it-raw.begin()),1,int(raw.size())-1),lo=hi-1;
    const double f=(ell-raw[lo].ell)/(raw[hi].ell-raw[lo].ell);
    Raw result{ell,(1-f)*raw[lo].time+f*raw[hi].time,(1-f)*raw[lo].mach+f*raw[hi].mach,{}};
    result.values.resize(raw[lo].values.size());
    for(std::size_t j=0;j<result.values.size();++j)for(int v=0;v<3;++v)result.values[j][v]=(1-f)*raw[lo].values[j][v]+f*raw[hi].values[j][v];return result;
  }
  double weakScale() const {
    // Paper Eq. (3.32) and Table 1: validation only, never used to drive fields.
    double shift;
    if(std::abs(gamma_-1.2)<1e-12)shift=-.7612;
    else if(std::abs(gamma_-1.4)<1e-12)shift=-.7052;
    else if(std::abs(gamma_-5./3)<1e-12)shift=-.6426;
    else return std::numeric_limits<double>::quiet_NaN();
    const double C=(gamma_+5)/(gamma_+1);double lo=10,hi=10/(options_.launchMach-1);
    for(int i=0;i<80;++i) {
      const double t=.5*(lo+hi),m=1+1/t+(1-std::log(t)-shift-C)/(t*t);
      if(m>options_.launchMach)lo=t;else hi=t;
    }
    const double t=.5*(lo+hi);return 1/(t+std::log(t)+shift+(std::log(t)+shift+C)/t);
  }
  void build(double shockRatio) {
    const int n=options_.intervals;const double dx=std::log(options_.maximumXi)/n;
    std::vector<double> inverseXi(n+1);std::vector<Values> q(n+1),q1(n+1),q2(n+1),work(n+1);
    const auto initial=shock(options_.launchMach);
    for(int j=0;j<=n;++j) {
      inverseXi[j]=std::exp(-j*dx);
      // Leading spherical incoming-acoustic field: p-p0~1/r, u~1/r^2.
      // Its neglected finite-amplitude terms are checked by weak-launch refinement.
      q[j]={std::log1p(std::expm1(initial[0])*inverseXi[j]),initial[1]*inverseXi[j]*inverseXi[j],
          shock(1+(options_.launchMach-1)*inverseXi[j])[2]};
    }
    double m=options_.launchMach,ell=0,time=0,nextRecord=0,starEll=-1,starTime=0,originTime=0,timeScale=0,targetTime=0;
    double radiusAtTwo=0;std::vector<Raw> raw;
    const double recordFrom=1+(targetMach_-1)/4;
    const auto retain=[&](const std::vector<Values>& state,double e,double t,double mach) {
      if(!raw.empty() && e<=raw.back().ell+1e-14)return;
      raw.push_back(snapshot(state,e,t,mach));
    };
    while(true) {
      if(preparationSteps_++>1000000 || ell>25 || (starEll>=0 && ell-starEll>std::log(100.)))
        throw std::invalid_argument("Requested end time exceeds generated incoming Ponchaut coverage; reflected background is not implemented.");
      double t1,speed;const double dm1=rhs(q,m,ell,work,inverseXi,dx,t1,speed),step=options_.cfl*dx/speed;
      for(int j=1;j<=n;++j)for(int v=0;v<3;++v)q1[j][v]=q[j][v]+step*work[j][v];
      const double m1=m+step*dm1;q1[0]=shock(m1);
      double t2,dummy;const double dm2=rhs(q1,m1,ell+step,work,inverseXi,dx,t2,dummy);
      for(int j=1;j<=n;++j)for(int v=0;v<3;++v)q2[j][v]=.75*q[j][v]+.25*(q1[j][v]+step*work[j][v]);
      const double m2=.75*m+.25*(m1+step*dm2);q2[0]=shock(m2);
      double t3;const double dm3=rhs(q2,m2,ell+.5*step,work,inverseXi,dx,t3,dummy);
      const double newM=m/3+2./3*(m2+step*dm3),newTime=time+step*(t1/6+t2/6+2*t3/3),newEll=ell+step;
      if(!(newM>m) || !std::isfinite(newM))throw std::runtime_error("Finite-strength incoming shock failed to strengthen monotonically.");
      if(m<2 && newM>=2)radiusAtTwo=std::exp(-(ell+step*(2-m)/(newM-m)));
      const bool crosses=m<targetMach_ && newM>=targetMach_;
      if(crosses)retain(q,ell,time,m);
      for(int j=1;j<=n;++j)for(int v=0;v<3;++v) {
        q[j][v]=q[j][v]/3+2./3*(q2[j][v]+step*work[j][v]);
        if(!std::isfinite(q[j][v]) || (v==2 && q[j][v]<-1e-12))throw std::runtime_error("Ponchaut characteristics lost finite thermodynamic states/entropy bounds.");
      }
      q[0]=shock(newM);
      if(crosses) {
        const double f=(targetMach_-m)/(newM-m);starEll=ell+f*step;starTime=time+f*(newTime-time);
      }
      m=newM;ell=newEll;time=newTime;
      const bool needRecord=m>=recordFrom && (ell>=nextRecord || crosses);
      if(needRecord && (starEll<0 || time<=targetTime+4*options_.recordLogStep*std::exp(-ell)/m || targetTime==0)) {
        retain(q,ell,time,m);nextRecord=ell+options_.recordLogStep;
      }
      if(crosses) {
        if(raw.size()<2 || raw.front().ell>starEll-std::log(shockRatio))
          throw std::invalid_argument("Weak launch does not cover the requested initial shock radius; decrease background-launch-mach.");
        const auto origin=interpolateRaw(raw,starEll-std::log(shockRatio));originTime=origin.time;
        timeScale=radius_*std::exp(starEll)/sound_;impactTime_=(starTime-originTime)*timeScale;
        targetTime=originTime+endTime_/timeScale;
      }
      if(starEll>=0 && m>=2 && !raw.empty() && raw.back().time>=targetTime)break;
    }
    weakTimeRatio_=weakScale()/radiusAtTwo;
    // Insert exact normalization frames, then restrict to the requested physical window.
    const auto first=interpolateRaw(raw,starEll-std::log(shockRatio));
    const auto impact=interpolateRaw(raw,starEll);std::vector<Frame> temporary;
    const auto convert=[&](const Raw& r) {
      Frame f;f.time=(r.time-originTime)*timeScale;f.radius=radius_*std::exp(starEll-r.ell);f.mach=r.mach;f.values=r.values;
      f.values[0]=shock(f.mach);return f;
    };
    temporary.push_back(convert(first));temporary.back().time=0;temporary.back().radius=initialRadius_;
    for(const auto& r:raw)if(r.ell>first.ell)temporary.push_back(convert(r));
    Frame star=convert(impact);star.time=impactTime_;star.radius=radius_;star.mach=targetMach_;star.values[0]=shock(targetMach_);
    auto where=std::lower_bound(temporary.begin(),temporary.end(),star.time,[](const Frame& f,double t){return f.time<t;});
    if(where==temporary.end() || std::abs(where->time-star.time)>1e-16)temporary.insert(where,std::move(star));
    else *where=std::move(star);
    frames_=std::move(temporary);
    std::vector<Frame> compact;std::vector<double> times{0};
    const double extent=endTime_>0?endTime_:std::min(impactTime_,1e-9);
    for(int j=1;j<=options_.timeIntervals;++j)times.push_back(extent*j/options_.timeIntervals);
    if(impactTime_>0 && impactTime_<extent)times.push_back(impactTime_);
    std::sort(times.begin(),times.end());times.erase(std::unique(times.begin(),times.end()),times.end());
    for(double t:times) {
      const auto b=bracket(t);Frame f;f.time=t;f.radius=b.radius;f.mach=b.mach;f.values.resize(options_.tableIntervals+1);
      for(int j=0;j<=options_.tableIntervals;++j)f.values[j]=sample(frames_,b,j);
      f.values[0]=shock(f.mach);compact.push_back(std::move(f));
    }
    frames_=std::move(compact);
    if(maximumRadius_/radius(endTime_)>options_.maximumXi*(1-1e-8))
      throw std::invalid_argument("Ponchaut radial domain does not cover the cube through t-end; increase background-xi-max.");
  }
  PonchautOptions options_;
  double gamma_=0,rho0_=0,p0_=0,sound_=0,radius_=0,initialRadius_=0,targetMach_=0,endTime_=0,maximumRadius_=0,impactTime_=0;
  double weakTimeRatio_=std::numeric_limits<double>::quiet_NaN();int preparationSteps_=0;std::vector<Frame> frames_;
};
}  // namespace dgsem::examples::pullin_implosion
