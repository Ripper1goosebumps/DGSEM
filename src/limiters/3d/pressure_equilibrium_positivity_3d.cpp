#include "dgsem/limiters/3d/pressure_equilibrium_positivity_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace dgsem {
namespace {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
Eigen::VectorXd node(const Field3D& u,int q,int e) {
  Eigen::VectorXd v(u.numVars());for(int k=0;k<u.numVars();++k) v(k)=u.var(k)(q,e);return v;
}
}  // namespace
PressureEquilibriumPositivityHook3D::PressureEquilibriumPositivityHook3D(double partial,double pressure,double theta,double density,double repair)
    :partialFloor_(partial),pressureFloor_(pressure),thetaFloor_(theta),densityFloor_(density),meanRepairTolerance_(repair) {
  if(!std::isfinite(partial) || !std::isfinite(pressure) || !std::isfinite(theta) || !std::isfinite(density) ||
      !std::isfinite(repair) || repair<0 || partial<0 || pressure<=0 || theta<=0 || density<=0)
    throw std::invalid_argument("Invalid pressure-equilibrium positivity floors/mean-repair tolerance.");
}
void PressureEquilibriumPositivityHook3D::apply(const DGSpatialOperator3D& spatial,Field3D& u) const {
  applyImpl(spatial,u,MPI_COMM_WORLD,false);
}
void PressureEquilibriumPositivityHook3D::applyWithMPI(const DGSpatialOperator3D& spatial,Field3D& u,MPI_Comm comm) const {
  applyImpl(spatial,u,comm,true);
}
void PressureEquilibriumPositivityHook3D::applyImpl(const DGSpatialOperator3D& spatial,Field3D& u,MPI_Comm comm,bool collective) const {
  applyGeometryImpl(spatial.reference(),spatial.equation(),spatial.mesh().jacobians(),u,comm,collective);
}
void PressureEquilibriumPositivityHook3D::applyToGeometry(
    const OrthonormalLegendre3D& ref,const HyperbolicEquation3D& equation,
    const Eigen::MatrixXd& jac,Field3D& u) const {
  applyGeometryImpl(ref,equation,jac,u,MPI_COMM_WORLD,false);
}
void PressureEquilibriumPositivityHook3D::applyToGeometryWithMPI(
    const OrthonormalLegendre3D& ref,const HyperbolicEquation3D& eq,const Eigen::MatrixXd& jac,Field3D& u,MPI_Comm comm) const {
  applyGeometryImpl(ref,eq,jac,u,comm,true);
}
void PressureEquilibriumPositivityHook3D::applyGeometryImpl(
    const OrthonormalLegendre3D& ref,const HyperbolicEquation3D& equation,
    const Eigen::MatrixXd& jac,Field3D& u,MPI_Comm comm,bool collective) const {
  const Equation* eq=nullptr;std::vector<Eigen::VectorXd> means;
  Eigen::VectorXd measures,deltaHelium,capacity,targetCorrection;
  auto validate=[&] {
    eq=dynamic_cast<const Equation*>(&equation);
    if(!eq || u.numVars()!=eq->numVars() || u.numElements()!=jac.cols() || jac.rows()!=ref.numNodes() ||
        u.numNodesPerElement()!=ref.numNodes()) throw std::invalid_argument("Pressure-equilibrium positivity equation/field mismatch.");
    for(int v=0;v<u.numVars();++v) if(!u.var(v).allFinite()) throw std::runtime_error("Nonfinite pressure-equilibrium stage.");
    if(meanRepairTolerance_>0 && eq->numComponents()!=2)
      throw std::invalid_argument("Pressure-equilibrium conservative mean repair is binary-only.");
    means.resize(u.numElements());
    if(meanRepairTolerance_>0) {
      measures.resize(u.numElements());deltaHelium=Eigen::VectorXd::Zero(u.numElements());
      capacity=Eigen::VectorXd::Zero(u.numElements());targetCorrection=Eigen::VectorXd::Zero(u.numElements());
    }
    for(int e=0;e<u.numElements();++e) {
      const Eigen::ArrayXd weights=ref.weights().array()*jac.col(e).array();
      if(!weights.isFinite().all() || !(weights>0).all() || !std::isfinite(weights.sum())) throw std::invalid_argument("Invalid positivity quadrature/Jacobian.");
      means[e]=Eigen::VectorXd::Zero(u.numVars());
      for(int v=0;v<u.numVars();++v) means[e](v)=(weights*u.var(v).col(e).array()).sum()/weights.sum();
      if(!means[e].allFinite()) throw std::runtime_error("Nonfinite pressure-equilibrium cell mean.");
      if(meanRepairTolerance_>0) measures(e)=weights.sum();
    }
  };
  if(collective) mpiCollectiveTry(comm,"PE3D positivity setup",validate);else validate();
  // A rank-local opt-in must not make ranks enter different collective paths.
  if(collective) {
    const double minimum=mpiAllReduceMin(meanRepairTolerance_,comm),maximum=mpiAllReduceMax(meanRepairTolerance_,comm);
    if(minimum!=maximum)throw std::invalid_argument("Pressure-equilibrium mean-repair tolerance must be identical on all MPI ranks.");
  }
  auto admissible=[&](const Eigen::VectorXd& q) { return eq->isAdmissible(q,partialFloor_,pressureFloor_,thetaFloor_,densityFloor_); };
  ++cumulative_.stageApplications;
  if(meanRepairTolerance_>0) {
    const auto sum=[&](double x) {return collective ? mpiAllReduceSum(x,comm):x;};
    const auto maximum=[&](double x) {return collective ? mpiAllReduceMax(x,comm):x;};
    // Plan every local transfer before mutating any nodal state. This differs
    // deliberately from roundoff clipping: even tiny mean repairs participate
    // in conservative compensation, and a failed plan leaves u unchanged.
    double bad=0,targets=0,requiredRelative=0;
    for(int e=0;e<u.numElements();++e) {
      auto& mean=means[e];
      bool invalid=false;
      const double scale=std::max(1.,std::abs(mean(4))+std::abs(mean(5)));
      const double margin=64*std::numeric_limits<double>::epsilon()*scale;
      for(int component=0;component<2;++component) if(mean(4+component)<partialFloor_) {
        const double correction=partialFloor_+margin-mean(4+component);
        requiredRelative=std::max(requiredRelative,correction/scale);
        if(!std::isfinite(correction) || correction>meanRepairTolerance_*scale ||
            mean(5-component)-correction<partialFloor_) {invalid=true;break;}
        const double change=component==1 ? correction:-correction;
        deltaHelium(e)+=change;targetCorrection(e)+=correction;
        mean(4)-=change;mean(5)+=change;
      }
      if(targetCorrection(e)>0) targets+=1;
      // Includes pressure/theta/total-density checks; no attempt to repair
      // energy, theta, or an otherwise inadmissible reference mean.
      if(invalid || !admissible(mean)) bad+=1;
    }
    if(sum(bad)>0) {
      cumulative_.failedElements+=static_cast<std::int64_t>(bad);
      std::ostringstream message;message<<std::scientific<<std::setprecision(6)
          <<"Pressure-equilibrium mean repair: inadmissible mean or correction exceeds tolerance; maximum required relative correction = "
          <<maximum(requiredRelative)<<", tolerance = "<<meanRepairTolerance_<<"; reject the step.";
      throw PressureEquilibriumPositivityFailure3D(message.str());
    }
    if(sum(targets)>0) {
      long double localChange=0;
      for(int e=0;e<u.numElements();++e) localChange+=static_cast<long double>(deltaHelium(e))*measures(e);
      const double massChange=sum(static_cast<double>(localChange));
      double fraction=0;const int source=massChange>0 ? 5:4;
      if(massChange!=0) {
        long double localCapacity=0;
        for(int e=0;e<u.numElements();++e) {
          const double scale=std::max(1.,std::abs(means[e](4))+std::abs(means[e](5)));
          const double margin=64*std::numeric_limits<double>::epsilon()*scale;
          // Do not borrow back the just-repaired component's roundoff margin.
          const bool repairedSource=massChange>0 ? deltaHelium(e)>0:deltaHelium(e)<0;
          capacity(e)=repairedSource ? 0:std::max(0.,means[e](source)-partialFloor_-margin);
          localCapacity+=static_cast<long double>(capacity(e))*measures(e);
        }
        const double globalCapacity=sum(static_cast<double>(localCapacity));
        if(!std::isfinite(massChange) || !std::isfinite(globalCapacity) ||
            globalCapacity<std::abs(massChange) || !(globalCapacity>0)) {
          cumulative_.failedElements+=static_cast<std::int64_t>(targets);
          throw PressureEquilibriumPositivityFailure3D(
              "Pressure-equilibrium mean repair: insufficient global donor capacity; reject the step.");
        }
        fraction=std::abs(massChange)/globalCapacity;
      }
      double compensated=0;bad=0;
      for(int e=0;e<u.numElements();++e) {
        const double correction=fraction*capacity(e);
        const double change=massChange>0 ? -correction:correction;
        deltaHelium(e)+=change;means[e](4)-=change;means[e](5)+=change;
        compensated+=correction>0 ? 1:0;
        if(!admissible(means[e])) bad+=1;
      }
      if(sum(bad)>0) {
        cumulative_.failedElements+=static_cast<std::int64_t>(bad);
        throw PressureEquilibriumPositivityFailure3D("Pressure-equilibrium mean repair: inadmissible compensated mean; reject the step.");
      }
      // Only the two partial densities change here. The subsequent ordinary
      // node limiter may also adjust higher modes of the full state.
      for(int e=0;e<u.numElements();++e) {
        u.var(4).col(e).array()-=deltaHelium(e);u.var(5).col(e).array()+=deltaHelium(e);
        const double magnitude=std::abs(deltaHelium(e));
        const double scale=std::max(1.,std::abs(means[e](4))+std::abs(means[e](5)));
        cumulative_.maximumMeanRepair=std::max(cumulative_.maximumMeanRepair,magnitude);
        cumulative_.maximumRelativeMeanRepair=std::max(cumulative_.maximumRelativeMeanRepair,magnitude/scale);
        cumulative_.redistributedSpeciesMass+=0.5*measures(e)*magnitude;
      }
      cumulative_.meanRepairedElements+=static_cast<std::int64_t>(targets);
      cumulative_.meanCompensatedElements+=static_cast<std::int64_t>(compensated);
    }
  }
  double failed=0;
  for(const auto& mean:means) failed+=admissible(mean) ? 0:1;
  cumulative_.failedElements+=static_cast<std::int64_t>(failed);
  const double allFailed=collective ? mpiAllReduceSum(failed,comm):failed;
  if(allFailed>0) throw PressureEquilibriumPositivityFailure3D("Pressure-equilibrium positivity: "+
      std::to_string(static_cast<long long>(allFailed))+" inadmissible cell mean(s); reject the step.");
  double postFailed=0;
  auto limit=[&] {
    for(int e=0;e<u.numElements();++e) {
      const auto& mean=means[e];double factor=1;
      auto linearCap=[&](double average,double value,double floor) {
        if(value<floor) factor=std::min(factor,std::max(0.,(average-floor)/(average-value)));
      };
      for(int q=0;q<u.numNodesPerElement();++q) {
        const auto value=node(u,q,e);
        for(int c=0;c<eq->numComponents();++c) linearCap(mean(4+c),value(4+c),partialFloor_);
        linearCap(mean(eq->thetaIndex()),value(eq->thetaIndex()),thetaFloor_);
        linearCap(mean.segment(4,eq->numComponents()).sum(),value.segment(4,eq->numComponents()).sum(),densityFloor_);
      }
      for(int q=0;q<u.numNodesPerElement();++q) {
        const auto value=node(u,q,e);
        if(admissible(((1-factor)*mean+factor*value).eval())) continue;
        double low=0,high=factor;
        for(int iteration=0;iteration<64;++iteration) {
          const double mid=.5*(low+high);
          if(admissible(((1-mid)*mean+mid*value).eval())) low=mid;else high=mid;
        }
        factor=low;
      }
      if(factor<1) {
        factor*=1-64*std::numeric_limits<double>::epsilon();
        ++cumulative_.limitedElements;
        for(int v=0;v<u.numVars();++v) u.var(v).col(e)=((1-factor)*mean(v)+factor*u.var(v).col(e).array()).matrix();
      }
      bool bad=false;
      for(int q=0;q<u.numNodesPerElement();++q) if(!admissible(node(u,q,e))) bad=true;
      if(bad) ++postFailed;
    }
  };
  if(collective) mpiCollectiveTry(comm,"PE3D positivity scaling",limit);else limit();
  cumulative_.failedElements+=static_cast<std::int64_t>(postFailed);
  const double allPost=collective ? mpiAllReduceSum(postFailed,comm):postFailed;
  if(allPost>0) throw PressureEquilibriumPositivityFailure3D("Pressure-equilibrium positivity scaling failed; reject the step.");
}
PressureEquilibriumPositivityStatistics3D PressureEquilibriumPositivityHook3D::globalCumulativeStatistics(MPI_Comm comm) const {
  PressureEquilibriumPositivityStatistics3D result;
  result.stageApplications=static_cast<std::int64_t>(mpiAllReduceMax(double(cumulative_.stageApplications),comm));
  result.limitedElements=static_cast<std::int64_t>(mpiAllReduceSum(double(cumulative_.limitedElements),comm));
  result.failedElements=static_cast<std::int64_t>(mpiAllReduceSum(double(cumulative_.failedElements),comm));
  result.meanRepairedElements=static_cast<std::int64_t>(mpiAllReduceSum(double(cumulative_.meanRepairedElements),comm));
  result.meanCompensatedElements=static_cast<std::int64_t>(mpiAllReduceSum(double(cumulative_.meanCompensatedElements),comm));
  result.maximumMeanRepair=mpiAllReduceMax(cumulative_.maximumMeanRepair,comm);
  result.maximumRelativeMeanRepair=mpiAllReduceMax(cumulative_.maximumRelativeMeanRepair,comm);
  result.redistributedSpeciesMass=mpiAllReduceSum(cumulative_.redistributedSpeciesMass,comm);
  return result;
}
}  // namespace dgsem
