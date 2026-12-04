#pragma once

#include "dgsem/limiters/3d/hyperbolic_limiters_3d.hpp"

namespace dgsem {
class OrthonormalLegendre3D;
class HyperbolicEquation3D;
class PressureEquilibriumPositivityFailure3D final : public HyperbolicPositivityFailure3D {
 public:
  explicit PressureEquilibriumPositivityFailure3D(const std::string& message):HyperbolicPositivityFailure3D(message) {}
};
struct PressureEquilibriumPositivityStatistics3D {
  std::int64_t stageApplications=0,limitedElements=0,failedElements=0;
  std::int64_t meanRepairedElements=0,meanCompensatedElements=0;
  double maximumMeanRepair=0,maximumRelativeMeanRepair=0;
  // Sum over hook applications of 0.5*integral(|delta rho_He|). Includes
  // successful stages of subsequently rejected steps, just like limit counts.
  double redistributedSpeciesMass=0;
};

// Convex scaling of the COMPLETE seven-variable state toward the physical
// J-weighted cell mean. Optional binary mean repair precedes scaling: equal
// partial-density transfers and global mass compensation, without changing
// total density, momenta, energy or independent theta in the repair itself.
class PressureEquilibriumPositivityHook3D final : public HyperbolicStageHook3D {
 public:
  PressureEquilibriumPositivityHook3D(double partialDensityFloor=0,double pressureFloor=1e-12,
      double thetaFloor=1e-12,double densityFloor=1e-12,
      double conservativeBinaryMeanRepairRelativeTolerance=0);
  std::string name() const override { return "PressureEquilibriumPositivity3D"; }
  void apply(const DGSpatialOperator3D&,Field3D&) const override;
  // Geometry-only entry point for an adaptive leaf snapshot. No MPI calls.
  void applyToGeometry(const OrthonormalLegendre3D&,const HyperbolicEquation3D&,
      const Eigen::MatrixXd& jacobians,Field3D&) const;
  void applyToGeometryWithMPI(const OrthonormalLegendre3D&,const HyperbolicEquation3D&,
      const Eigen::MatrixXd&,Field3D&,MPI_Comm) const;
  void applyWithMPI(const DGSpatialOperator3D&,Field3D&,MPI_Comm) const override;
  const PressureEquilibriumPositivityStatistics3D& cumulativeStatistics() const noexcept { return cumulative_; }
  PressureEquilibriumPositivityStatistics3D globalCumulativeStatistics(MPI_Comm=MPI_COMM_WORLD) const;
  void resetStatistics() const noexcept { cumulative_={}; }
  double meanRepairRelativeTolerance() const noexcept { return meanRepairTolerance_; }
 private:
  void applyImpl(const DGSpatialOperator3D&,Field3D&,MPI_Comm,bool) const;
  void applyGeometryImpl(const OrthonormalLegendre3D&,const HyperbolicEquation3D&,
      const Eigen::MatrixXd&,Field3D&,MPI_Comm,bool) const;
  double partialFloor_,pressureFloor_,thetaFloor_,densityFloor_,meanRepairTolerance_;
  mutable PressureEquilibriumPositivityStatistics3D cumulative_;
};
}  // namespace dgsem
