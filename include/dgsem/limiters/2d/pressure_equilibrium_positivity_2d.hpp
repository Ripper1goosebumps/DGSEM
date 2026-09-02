#pragma once

#include "dgsem/limiters/2d/hyperbolic_limiters_2d.hpp"

namespace dgsem {

class PressureEquilibriumMulticomponentEulerEquation2D;

EulerMortarProjectionResult2D
projectAdmissiblePressureEquilibriumMortarState2D(
    const PressureEquilibriumMulticomponentEulerEquation2D& equation,
    const Eigen::MatrixXd& forward,
    const Eigen::MatrixXd& coarseFaceState,
    const Eigen::VectorXd& coarseCellAverage,
    const EulerMortarDiagnosticContext2D& context,
    double partialDensityFloor = 0.0,
    double pressureFloor = 1.0e-12,
    double thetaFloor = 1.0e-12,
    double densityFloor = 1.0e-12);

class DistributedAdaptivePressureEquilibriumPositivityHook2D final
    : public DistributedAdaptiveHyperbolicStageHook2D {
 public:
  DistributedAdaptivePressureEquilibriumPositivityHook2D(
      double partialDensityFloor = 0.0,
      double pressureFloor = 1.0e-12,
      double thetaFloor = 1.0e-12,
      double densityFloor = 1.0e-12,
      double conservativeBinaryMeanRepairRelativeTolerance = 0.0,
      MPI_Comm communicator = MPI_COMM_WORLD);

  std::string name() const override {
    return "DistributedAdaptivePressureEquilibriumPositivity";
  }

  void apply(
      const AdaptiveDGSpatialOperator2D& spatial,
      Field2D& localState,
      const ElementGeometryCache2D& localGeometry,
      const DistributedLeafDirectory2D& directory) const override;

  void applyAfterAMRTransfer(
      const AdaptiveDGSpatialOperator2D& spatial,
      const Field2D& oldLocalState,
      const ElementGeometryCache2D& oldLocalGeometry,
      const DistributedLeafDirectory2D& oldDirectory,
      Field2D& newLocalState,
      const ElementGeometryCache2D& newLocalGeometry,
      const DistributedLeafDirectory2D& newDirectory,
      const std::vector<CellId2D>& refinedParents,
      const std::vector<CellId2D>& coarsenedParents) const override;

  double partialDensityFloor() const noexcept {
    return partialDensityFloor_;
  }
  double pressureFloor() const noexcept { return pressureFloor_; }
  double thetaFloor() const noexcept { return thetaFloor_; }
  double densityFloor() const noexcept { return densityFloor_; }
  double conservativeBinaryMeanRepairRelativeTolerance() const noexcept {
    return conservativeBinaryMeanRepairRelativeTolerance_;
  }

 private:
  double partialDensityFloor_ = 0.0;
  double pressureFloor_ = 0.0;
  double thetaFloor_ = 0.0;
  double densityFloor_ = 0.0;
  double conservativeBinaryMeanRepairRelativeTolerance_ = 0.0;
  MPI_Comm communicator_ = MPI_COMM_WORLD;
};

}  // namespace dgsem
