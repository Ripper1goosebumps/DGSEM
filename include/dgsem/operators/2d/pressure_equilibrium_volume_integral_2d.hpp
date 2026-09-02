#pragma once

#include "dgsem/operators/2d/volume_integral_2d.hpp"

#include <memory>
#include <string>

namespace dgsem {

// Symmetric, consistent two-point volume flux for the conservative block of
// PressureEquilibriumMulticomponentEulerEquation2D. Unlike the legacy
// multicomponent Ranocha flux, this flux uses no logarithmic mean of an
// individual partial density and therefore accepts exact zero absent species.
//
// The momentum flux has the Jameson kinetic-energy-preserving structure. The
// energy flux is paired with PressureEquilibriumThetaVolumeForm2D::
// kFluxDifferencingSplit to preserve constant pressure and velocity for a
// moving material contact at the volume-operator level. No discrete entropy
// conservation claim is made for states on the zero-species boundary.
class PressureEquilibriumSplitVolumeFlux2D final : public VolumeFlux2D {
 public:
  std::string name() const override {
    return "PressureEquilibriumSplitVolumeFlux2D";
  }
  Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

enum class PressureEquilibriumThetaVolumeForm2D {
  // Original collocation strong form: -u * D_x(theta) - v * D_y(theta).
  kStandardAdvective,
  // Nonconservative skew-symmetric flux-differencing form based on
  // {{u}} (theta_R - theta_L) and {{v}} (theta_R - theta_L).
  kFluxDifferencingSplit,
};

// Adds the direct nonconservative theta advection operator
//
//   -u * partial_x(theta) - v * partial_y(theta)
//
// to an arbitrary conservative volume integral. In the shock-bubble case the
// wrapped integral is HG/FV, so its conservative block keeps the existing
// AMR/MPI shock-capturing path while theta is handled independently.
class PressureEquilibriumVolumeIntegral2D final : public VolumeIntegral2D {
 public:
  explicit PressureEquilibriumVolumeIntegral2D(
      std::shared_ptr<VolumeIntegral2D> conservativeVolumeIntegral,
      PressureEquilibriumThetaVolumeForm2D thetaVolumeForm =
          PressureEquilibriumThetaVolumeForm2D::kStandardAdvective);

  std::string name() const override;
  const VolumeIntegral2D& conservativeVolumeIntegral() const noexcept {
    return *conservativeVolumeIntegral_;
  }
  PressureEquilibriumThetaVolumeForm2D thetaVolumeForm() const noexcept {
    return thetaVolumeForm_;
  }

  Field2D computeVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& mesh,
      const HyperbolicEquation2D& equation,
      const Field2D& state) const override;
  Field2D computeAdaptiveVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& state) const override;
  Field2D computeDistributedAdaptiveVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& localMesh,
      const QuadForestConnectivity2D& localConnectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& localState,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange) const override;
  Field2D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& mesh,
      const HyperbolicEquation2D& equation,
      const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  Field2D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& mesh,
      const HyperbolicEquation2D& equation,
      const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;

 private:
  void blendThetaVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& mesh,
      const HyperbolicEquation2D& equation,
      const Field2D& state,
      const Eigen::VectorXd& lowOrderWeights,
      Field2D& rhs) const;

  std::shared_ptr<VolumeIntegral2D> conservativeVolumeIntegral_;
  PressureEquilibriumThetaVolumeForm2D thetaVolumeForm_ =
      PressureEquilibriumThetaVolumeForm2D::kStandardAdvective;
};

}  // namespace dgsem
