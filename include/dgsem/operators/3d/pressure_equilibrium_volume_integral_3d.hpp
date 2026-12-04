#pragma once

#include "dgsem/operators/3d/volume_integral_3d.hpp"

namespace dgsem {

// Zero-species-safe symmetric conservative flux, paired with the theta split
// product. No entropy-conservation claim is made on material interfaces.
class PressureEquilibriumSplitVolumeFlux3D final : public VolumeFlux3D {
 public:
  std::string name() const override { return "PressureEquilibriumSplitVolumeFlux3D"; }
  Eigen::VectorXd fluxX(const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
  Eigen::VectorXd fluxZ(const HyperbolicEquation3D&,const Eigen::VectorXd&,const Eigen::VectorXd&) const override;
};

enum class PressureEquilibriumThetaVolumeForm3D { kStandardAdvective,kFluxDifferencingSplit };

// Wraps Standard, paired split FD, first-order FV, or HG with those strategies.
// FV already contains theta subcell fluctuations. Add only (1-alpha)*theta_DG
// with the exact alpha used for the conservative HG block.
class PressureEquilibriumVolumeIntegral3D final : public VolumeIntegral3D {
 public:
  explicit PressureEquilibriumVolumeIntegral3D(std::shared_ptr<VolumeIntegral3D> conservative,
      PressureEquilibriumThetaVolumeForm3D form=PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
  std::string name() const override;
  bool supportsNonconservativeEquation(const HyperbolicEquation3D&) const override;
  const VolumeIntegral3D& conservativeVolumeIntegral() const noexcept { return *conservative_; }
  PressureEquilibriumThetaVolumeForm3D thetaVolumeForm() const noexcept { return form_; }
  Field3D computeVolumeRHS(const OrthonormalLegendre3D&,const Mesh3D&,
      const HyperbolicEquation3D&,const Field3D&) const override;
  // The same supplied alpha is used by the conservative HG block and theta.
  Field3D computeVolumeRHSWithBlendingWeights(const OrthonormalLegendre3D&,
      const Mesh3D&, const HyperbolicEquation3D&, const Field3D&,
      const Eigen::VectorXd&) const;
  Field3D computeVolumeRHSWithMPIInterfaceFaces(const OrthonormalLegendre3D&,const Mesh3D&,
      const HyperbolicEquation3D&,const Field3D&,const StaticLocalMesh3D&,MPI_Comm=MPI_COMM_WORLD) const override;
  Field3D computeVolumeRHSWithMPIInterfaceFaces(const OrthonormalLegendre3D&,const Mesh3D&,
      const HyperbolicEquation3D&,const Field3D&,const StaticLocalMesh3D&,const MPIInterfaceExchangeCache3D&) const override;
 private:
  void addTheta(const OrthonormalLegendre3D&,const Mesh3D&,const HyperbolicEquation3D&,
      const Field3D&,const Eigen::VectorXd&,Field3D&) const;
  std::shared_ptr<VolumeIntegral3D> conservative_;
  PressureEquilibriumThetaVolumeForm3D form_;
};

}  // namespace dgsem
