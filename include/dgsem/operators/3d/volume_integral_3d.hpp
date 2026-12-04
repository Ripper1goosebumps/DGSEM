#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/fluxes/3d/hyperbolic_numerical_flux_3d.hpp"
#include "dgsem/indicators/3d/shock_indicator_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <memory>
#include <string>

namespace dgsem {

class MPIInterfaceExchangeCache3D;

class VolumeFlux3D {
 public:
  virtual ~VolumeFlux3D() = default;

  virtual std::string name() const = 0;
  virtual Eigen::VectorXd fluxX(const HyperbolicEquation3D& equation,
                                const Eigen::VectorXd& leftState,
                                const Eigen::VectorXd& rightState) const = 0;
  virtual Eigen::VectorXd fluxY(const HyperbolicEquation3D& equation,
                                const Eigen::VectorXd& leftState,
                                const Eigen::VectorXd& rightState) const = 0;
  virtual Eigen::VectorXd fluxZ(const HyperbolicEquation3D& equation,
                                const Eigen::VectorXd& leftState,
                                const Eigen::VectorXd& rightState) const = 0;
};

class CentralVolumeFlux3D final : public VolumeFlux3D {
 public:
  std::string name() const override { return "CentralVolumeFlux3D"; }
  Eigen::VectorXd fluxX(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxZ(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

class EulerRanochaFlux3D final : public VolumeFlux3D {
 public:
  std::string name() const override { return "EulerRanochaFlux3D"; }
  Eigen::VectorXd fluxX(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxZ(const HyperbolicEquation3D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

class VolumeIntegral3D {
 public:
  virtual ~VolumeIntegral3D() = default;

  virtual std::string name() const = 0;
  virtual bool supportsNonconservativeEquation(const HyperbolicEquation3D&) const { return false; }
  virtual Field3D computeVolumeRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state) const = 0;
  virtual Field3D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual Field3D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;
};

class StandardVolumeIntegral3D final : public VolumeIntegral3D {
 public:
  std::string name() const override { return "StandardVolumeIntegral3D"; }
  Field3D computeVolumeRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation,
      const Field3D& state) const override;
};

class FluxDifferencingVolumeIntegral3D final : public VolumeIntegral3D {
 public:
  explicit FluxDifferencingVolumeIntegral3D(
      std::shared_ptr<VolumeFlux3D> volumeFlux =
          std::make_shared<CentralVolumeFlux3D>());

  std::string name() const override;
  const VolumeFlux3D& volumeFlux() const noexcept { return *volumeFlux_; }
  Field3D computeVolumeRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation,
      const Field3D& state) const override;

 private:
  std::shared_ptr<VolumeFlux3D> volumeFlux_;
};

// Reconstruction on the tensor-product LGL subcells. Both MUSCL variants
// reconstruct Euler primitive variables only on inner subcell interfaces,
// matching Trixi's `reconstruction_O2_inner` treatment. Boundary subcells
// stay piecewise constant so the DG/FV surface coupling is unchanged.
enum class SubcellFiniteVolumeReconstruction3D {
  kFirstOrder,
  kMUSCLMinmodPrimitiveInner,
  kMUSCLMonotonizedCentralPrimitiveInner,
};

enum class HybridVolumeMode3D {
  kIndicatorBlend,
  kFullFiniteVolume,
};

// Finite-volume update on tensor-product LGL subcells. On curved meshes the
// internal subcell normals are reconstructed from the SBP derivative and
// invariant-curl metrics, following Hennemann--Gassner, so a constant state
// remains exactly free-stream preserving.
class SubcellFiniteVolumeIntegral3D final : public VolumeIntegral3D {
 public:
  explicit SubcellFiniteVolumeIntegral3D(
      std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux = nullptr,
      SubcellFiniteVolumeReconstruction3D reconstruction =
          SubcellFiniteVolumeReconstruction3D::kFirstOrder);

  std::string name() const override;
  const HyperbolicNumericalFlux3D& numericalFlux() const noexcept {
    return *numericalFlux_;
  }
  SubcellFiniteVolumeReconstruction3D reconstruction() const noexcept {
    return reconstruction_;
  }
  Field3D computeVolumeRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation,
      const Field3D& state) const override;

 private:
  std::shared_ptr<HyperbolicNumericalFlux3D> numericalFlux_;
  SubcellFiniteVolumeReconstruction3D reconstruction_ =
      SubcellFiniteVolumeReconstruction3D::kFirstOrder;
};

// Element-local convex blend
//   rhs = (1 - alpha_e) rhs_DG + alpha_e rhs_FV.
// The Hennemann--Gassner indicator supplies alpha_e and performs optional
// face-neighbor smoothing. The MPI overload exchanges only indicator values;
// the subcell volume update itself remains element local.
class VolumeIntegralShockCapturingHG3D final : public VolumeIntegral3D {
 public:
  explicit VolumeIntegralShockCapturingHG3D(
      HennemannGassnerShockIndicator3D indicator =
          HennemannGassnerShockIndicator3D(),
      std::shared_ptr<VolumeIntegral3D> highOrderVolumeIntegral = nullptr,
      std::shared_ptr<HyperbolicNumericalFlux3D> lowOrderFlux = nullptr,
      std::shared_ptr<VolumeIntegral3D> defaultVolumeIntegral = nullptr,
      SubcellFiniteVolumeReconstruction3D lowOrderReconstruction =
          SubcellFiniteVolumeReconstruction3D::kFirstOrder,
      HybridVolumeMode3D mode = HybridVolumeMode3D::kIndicatorBlend);

  std::string name() const override;
  const HennemannGassnerShockIndicator3D& indicator() const noexcept {
    return indicator_;
  }
  const VolumeIntegral3D& defaultVolumeIntegral() const noexcept {
    return *defaultVolumeIntegral_;
  }
  const VolumeIntegral3D& highOrderVolumeIntegral() const noexcept {
    return *highOrderVolumeIntegral_;
  }
  const HyperbolicNumericalFlux3D& lowOrderFlux() const noexcept {
    return *lowOrderFlux_;
  }
  SubcellFiniteVolumeReconstruction3D lowOrderReconstruction()
      const noexcept {
    return lowOrderReconstruction_;
  }
  HybridVolumeMode3D mode() const noexcept { return mode_; }

  // Return the actual weights used by this RHS, so a paired nonconservative
  // wrapper uses the same indicator and MPI smoothing without a second exchange.
  Field3D computeVolumeRHSAndBlendingWeights(const OrthonormalLegendre3D& reference,
      const Mesh3D& mesh,const HyperbolicEquation3D& equation,const Field3D& state,
      Eigen::VectorXd& lowOrderWeights) const;
  // Weights supplied by a nonconforming topology; no neighbor lookup here.
  Field3D computeVolumeRHSWithBlendingWeights(
      const OrthonormalLegendre3D&, const Mesh3D&,
      const HyperbolicEquation3D&, const Field3D&,
      const Eigen::VectorXd& lowOrderWeights) const;
  Field3D computeMPIVolumeRHSAndBlendingWeights(const OrthonormalLegendre3D& reference,
      const Mesh3D& mesh,const HyperbolicEquation3D& equation,const Field3D& state,
      const StaticLocalMesh3D& localMesh,const MPIInterfaceExchangeCache3D& exchange,
      Eigen::VectorXd& lowOrderWeights) const;

  Field3D computeVolumeRHS(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation,
      const Field3D& state) const override;
  Field3D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  Field3D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const override;

 private:
  Field3D blend(const Eigen::VectorXd& alpha, const Field3D& defaultRhs,
                const Field3D& highOrderRhs,
                const Field3D& lowOrderRhs) const;

  HennemannGassnerShockIndicator3D indicator_;
  std::shared_ptr<VolumeIntegral3D> defaultVolumeIntegral_;
  std::shared_ptr<VolumeIntegral3D> highOrderVolumeIntegral_;
  std::shared_ptr<HyperbolicNumericalFlux3D> lowOrderFlux_;
  SubcellFiniteVolumeReconstruction3D lowOrderReconstruction_ =
      SubcellFiniteVolumeReconstruction3D::kFirstOrder;
  HybridVolumeMode3D mode_ = HybridVolumeMode3D::kIndicatorBlend;
};

}  // namespace dgsem
