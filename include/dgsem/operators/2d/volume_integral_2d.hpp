#pragma once

#include <Eigen/Dense>

#include <memory>
#include <string>

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/fluxes/2d/hyperbolic_numerical_flux_2d.hpp"
#include "dgsem/indicators/2d/shock_indicator_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

class VolumeFlux2D {
 public:
  virtual ~VolumeFlux2D() = default;

  virtual std::string name() const = 0;
  virtual Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                                const Eigen::VectorXd& leftState,
                                const Eigen::VectorXd& rightState) const = 0;
  virtual Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                                const Eigen::VectorXd& leftState,
                                const Eigen::VectorXd& rightState) const = 0;
};

class CentralVolumeFlux2D final : public VolumeFlux2D {
 public:
  std::string name() const override { return "CentralVolumeFlux2D"; }
  Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

class EulerRanochaFlux2D final : public VolumeFlux2D {
 public:
  std::string name() const override { return "EulerRanochaFlux2D"; }
  Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

// Trixi-compatible entropy-conservative, kinetic-energy-preserving two-point
// flux for MulticomponentEulerEquation2D. This is the multicomponent Ranocha
// flux used by Trixi's shock-bubble elixir.
class MulticomponentEulerRanochaFlux2D final : public VolumeFlux2D {
 public:
  std::string name() const override {
    return "MulticomponentEulerRanochaFlux2D";
  }
  Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

// Entropy-conservative two-point flux for KPPEquation2D and square entropy.
// This is equations (4.11a,b) of Doehring et al. (2026).
class KPPEntropyConservativeFlux2D final : public VolumeFlux2D {
 public:
  std::string name() const override {
    return "KPPEntropyConservativeFlux2D";
  }
  Eigen::VectorXd fluxX(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
  Eigen::VectorXd fluxY(const HyperbolicEquation2D& equation,
                        const Eigen::VectorXd& leftState,
                        const Eigen::VectorXd& rightState) const override;
};

class VolumeIntegral2D {
 public:
  virtual ~VolumeIntegral2D() = default;

  virtual std::string name() const = 0;
  virtual Field2D computeVolumeRHS(const OrthonormalLegendre2D& reference,
                                   const Mesh2D& mesh,
                                   const HyperbolicEquation2D& equation,
                                   const Field2D& state) const = 0;
  virtual Field2D computeAdaptiveVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const AdaptiveLeafGeometry2D& geometry,
      const QuadForestConnectivity2D& connectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& state) const;
  virtual Field2D computeDistributedAdaptiveVolumeRHS(
      const OrthonormalLegendre2D& reference,
      const Mesh2D& localMesh,
      const QuadForestConnectivity2D& localConnectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& localState,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange) const;
  virtual Field2D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  virtual Field2D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;
};

class StandardVolumeIntegral2D final : public VolumeIntegral2D {
 public:
  std::string name() const override { return "StandardVolumeIntegral2D"; }
  Field2D computeVolumeRHS(const OrthonormalLegendre2D& reference,
                           const Mesh2D& mesh,
                           const HyperbolicEquation2D& equation,
                           const Field2D& state) const override;
};

class FluxDifferencingVolumeIntegral2D final : public VolumeIntegral2D {
 public:
  explicit FluxDifferencingVolumeIntegral2D(
      std::shared_ptr<VolumeFlux2D> volumeFlux =
          std::make_shared<CentralVolumeFlux2D>());

  std::string name() const override;
  const VolumeFlux2D& volumeFlux() const noexcept { return *volumeFlux_; }
  Field2D computeVolumeRHS(const OrthonormalLegendre2D& reference,
                           const Mesh2D& mesh,
                           const HyperbolicEquation2D& equation,
                           const Field2D& state) const override;

 private:
  std::shared_ptr<VolumeFlux2D> volumeFlux_;
};

// Reconstruction used by the LGL subcell finite-volume volume integral.
// The MUSCL-MC option follows Trixi's reconstruction_O2_inner setup: Euler
// primitive variables are reconstructed only on inner subcell interfaces,
// while boundary subcells remain piecewise constant.
enum class SubcellFiniteVolumeReconstruction2D {
  kFirstOrder,
  kMUSCLMonotonizedCentralPrimitiveInner,
};

class SubcellFiniteVolumeIntegral2D final : public VolumeIntegral2D {
 public:
  explicit SubcellFiniteVolumeIntegral2D(
      std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux = nullptr,
      SubcellFiniteVolumeReconstruction2D reconstruction =
          SubcellFiniteVolumeReconstruction2D::kFirstOrder);

  std::string name() const override;
  const HyperbolicNumericalFlux2D& numericalFlux() const noexcept {
    return *numericalFlux_;
  }
  SubcellFiniteVolumeReconstruction2D reconstruction() const noexcept {
    return reconstruction_;
  }
  Field2D computeVolumeRHS(const OrthonormalLegendre2D& reference,
                           const Mesh2D& mesh,
                           const HyperbolicEquation2D& equation,
                           const Field2D& state) const override;

 private:
  std::shared_ptr<HyperbolicNumericalFlux2D> numericalFlux_;
  SubcellFiniteVolumeReconstruction2D reconstruction_ =
      SubcellFiniteVolumeReconstruction2D::kFirstOrder;
};

class VolumeIntegralShockCapturingHG2D final : public VolumeIntegral2D {
 public:
  explicit VolumeIntegralShockCapturingHG2D(
      HennemannGassnerShockIndicator2D indicator =
          HennemannGassnerShockIndicator2D(),
      std::shared_ptr<VolumeIntegral2D> highOrderVolumeIntegral = nullptr,
      std::shared_ptr<HyperbolicNumericalFlux2D> lowOrderFlux = nullptr,
      std::shared_ptr<VolumeIntegral2D> defaultVolumeIntegral = nullptr,
      SubcellFiniteVolumeReconstruction2D lowOrderReconstruction =
          SubcellFiniteVolumeReconstruction2D::kFirstOrder);

  std::string name() const override;
  const HennemannGassnerShockIndicator2D& indicator() const noexcept {
    return indicator_;
  }
  const VolumeIntegral2D& defaultVolumeIntegral() const noexcept {
    return *defaultVolumeIntegral_;
  }
  const VolumeIntegral2D& highOrderVolumeIntegral() const noexcept {
    return *highOrderVolumeIntegral_;
  }
  const HyperbolicNumericalFlux2D& lowOrderFlux() const noexcept {
    return *lowOrderFlux_;
  }
  SubcellFiniteVolumeReconstruction2D lowOrderReconstruction() const noexcept {
    return lowOrderReconstruction_;
  }

  Field2D computeVolumeRHS(const OrthonormalLegendre2D& reference,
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
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const override;
  Field2D computeVolumeRHSWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const override;

 private:
  HennemannGassnerShockIndicator2D indicator_;
  // Used on elements with alpha == 0. In the classic HG formulation this is
  // the same object as highOrderVolumeIntegral_; the VTA paper's KPP setup
  // instead uses the weak/standard form here and entropy-conservative flux
  // differencing only on troubled elements.
  std::shared_ptr<VolumeIntegral2D> defaultVolumeIntegral_;
  std::shared_ptr<VolumeIntegral2D> highOrderVolumeIntegral_;
  std::shared_ptr<HyperbolicNumericalFlux2D> lowOrderFlux_;
  SubcellFiniteVolumeReconstruction2D lowOrderReconstruction_ =
      SubcellFiniteVolumeReconstruction2D::kFirstOrder;
};

}  // namespace dgsem
