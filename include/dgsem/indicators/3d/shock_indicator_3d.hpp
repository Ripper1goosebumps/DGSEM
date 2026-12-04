#pragma once

#include "dgsem/core/3d/field_3d.hpp"
#include "dgsem/core/3d/mesh_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/equations/3d/equation_3d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

#include <Eigen/Dense>

#include <cstdint>
#include <string>

namespace dgsem {

class MPIInterfaceExchangeCache3D;

enum class HennemannGassnerVariable3D {
  kDensity,
  kDensityPressure,
  // Trixi's `variable = first`, retained for scalar conservation laws.
  kFirstComponent,
};

struct HennemannGassnerIndicatorStats3D {
  double minAlpha = 0.0;
  double maxAlpha = 0.0;
  double meanAlpha = 0.0;
  std::int64_t activeElements = 0;
  std::int64_t totalElements = 0;
  double activeFraction = 0.0;
};

// Three-dimensional Hennemann--Gassner modal-energy indicator. The raw
// coefficient is evaluated element by element, then optionally smoothed by
// requiring each face neighbor to receive at least half of the raw value.
// computeAlphaWithMPIInterfaceFaces performs the same smoothing across rank
// boundaries without gathering the solution.
class HennemannGassnerShockIndicator3D {
 public:
  HennemannGassnerShockIndicator3D(
      double alphaMax = 0.5, double alphaMin = 0.001,
      bool alphaSmooth = true,
      HennemannGassnerVariable3D variable =
          HennemannGassnerVariable3D::kDensityPressure);

  std::string name() const;

  Eigen::VectorXd computeAlpha(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state) const;

  Eigen::VectorXd computeAlphaWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Eigen::VectorXd computeAlphaWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference, const Mesh3D& mesh,
      const HyperbolicEquation3D& equation, const Field3D& state,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;

  HennemannGassnerIndicatorStats3D summarize(
      const Eigen::VectorXd& alpha) const;
  HennemannGassnerIndicatorStats3D summarizeGlobal(
      const Eigen::VectorXd& localAlpha,
      MPI_Comm communicator = MPI_COMM_WORLD) const;

  double alphaMax() const noexcept { return alphaMax_; }
  double alphaMin() const noexcept { return alphaMin_; }
  bool alphaSmooth() const noexcept { return alphaSmooth_; }
  HennemannGassnerVariable3D variable() const noexcept { return variable_; }

 private:
  double indicatorVariable(const HyperbolicEquation3D& equation,
                           const Eigen::VectorXd& state) const;
  Eigen::VectorXd computeRawAlpha(
      const OrthonormalLegendre3D& reference, int numElements,
      const HyperbolicEquation3D& equation, const Field3D& state) const;
  Eigen::VectorXd applySmoothing(const Mesh3D& mesh,
                                 const Eigen::VectorXd& rawAlpha) const;
  Eigen::VectorXd applySmoothingWithMPIInterfaceFaces(
      const OrthonormalLegendre3D& reference,
      const Eigen::VectorXd& rawAlpha, Eigen::VectorXd smoothedAlpha,
      const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchangeCache) const;

  double alphaMax_ = 0.5;
  double alphaMin_ = 0.001;
  bool alphaSmooth_ = true;
  HennemannGassnerVariable3D variable_ =
      HennemannGassnerVariable3D::kDensityPressure;
};

}  // namespace dgsem
