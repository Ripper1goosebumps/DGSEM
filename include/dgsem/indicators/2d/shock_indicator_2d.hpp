#pragma once

#include <Eigen/Dense>

#include <string>

#include "dgsem/core/2d/amr/adaptive_leaf_data_2d.hpp"
#include "dgsem/core/2d/amr/adaptive_mpi_trace_exchange_2d.hpp"
#include "dgsem/core/2d/amr/distributed_leaf_directory_2d.hpp"
#include "dgsem/core/2d/amr/quad_forest_connectivity_2d.hpp"
#include "dgsem/core/2d/field_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/core/2d/reference_element_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/equations/2d/equation_2d.hpp"
#include "dgsem/utils/mpi_compat.hpp"

namespace dgsem {

class MPIInterfaceExchangeCache2D;

enum class HennemannGassnerVariable2D {
  kDensity,
  kDensityPressure,
  // Trixi's `variable = first`, used by scalar conservation laws such as KPP.
  kFirstComponent,
};

struct HennemannGassnerIndicatorStats2D {
  double minAlpha = 0.0;
  double maxAlpha = 0.0;
  double meanAlpha = 0.0;
  int activeElements = 0;
};

class HennemannGassnerShockIndicator2D {
 public:
  HennemannGassnerShockIndicator2D(
      double alphaMax = 0.5, double alphaMin = 0.001,
      bool alphaSmooth = true,
      HennemannGassnerVariable2D variable =
          HennemannGassnerVariable2D::kDensityPressure);

  std::string name() const;

  Eigen::VectorXd computeAlpha(const OrthonormalLegendre2D& reference,
                               const Mesh2D& mesh,
                               const HyperbolicEquation2D& equation,
                               const Field2D& state) const;
  Eigen::VectorXd computeAlphaAdaptive(
      const OrthonormalLegendre2D& reference,
      const AdaptiveLeafLayout2D& layout,
      const QuadForestConnectivity2D& connectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& state) const;
  Eigen::VectorXd computeAlphaDistributedAdaptive(
      const OrthonormalLegendre2D& reference,
      const QuadForestConnectivity2D& localConnectivity,
      const HyperbolicEquation2D& equation,
      const Field2D& localState,
      const DistributedLeafDirectory2D& directory,
      const AdaptiveMPITraceExchangeCache2D& traceExchange) const;

  Eigen::VectorXd computeAlphaWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      MPI_Comm communicator = MPI_COMM_WORLD) const;
  Eigen::VectorXd computeAlphaWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference, const Mesh2D& mesh,
      const HyperbolicEquation2D& equation, const Field2D& state,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

  HennemannGassnerIndicatorStats2D summarize(
      const Eigen::VectorXd& alpha) const;

  double alphaMax() const noexcept { return alphaMax_; }
  double alphaMin() const noexcept { return alphaMin_; }
  bool alphaSmooth() const noexcept { return alphaSmooth_; }
  HennemannGassnerVariable2D variable() const noexcept { return variable_; }

 private:
  double indicatorVariable(const HyperbolicEquation2D& equation,
                           const Eigen::VectorXd& state) const;
  Eigen::VectorXd computeRawAlpha(const OrthonormalLegendre2D& reference,
                                  int numElements,
                                  const HyperbolicEquation2D& equation,
                                  const Field2D& state) const;
  Eigen::VectorXd applySmoothing(const Mesh2D& mesh,
                                 const Eigen::VectorXd& alpha) const;
  Eigen::VectorXd applyAdaptiveSmoothing(
      const AdaptiveLeafLayout2D& layout,
      const QuadForestConnectivity2D& connectivity,
      const Eigen::VectorXd& alpha) const;
  Eigen::VectorXd applySmoothingWithMPIInterfaceFaces(
      const OrthonormalLegendre2D& reference,
      const Eigen::VectorXd& rawAlpha, Eigen::VectorXd smoothedAlpha,
      const StaticLocalMesh2D& localMesh,
      const MPIInterfaceExchangeCache2D& exchangeCache) const;

  double alphaMax_ = 0.5;
  double alphaMin_ = 0.001;
  bool alphaSmooth_ = true;
  HennemannGassnerVariable2D variable_ =
      HennemannGassnerVariable2D::kDensityPressure;
};

}  // namespace dgsem
