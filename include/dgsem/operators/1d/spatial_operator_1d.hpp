#pragma once

#include <Eigen/Dense>

#include <functional>
#include <memory>

#include "dgsem/equations/1d/equation_1d.hpp"
#include "dgsem/core/1d/field_1d.hpp"
#include "dgsem/boundaries/1d/hyperbolic_boundary_1d.hpp"
#include "dgsem/fluxes/1d/hyperbolic_numerical_flux_1d.hpp"
#include "dgsem/core/1d/mesh_1d.hpp"
#include "dgsem/core/1d/reference_element_1d.hpp"

namespace dgsem {

enum class BoundaryType1D {
  Periodic,
  Dirichlet,
  Neumann,
  Robin,
};

class BoundaryCondition1D {
 public:
  static BoundaryCondition1D Periodic();
  static BoundaryCondition1D Dirichlet(Eigen::VectorXd leftValue,
                                       Eigen::VectorXd rightValue);
  static BoundaryCondition1D Neumann(Eigen::VectorXd leftValue,
                                     Eigen::VectorXd rightValue);
  static BoundaryCondition1D Robin(Eigen::VectorXd leftAlpha,
                                   Eigen::VectorXd leftBeta,
                                   Eigen::VectorXd leftValue,
                                   Eigen::VectorXd rightAlpha,
                                   Eigen::VectorXd rightBeta,
                                   Eigen::VectorXd rightValue);

  BoundaryType1D type() const noexcept { return type_; }
  bool isPeriodic() const noexcept { return type_ == BoundaryType1D::Periodic; }
  bool isDirichlet() const noexcept { return type_ == BoundaryType1D::Dirichlet; }
  bool isNeumann() const noexcept { return type_ == BoundaryType1D::Neumann; }
  bool isRobin() const noexcept { return type_ == BoundaryType1D::Robin; }

  const Eigen::VectorXd& leftValue() const noexcept { return leftValue_; }
  const Eigen::VectorXd& rightValue() const noexcept { return rightValue_; }
  const Eigen::VectorXd& leftAlpha() const noexcept { return leftAlpha_; }
  const Eigen::VectorXd& rightAlpha() const noexcept { return rightAlpha_; }
  const Eigen::VectorXd& leftBeta() const noexcept { return leftBeta_; }
  const Eigen::VectorXd& rightBeta() const noexcept { return rightBeta_; }

  void validateForNumVars(int numVars) const;

 private:
  BoundaryCondition1D(BoundaryType1D type, Eigen::VectorXd leftValue,
                      Eigen::VectorXd rightValue, Eigen::VectorXd leftAlpha,
                      Eigen::VectorXd rightAlpha, Eigen::VectorXd leftBeta,
                      Eigen::VectorXd rightBeta);

  BoundaryType1D type_;
  Eigen::VectorXd leftValue_;
  Eigen::VectorXd rightValue_;
  Eigen::VectorXd leftAlpha_;
  Eigen::VectorXd rightAlpha_;
  Eigen::VectorXd leftBeta_;
  Eigen::VectorXd rightBeta_;
};

class DGSpatialOperator1D {
 public:
  DGSpatialOperator1D(OrthonormalLegendre1D reference,
                      std::shared_ptr<Mesh1D> mesh,
                      std::shared_ptr<HyperbolicEquation1D> hyperbolicEquation,
                      std::shared_ptr<HyperbolicNumericalFlux1D> hyperbolicNumericalFlux =
                          std::make_shared<RusanovFlux1D>(),
                      std::shared_ptr<HyperbolicBoundaryCondition1D> hyperbolicBoundary =
                          std::make_shared<PeriodicHyperbolicBoundary1D>());
  DGSpatialOperator1D(OrthonormalLegendre1D reference,
                      std::shared_ptr<Mesh1D> mesh,
                      std::shared_ptr<HyperbolicEquation1D> hyperbolicEquation,
                      BoundaryCondition1D boundary);
  DGSpatialOperator1D(OrthonormalLegendre1D reference,
                      std::shared_ptr<Mesh1D> mesh,
                      std::shared_ptr<ParabolicEquation1D> parabolicEquation,
                      BoundaryCondition1D boundary = BoundaryCondition1D::Periodic());

  int numVariables() const noexcept { return activeNumVariables(); }
  int numNodesPerElement() const noexcept { return reference_.numNodes(); }
  int numElements() const noexcept { return mesh_->numElements(); }

  const OrthonormalLegendre1D& reference() const noexcept { return reference_; }
  const Mesh1D& mesh() const noexcept { return *mesh_; }

  bool hasHyperbolicEquation() const noexcept {
    return static_cast<bool>(hyperbolicEquation_);
  }
  bool hasHyperbolicNumericalFlux() const noexcept {
    return static_cast<bool>(hyperbolicNumericalFlux_);
  }
  bool hasHyperbolicBoundary() const noexcept {
    return static_cast<bool>(hyperbolicBoundary_);
  }
  bool hasParabolicEquation() const noexcept {
    return static_cast<bool>(parabolicEquation_);
  }

  const HyperbolicEquation1D& hyperbolicEquation() const;
  const HyperbolicNumericalFlux1D& hyperbolicNumericalFlux() const;
  const HyperbolicBoundaryCondition1D& hyperbolicBoundary() const;
  const ParabolicEquation1D& parabolicEquation() const;
  const BoundaryCondition1D& parabolicBoundary() const noexcept { return parabolicBoundary_; }
  const BoundaryCondition1D& boundary() const noexcept { return parabolicBoundary_; }

  Eigen::MatrixXd physicalNodes() const;

  Field1D sample(const std::function<Eigen::VectorXd(double)>& initializer) const;
  Field1D sampleScalar(const std::function<double(double)>& initializer) const;

  double estimateHyperbolicDt(const Field1D& state, double cfl) const;
  double estimateParabolicDt(const Field1D& state, double cfl) const;
  Field1D computeHyperbolicRHS(const Field1D& U) const;
  Field1D computeParabolicRHS(const Field1D& U) const;
  Field1D solveParabolicImplicitSystem(const Field1D& rhs, double dt) const;

 private:
  int activeNumVariables() const noexcept;
  void validateField(const Field1D& U) const;
  HyperbolicFaceGeometry1D boundaryFaceGeometry(HyperbolicBoundarySide1D side) const;
  Eigen::VectorXd stateAtVolumeNode(const Field1D& U, int node, int element) const;
  Eigen::VectorXd flattenField(const Field1D& U) const;
  Field1D unflattenField(const Eigen::VectorXd& values) const;

  OrthonormalLegendre1D reference_;
  std::shared_ptr<Mesh1D> mesh_;
  std::shared_ptr<HyperbolicEquation1D> hyperbolicEquation_;
  std::shared_ptr<HyperbolicNumericalFlux1D> hyperbolicNumericalFlux_;
  std::shared_ptr<HyperbolicBoundaryCondition1D> hyperbolicBoundary_;
  std::shared_ptr<ParabolicEquation1D> parabolicEquation_;
  BoundaryCondition1D parabolicBoundary_;
};

}  // namespace dgsem
