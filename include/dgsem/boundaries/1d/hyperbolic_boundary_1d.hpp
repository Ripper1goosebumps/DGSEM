#pragma once

#include <Eigen/Dense>

#include <string>

namespace dgsem {

class HyperbolicEquation1D;

enum class HyperbolicBoundarySide1D {
  Left,
  Right,
};

struct HyperbolicFaceGeometry1D {
  HyperbolicBoundarySide1D side = HyperbolicBoundarySide1D::Left;
  double outwardNormal = 0.0;
  double coordinate = 0.0;
};

class HyperbolicBoundaryCondition1D {
 public:
  virtual ~HyperbolicBoundaryCondition1D() = default;

  virtual std::string name() const = 0;
  virtual bool isPeriodic() const noexcept { return false; }
  virtual void validateForEquation(const HyperbolicEquation1D& equation) const = 0;
  virtual Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const = 0;
};

class PeriodicHyperbolicBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  std::string name() const override { return "Periodic"; }
  bool isPeriodic() const noexcept override { return true; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;
};

class DirichletHyperbolicBoundary1D final : public HyperbolicBoundaryCondition1D {
 public:
  DirichletHyperbolicBoundary1D(Eigen::VectorXd leftState, Eigen::VectorXd rightState);

  std::string name() const override { return "Dirichlet"; }
  void validateForEquation(const HyperbolicEquation1D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation1D& equation, const HyperbolicFaceGeometry1D& faceGeometry,
      const Eigen::VectorXd& interiorState) const override;

  const Eigen::VectorXd& leftState() const noexcept { return leftState_; }
  const Eigen::VectorXd& rightState() const noexcept { return rightState_; }

 private:
  Eigen::VectorXd leftState_;
  Eigen::VectorXd rightState_;
};

}  // namespace dgsem
