#pragma once

#include <Eigen/Dense>

#include <memory>
#include <string>

#include "dgsem/core/2d/mesh_2d.hpp"

namespace dgsem {

class HyperbolicEquation2D;

struct HyperbolicFaceGeometry2D {
  Mesh2D::BoundaryTag boundaryTag = Mesh2D::kInteriorBoundary;
  int element = -1;
  int localFace = -1;
  int localNode = -1;
  Eigen::Vector2d coordinate = Eigen::Vector2d::Zero();
  Eigen::Vector2d outwardNormal = Eigen::Vector2d::Zero();
  double surfaceJacobian = 0.0;
};

class HyperbolicBoundaryCondition2D {
 public:
  virtual ~HyperbolicBoundaryCondition2D() = default;

  virtual std::string name() const = 0;
  virtual bool isPeriodic() const noexcept { return false; }
  virtual void validateForEquation(const HyperbolicEquation2D& equation) const = 0;
  Eigen::VectorXd exteriorState(const HyperbolicEquation2D& equation,
                                const HyperbolicFaceGeometry2D& faceGeometry,
                                const Eigen::VectorXd& interiorState) const {
    return exteriorState(equation, faceGeometry, interiorState, 0.0);
  }
  virtual Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const = 0;
};

class TaggedHyperbolicBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  TaggedHyperbolicBoundary2D(std::shared_ptr<HyperbolicBoundaryCondition2D> leftBoundary,
                             std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary,
                             std::shared_ptr<HyperbolicBoundaryCondition2D> bottomBoundary,
                             std::shared_ptr<HyperbolicBoundaryCondition2D> topBoundary);

  std::string name() const override { return "TaggedBoundary2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

  const HyperbolicBoundaryCondition2D& leftBoundary() const noexcept {
    return *leftBoundary_;
  }
  const HyperbolicBoundaryCondition2D& rightBoundary() const noexcept {
    return *rightBoundary_;
  }
  const HyperbolicBoundaryCondition2D& bottomBoundary() const noexcept {
    return *bottomBoundary_;
  }
  const HyperbolicBoundaryCondition2D& topBoundary() const noexcept {
    return *topBoundary_;
  }

 private:
  const HyperbolicBoundaryCondition2D& boundaryForTag(Mesh2D::BoundaryTag boundaryTag) const;

  std::shared_ptr<HyperbolicBoundaryCondition2D> leftBoundary_;
  std::shared_ptr<HyperbolicBoundaryCondition2D> rightBoundary_;
  std::shared_ptr<HyperbolicBoundaryCondition2D> bottomBoundary_;
  std::shared_ptr<HyperbolicBoundaryCondition2D> topBoundary_;
};

class PeriodicHyperbolicBoundary2D final : public HyperbolicBoundaryCondition2D {
 public:
  using HyperbolicBoundaryCondition2D::exteriorState;

  std::string name() const override { return "Periodic"; }
  bool isPeriodic() const noexcept override { return true; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
};

}  // namespace dgsem
