#pragma once

#include <Eigen/Dense>

#include <initializer_list>
#include <map>
#include <memory>
#include <string>

namespace dgsem {

class HyperbolicEquation2D;
class HyperbolicNumericalFlux2D;

struct HyperbolicFaceGeometry2D {
  std::string boundaryName;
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
  virtual void validateForEquation(const HyperbolicEquation2D& equation) const = 0;
  Eigen::VectorXd exteriorState(const HyperbolicEquation2D& equation,
                                const HyperbolicFaceGeometry2D& faceGeometry,
                                const Eigen::VectorXd& interiorState) const {
    return exteriorState(equation, faceGeometry, interiorState, 0.0);
  }
  virtual Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const = 0;
  virtual Eigen::VectorXd numericalFlux(
      const HyperbolicEquation2D& equation,
      const HyperbolicNumericalFlux2D& defaultNumericalFlux,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const;
};

class HyperbolicBoundaryRegistry2D final : public HyperbolicBoundaryCondition2D {
 public:
  struct Entry {
    std::string boundaryName;
    std::shared_ptr<HyperbolicBoundaryCondition2D> boundary;
  };

  using HyperbolicBoundaryCondition2D::exteriorState;

  HyperbolicBoundaryRegistry2D() = default;
  HyperbolicBoundaryRegistry2D(std::initializer_list<Entry> entries);

  HyperbolicBoundaryRegistry2D& registerBoundary(
      std::string boundaryName,
      std::shared_ptr<HyperbolicBoundaryCondition2D> boundary);

  bool hasBoundaryName(const std::string& boundaryName) const;
  const HyperbolicBoundaryCondition2D& boundaryForName(
      const std::string& boundaryName) const;

  std::string name() const override { return "BoundaryRegistry2D"; }
  void validateForEquation(const HyperbolicEquation2D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation2D& equation, const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
  Eigen::VectorXd numericalFlux(
      const HyperbolicEquation2D& equation,
      const HyperbolicNumericalFlux2D& defaultNumericalFlux,
      const HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  std::map<std::string, std::shared_ptr<HyperbolicBoundaryCondition2D>> entriesByName_;
};

}  // namespace dgsem
