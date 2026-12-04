#pragma once

#include <Eigen/Dense>

#include <initializer_list>
#include <map>
#include <memory>
#include <string>

namespace dgsem {

class HyperbolicEquation3D;
class HyperbolicNumericalFlux3D;

struct HyperbolicFaceGeometry3D {
  std::string boundaryName;
  int element = -1;
  int localFace = -1;
  int localNode = -1;
  Eigen::Vector3d coordinate = Eigen::Vector3d::Zero();
  Eigen::Vector3d outwardNormal = Eigen::Vector3d::Zero();
  double surfaceJacobian = 0.0;
};

class HyperbolicBoundaryCondition3D {
 public:
  virtual ~HyperbolicBoundaryCondition3D() = default;

  virtual std::string name() const = 0;
  virtual void validateForEquation(const HyperbolicEquation3D& equation) const = 0;
  Eigen::VectorXd exteriorState(const HyperbolicEquation3D& equation,
                                const HyperbolicFaceGeometry3D& faceGeometry,
                                const Eigen::VectorXd& interiorState) const {
    return exteriorState(equation, faceGeometry, interiorState, 0.0);
  }
  virtual Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const = 0;
  virtual Eigen::VectorXd numericalFlux(
      const HyperbolicEquation3D& equation,
      const HyperbolicNumericalFlux3D& defaultNumericalFlux,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const;
};

class HyperbolicBoundaryRegistry3D final
    : public HyperbolicBoundaryCondition3D {
 public:
  struct Entry {
    std::string boundaryName;
    std::shared_ptr<HyperbolicBoundaryCondition3D> boundary;
  };

  using HyperbolicBoundaryCondition3D::exteriorState;

  HyperbolicBoundaryRegistry3D() = default;
  HyperbolicBoundaryRegistry3D(std::initializer_list<Entry> entries);

  HyperbolicBoundaryRegistry3D& registerBoundary(
      std::string boundaryName,
      std::shared_ptr<HyperbolicBoundaryCondition3D> boundary);

  bool hasBoundaryName(const std::string& boundaryName) const;
  const HyperbolicBoundaryCondition3D& boundaryForName(
      const std::string& boundaryName) const;

  std::string name() const override { return "BoundaryRegistry3D"; }
  void validateForEquation(const HyperbolicEquation3D& equation) const override;
  Eigen::VectorXd exteriorState(
      const HyperbolicEquation3D& equation,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;
  Eigen::VectorXd numericalFlux(
      const HyperbolicEquation3D& equation,
      const HyperbolicNumericalFlux3D& defaultNumericalFlux,
      const HyperbolicFaceGeometry3D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override;

 private:
  std::map<std::string, std::shared_ptr<HyperbolicBoundaryCondition3D>>
      entriesByName_;
};

}  // namespace dgsem
