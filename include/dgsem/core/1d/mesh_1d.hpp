#pragma once

#include <Eigen/Dense>

namespace dgsem {

class Mesh1D {
 public:
  virtual ~Mesh1D() = default;

  virtual int numElements() const noexcept = 0;
  virtual const Eigen::VectorXd& edges() const noexcept = 0;
  virtual const Eigen::VectorXd& elementSizes() const noexcept = 0;
  virtual const Eigen::VectorXd& jacobians() const noexcept = 0;
  virtual const Eigen::VectorXd& rx() const noexcept = 0;

  Eigen::RowVectorXd elementCenters() const;
  Eigen::MatrixXd physicalNodes(const Eigen::VectorXd& referenceNodes) const;
};

class SegmentMesh1D final : public Mesh1D {
 public:
  SegmentMesh1D(double xLeft, double xRight, int numElements);
  explicit SegmentMesh1D(const Eigen::VectorXd& edges);

  int numElements() const noexcept override { return numElements_; }
  const Eigen::VectorXd& edges() const noexcept override { return edges_; }
  const Eigen::VectorXd& elementSizes() const noexcept override { return dx_; }
  const Eigen::VectorXd& jacobians() const noexcept override { return J_; }
  const Eigen::VectorXd& rx() const noexcept override { return rx_; }

 private:
  void buildFromEdges(const Eigen::VectorXd& edges);

  int numElements_ = 0;
  Eigen::VectorXd edges_;
  Eigen::VectorXd dx_;
  Eigen::VectorXd J_;
  Eigen::VectorXd rx_;
};

}  // namespace dgsem

