#pragma once

#include "dgsem/operators/3d/parabolic_operator_3d.hpp"

namespace dgsem {

class BR1ParabolicOperator3D final : public ParabolicOperator3D {
 public:
  BR1ParabolicOperator3D(OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
      std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition3D> boundary =
          std::make_shared<ParabolicBoundaryRegistry3D>());
  BR1ParabolicOperator3D(OrthonormalLegendre3D reference,
      const StaticLocalMesh3D& localMesh,
      std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition3D> boundary =
          std::make_shared<ParabolicBoundaryRegistry3D>());
  int numVariables() const noexcept override { return diffusion_->numVars(); }
  int numGradientVariables() const noexcept override { return diffusion_->numGradientVars(); }
  int numNodesPerElement() const noexcept override { return reference_.numNodes(); }
  int numFaceNodes() const noexcept override { return reference_.numFaceNodes(); }
  int numElements() const noexcept override { return mesh_->numElements(); }
  const OrthonormalLegendre3D& reference() const noexcept override { return reference_; }
  const Mesh3D& mesh() const noexcept override { return *mesh_; }
  const CompressibleViscousDiffusionModel3D& diffusion() const noexcept override { return *diffusion_; }
  const ParabolicBoundaryCondition3D& parabolicBoundary() const noexcept override { return *boundary_; }
  const MeshComputationCache3D& meshCache() const noexcept override { return cache_; }
  Field3D computeGradientVariables(const Field3D& state) const override;
  double estimateParabolicDt(const Field3D& state, double cflParabolic) const override;
  ParabolicGradient3D computeGradient(const Field3D& state, double time = 0.0) const override;
  Field3D computeParabolicRHS(const Field3D& state, double time = 0.0) const override;
  ParabolicGradient3D computeGradientWithMPIInterfaceFaces(
      const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange) const override;
  Field3D computeParabolicRHSWithMPIInterfaceFaces(
      const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
      const MPIInterfaceExchangeCache3D& exchange) const override;

 private:
  BR1ParabolicOperator3D(OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
      std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
      std::shared_ptr<ParabolicBoundaryCondition3D> boundary, bool allowMPI);
  ParabolicGradient3D gradientFromVariables(const Field3D& state, const Field3D& w, double time,
                                           bool physicalOnly = false) const;
  ParabolicGradient3D mpiGradient(const Field3D& state, double time,
      const StaticLocalMesh3D& localMesh, const MPIInterfaceExchangeCache3D& exchange,
      Field3D& w) const;
  Field3D divergenceFromFluxes(const Field3D& state, const Field3D& w, const ParabolicGradient3D& gradient,
      const ViscousFluxField3D& flux, double time, bool physicalOnly) const;
  void requireSerial() const;
  ParabolicFaceGeometry3D boundaryGeometry(const BoundaryFaceCache3D& face, int localNode) const;
  void liftGradient(ParabolicGradient3D& gradient, int element, int face, int localNode,
                    const Eigen::VectorXd& jump) const;
  void liftGradientNormal(ParabolicGradient3D& gradient, int element, int face,
      int localNode, const Eigen::VectorXd& jump, const Eigen::Vector3d& normal) const;
  void liftFlux(Field3D& rhs, const ViscousFluxField3D& flux, int element, int face,
                int localNode, const Eigen::VectorXd& numericalScaledFlux) const;
  OrthonormalLegendre3D reference_;
  std::shared_ptr<Mesh3D> mesh_;
  std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion_;
  std::shared_ptr<ParabolicBoundaryCondition3D> boundary_;
  MeshComputationCache3D cache_;
  bool containsMPIFaces_ = false;
};

}  // namespace dgsem
