#include "dgsem/operators/3d/br1_parabolic_operator_3d.hpp"
#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

Eigen::VectorXd atNode(const Field3D& field, int q, int e) {
  Eigen::VectorXd value(field.numVars());
  for (int v = 0; v < field.numVars(); ++v) value(v) = field.var(v)(q, e);
  return value;
}
Eigen::Vector3d scaledNormal(const Mesh3D& mesh, int row, int e) {
  return {mesh.faceScaledNormalsX()(row, e), mesh.faceScaledNormalsY()(row, e),
          mesh.faceScaledNormalsZ()(row, e)};
}
Eigen::Vector3d faceCoordinate(const Mesh3D& mesh, int row, int e) {
  return {mesh.faceNodeX()(row, e), mesh.faceNodeY()(row, e), mesh.faceNodeZ()(row, e)};
}
Eigen::VectorXd projectedFlux(const ViscousFluxField3D& flux, int q, int e,
                            const Eigen::Vector3d& normal) {
  return normal.x() * atNode(flux.fluxX, q, e) + normal.y() * atNode(flux.fluxY, q, e) +
         normal.z() * atNode(flux.fluxZ, q, e);
}
void validateTrace(const Eigen::VectorXd& trace, int size) {
  if (trace.size() != size || !trace.allFinite()) {
    throw std::invalid_argument("BR1ParabolicOperator3D: invalid boundary trace.");
  }
}
void validateTime(double time) {
  if (!std::isfinite(time)) throw std::invalid_argument("Parabolic3D: non-finite time.");
}
bool isMPI(const BoundaryFaceCache3D& face) {
  return face.boundaryName.rfind("mpi_rank_",0)==0 ||
         face.boundaryName.rfind("mpi_periodic_rank_",0)==0;
}

}  // namespace

BR1ParabolicOperator3D::BR1ParabolicOperator3D(
    OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
    std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
    std::shared_ptr<ParabolicBoundaryCondition3D> boundary)
    : BR1ParabolicOperator3D(std::move(reference),std::move(mesh),std::move(diffusion),
                            std::move(boundary),false) {}

BR1ParabolicOperator3D::BR1ParabolicOperator3D(
    OrthonormalLegendre3D reference, const StaticLocalMesh3D& localMesh,
    std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
    std::shared_ptr<ParabolicBoundaryCondition3D> boundary)
    : BR1ParabolicOperator3D(std::move(reference),localMesh.meshPtr(),std::move(diffusion),
                            std::move(boundary),true) {
  std::map<int,std::pair<int,int>> metadata;
  for (const auto& face : localMesh.mpiInterfaceFaces()) {
    if (!metadata.emplace(face.localFace,std::make_pair(face.localElement,face.localFaceInElement)).second)
      throw std::invalid_argument("BR1Parabolic3D: duplicate MPI face metadata.");
  }
  int count=0;
  for (const auto& face : cache_.boundaryFaces) if (isMPI(face)) {
    ++count;
    const auto found=metadata.find(face.face);
    if (found==metadata.end() || found->second!=std::make_pair(face.element,face.localFace))
      throw std::invalid_argument("BR1Parabolic3D: incomplete MPI face metadata.");
  }
  if (count!=static_cast<int>(localMesh.mpiInterfaceFaces().size()))
    throw std::invalid_argument("BR1Parabolic3D: MPI face count mismatch.");
}

BR1ParabolicOperator3D::BR1ParabolicOperator3D(
    OrthonormalLegendre3D reference, std::shared_ptr<Mesh3D> mesh,
    std::shared_ptr<CompressibleViscousDiffusionModel3D> diffusion,
    std::shared_ptr<ParabolicBoundaryCondition3D> boundary, bool allowMPI)
    : reference_(std::move(reference)), mesh_(std::move(mesh)),
      diffusion_(std::move(diffusion)), boundary_(std::move(boundary)) {
  if (!mesh_ || !diffusion_ || !boundary_ || diffusion_->numVars() <= 0 ||
      diffusion_->numGradientVars() <= 0) {
    throw std::invalid_argument("BR1ParabolicOperator3D: null/invalid configuration.");
  }
  validateParabolicMesh3D(reference_, *mesh_);
  // One-time elementwise metric-identity check; do not repeat a tensor
  // differentiation just to validate geometry at every RK stage.
  const Eigen::MatrixXd* ja[3][3] = {
      {&mesh_->ja1x(), &mesh_->ja2x(), &mesh_->ja3x()},
      {&mesh_->ja1y(), &mesh_->ja2y(), &mesh_->ja3y()},
      {&mesh_->ja1z(), &mesh_->ja2z(), &mesh_->ja3z()}};
  const int nodes = reference_.numNodes1D();
  const auto& d = reference_.differentiationMatrix1D();
  const double derivativeScale = d.cwiseAbs().rowwise().sum().maxCoeff();
  for (int e = 0; e < numElements(); ++e) {
    double scale = 0;
    for (const auto& component : ja) for (const auto* values : component)
      scale = std::max(scale, values->col(e).cwiseAbs().maxCoeff());
    for (const auto& component : ja)
      for (int k = 0; k < nodes; ++k) for (int j = 0; j < nodes; ++j)
        for (int i = 0; i < nodes; ++i) {
          double residual = 0;
          for (int l = 0; l < nodes; ++l) {
            residual += d(i,l)*(*component[0])(l+nodes*(j+nodes*k),e) +
                        d(j,l)*(*component[1])(i+nodes*(l+nodes*k),e) +
                        d(k,l)*(*component[2])(i+nodes*(j+nodes*l),e);
          }
          if (!std::isfinite(residual) || std::abs(residual) > 2e-11*derivativeScale*scale)
            throw std::invalid_argument("Parabolic3D: discrete metric identity is not satisfied.");
        }
  }
  boundary_->validateForDiffusion(*diffusion_);
  cache_ = buildMeshComputationCache3D(mesh_->topology());
  const int rows = 6 * numFaceNodes();
  if (mesh_->numFacesPerElement() != 6) {
    throw std::invalid_argument("Parabolic3D: expected hexahedral faces.");
  }
  const Eigen::MatrixXd* faces[] = {&mesh_->faceNodeX(), &mesh_->faceNodeY(),
      &mesh_->faceNodeZ(), &mesh_->faceNormalsX(), &mesh_->faceNormalsY(),
      &mesh_->faceNormalsZ(), &mesh_->faceJacobians(), &mesh_->faceScaledNormalsX(),
      &mesh_->faceScaledNormalsY(), &mesh_->faceScaledNormalsZ()};
  for (const auto* values : faces) {
    if (values->rows() != rows || values->cols() != numElements() || !values->allFinite()) {
      throw std::invalid_argument("Parabolic3D: invalid face geometry shape/values.");
    }
  }
  for (int e = 0; e < numElements(); ++e) for (int row = 0; row < rows; ++row) {
    const Eigen::Vector3d n = scaledNormal(*mesh_, row, e);
    const Eigen::Vector3d unit(mesh_->faceNormalsX()(row, e), mesh_->faceNormalsY()(row, e),
                               mesh_->faceNormalsZ()(row, e));
    if (!(n.norm() > 0.0) || !std::isfinite(n.norm()) ||
        (unit - n / n.norm()).norm() > 2.0e-11 ||
        std::abs(mesh_->faceJacobians()(row, e) - n.norm()) > 2.0e-11 * n.norm()) {
      throw std::invalid_argument("Parabolic3D: inconsistent scaled face normal.");
    }
    const int face = row / numFaceNodes(), a = row % numFaceNodes();
    const int q = reference_.faceNodeIndices()(face,a);
    // Face ordering is (-r,+r,-s,+s,-t,+t). Synchronized common metrics
    // may differ by roundoff, but not by an independently chosen geometry.
    Eigen::Vector3d expected;
    for (int c = 0; c < 3; ++c) expected(c) = (*ja[c][face/2])(q,e);
    expected *= face % 2 ? 1.0 : -1.0;
    if ((n-expected).norm() > 2e-9*std::max(n.norm(),expected.norm()))
      throw std::invalid_argument("Parabolic3D: face normal does not match the volume metric trace.");
  }
  const auto* registry = dynamic_cast<const ParabolicBoundaryRegistry3D*>(boundary_.get());
  for (const auto& face : cache_.boundaryFaces) {
    if (isMPI(face)) {
      containsMPIFaces_=true;
      if (!allowMPI) throw std::invalid_argument("Parabolic3D: serial BR1 cannot use MPI partition faces.");
      continue;
    }
    if (registry) registry->boundaryForName(face.boundaryName);
  }
  const int n = reference_.numNodes1D();
  for (const auto& face : cache_.interfaces) for (int a = 0; a < numFaceNodes(); ++a) {
    const int b = face.matchedSecondaryNode(a % n, a / n, n);
    const int rp = face.primaryLocalFace * numFaceNodes() + a;
    const int rs = face.secondaryLocalFace * numFaceNodes() + b;
    const auto np = scaledNormal(*mesh_, rp, face.primaryElement);
    const auto ns = scaledNormal(*mesh_, rs, face.secondaryElement);
    const auto xp = faceCoordinate(*mesh_, rp, face.primaryElement);
    const auto xs = faceCoordinate(*mesh_, rs, face.secondaryElement);
    if ((np + ns).norm() > 2.0e-9 * std::max(np.norm(), ns.norm()) ||
        !face.translation.allFinite() ||
        (xs - xp - face.translation).norm() >
            2.0e-11 * std::max({1.0, xp.norm(), xs.norm(), face.translation.norm()})) {
      throw std::invalid_argument("Parabolic3D: mismatched interface geometry/permutation.");
    }
  }
}

Field3D BR1ParabolicOperator3D::computeGradientVariables(const Field3D& state) const {
  if (state.numVars() != numVariables() || state.numNodesPerElement() != numNodesPerElement() ||
      state.numElements() != numElements()) {
    throw std::invalid_argument("BR1ParabolicOperator3D: conservative field shape mismatch.");
  }
  return computeNavierStokesGradientVariables3D(*diffusion_, state);
}

double BR1ParabolicOperator3D::estimateParabolicDt(
    const Field3D& state, double cflParabolic) const {
  return estimateParabolicDt3D(reference_, *diffusion_, state, *mesh_, cflParabolic);
}

ParabolicFaceGeometry3D BR1ParabolicOperator3D::boundaryGeometry(
    const BoundaryFaceCache3D& face, int a) const {
  const int row = face.localFace * numFaceNodes() + a;
  ParabolicFaceGeometry3D geometry;
  geometry.boundaryName = face.boundaryName;
  geometry.element = face.element;
  geometry.localFace = face.localFace;
  geometry.localNode = a;
  geometry.coordinate = faceCoordinate(*mesh_, row, face.element);
  const Eigen::Vector3d normal = scaledNormal(*mesh_, row, face.element);
  geometry.surfaceJacobian = normal.norm();
  geometry.outwardNormal = normal / geometry.surfaceJacobian;
  return geometry;
}

void BR1ParabolicOperator3D::liftGradient(ParabolicGradient3D& gradient, int e,
    int face, int a, const Eigen::VectorXd& jump) const {
  liftGradientNormal(gradient,e,face,a,jump,scaledNormal(*mesh_,face*numFaceNodes()+a,e));
}

void BR1ParabolicOperator3D::liftGradientNormal(ParabolicGradient3D& gradient, int e,
    int face, int a, const Eigen::VectorXd& jump, const Eigen::Vector3d& normal) const {
  const int q = reference_.faceNodeIndices()(face, a);
  const Eigen::Vector3d factor = reference_.faceLiftScale(face) /
      mesh_->jacobians()(q, e) * normal;
  for (int v = 0; v < numGradientVariables(); ++v) {
    gradient.dWdx().var(v)(q, e) += factor.x() * jump(v);
    gradient.dWdy().var(v)(q, e) += factor.y() * jump(v);
    gradient.dWdz().var(v)(q, e) += factor.z() * jump(v);
  }
}

ParabolicGradient3D BR1ParabolicOperator3D::gradientFromVariables(
    const Field3D& state, const Field3D& w, double time, bool physicalOnly) const {
  auto gradient = computeBR1VolumeGradient3D(reference_, w, *mesh_);
  const int n = reference_.numNodes1D();
  for (const auto& face : cache_.interfaces) for (int a = 0; a < numFaceNodes(); ++a) {
    const int b = face.matchedSecondaryNode(a % n, a / n, n);
    const int qp = reference_.faceNodeIndices()(face.primaryLocalFace, a);
    const int qs = reference_.faceNodeIndices()(face.secondaryLocalFace, b);
    const Eigen::VectorXd wp = atNode(w, qp, face.primaryElement);
    const Eigen::VectorXd ws = atNode(w, qs, face.secondaryElement);
    // A single shared trace; each lift supplies its own outward normal.
    const Eigen::VectorXd trace = 0.5 * (wp + ws);
    liftGradient(gradient, face.primaryElement, face.primaryLocalFace, a, trace - wp);
    liftGradient(gradient, face.secondaryElement, face.secondaryLocalFace, b, trace - ws);
  }
  for (const auto& face : cache_.boundaryFaces) for (int a = 0; a < numFaceNodes(); ++a) {
    if (physicalOnly && isMPI(face)) continue;
    const int q = reference_.faceNodeIndices()(face.localFace, a);
    const Eigen::VectorXd interior = atNode(w, q, face.element);
    const Eigen::VectorXd trace = boundary_->boundaryGradientVariablesWithState(
        *diffusion_, boundaryGeometry(face, a), atNode(state, q, face.element), interior, time);
    validateTrace(trace, numGradientVariables());
    liftGradient(gradient, face.element, face.localFace, a, trace - interior);
  }
  return gradient;
}

ParabolicGradient3D BR1ParabolicOperator3D::computeGradient(
    const Field3D& state, double time) const {
  requireSerial();
  validateTime(time);
  return gradientFromVariables(state, computeGradientVariables(state), time);
}

void BR1ParabolicOperator3D::liftFlux(Field3D& rhs, const ViscousFluxField3D& flux,
    int e, int face, int a, const Eigen::VectorXd& numericalScaledFlux) const {
  const int q = reference_.faceNodeIndices()(face, a);
  const Eigen::Vector3d normal = scaledNormal(*mesh_, face * numFaceNodes() + a, e);
  const Eigen::VectorXd correction = reference_.faceLiftScale(face) /
      mesh_->jacobians()(q, e) * (numericalScaledFlux - projectedFlux(flux, q, e, normal));
  // Positive divergence of viscous flux; Euler's flux residual has the opposite sign.
  for (int v = 0; v < numVariables(); ++v) rhs.var(v)(q, e) += correction(v);
}

Field3D BR1ParabolicOperator3D::computeParabolicRHS(const Field3D& state, double time) const {
  requireSerial();
  validateTime(time);
  const Field3D w = computeGradientVariables(state);
  const auto gradient = gradientFromVariables(state, w, time);
  const auto flux = computeNavierStokesViscousFluxes3D(*diffusion_, w, gradient);
  return divergenceFromFluxes(state,w,gradient,flux,time,false);
}

Field3D BR1ParabolicOperator3D::divergenceFromFluxes(
    const Field3D& state, const Field3D& w, const ParabolicGradient3D& gradient, const ViscousFluxField3D& flux,
    double time, bool physicalOnly) const {
  auto rhs = computeViscousVolumeDivergence3D(reference_, flux, *mesh_);
  const int n = reference_.numNodes1D();
  for (const auto& face : cache_.interfaces) for (int a = 0; a < numFaceNodes(); ++a) {
    const int b = face.matchedSecondaryNode(a % n, a / n, n);
    const int qp = reference_.faceNodeIndices()(face.primaryLocalFace, a);
    const int qs = reference_.faceNodeIndices()(face.secondaryLocalFace, b);
    const Eigen::Vector3d normal = scaledNormal(*mesh_, face.primaryLocalFace * numFaceNodes() + a,
                                               face.primaryElement);
    const Eigen::VectorXd trace = 0.5 * (projectedFlux(flux, qp, face.primaryElement, normal) +
        projectedFlux(flux, qs, face.secondaryElement, normal));
    liftFlux(rhs, flux, face.primaryElement, face.primaryLocalFace, a, trace);
    liftFlux(rhs, flux, face.secondaryElement, face.secondaryLocalFace, b, -trace);
  }
  for (const auto& face : cache_.boundaryFaces) for (int a = 0; a < numFaceNodes(); ++a) {
    if (physicalOnly && isMPI(face)) continue;
    const int q = reference_.faceNodeIndices()(face.localFace, a);
    const auto geometry = boundaryGeometry(face, a);
    const Eigen::VectorXd trace = boundary_->normalViscousFluxWithState(*diffusion_, geometry,
        atNode(state, q, face.element), atNode(w, q, face.element), atNode(gradient.dWdx(), q, face.element),
        atNode(gradient.dWdy(), q, face.element), atNode(gradient.dWdz(), q, face.element), time);
    validateTrace(trace, numVariables());
    liftFlux(rhs, flux, face.element, face.localFace, a, geometry.surfaceJacobian * trace);
  }
  return rhs;
}

void BR1ParabolicOperator3D::requireSerial() const {
  if (containsMPIFaces_) throw std::invalid_argument("BR1Parabolic3D: use MPI gradient/RHS for a partition mesh.");
}

ParabolicGradient3D BR1ParabolicOperator3D::mpiGradient(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange, Field3D& w) const {
  ParabolicGradient3D gradient;
  mpiCollectiveTry(exchange.communicator(),"NS3D gradient preparation",[&] {
    exchange.validateFor(localMesh,reference_);
    if (localMesh.meshPtr().get()!=mesh_.get())
      throw std::invalid_argument("BR1Parabolic3D: local mesh/operator mismatch.");
    validateTime(time);
    w=computeGradientVariables(state);
    gradient=gradientFromVariables(state,w,time,true);
  });
  const auto& remote=exchange.exchangeFaceStates(w);
  mpiCollectiveTry(exchange.communicator(),"NS3D gradient trace lifting",[&] {
    for (int f=0; f<exchange.numInterfaces(); ++f) {
      const auto& face=localMesh.mpiInterfaceFaces()[f];
      for (int a=0; a<numFaceNodes(); ++a) {
        const int q=reference_.faceNodeIndices()(face.localFaceInElement,a);
        const Eigen::VectorXd jump=.5*(remote[f].row(a).transpose()-atNode(w,q,face.localElement));
        const Eigen::Vector3d normal=exchange.canonicalScaledNormals()[f].row(a).transpose();
        liftGradientNormal(gradient,face.localElement,face.localFaceInElement,a,jump,normal);
      }
    }
  });
  return gradient;
}

ParabolicGradient3D BR1ParabolicOperator3D::computeGradientWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  Field3D w;
  return mpiGradient(state,time,localMesh,exchange,w);
}

Field3D BR1ParabolicOperator3D::computeParabolicRHSWithMPIInterfaceFaces(
    const Field3D& state, double time, const StaticLocalMesh3D& localMesh,
    const MPIInterfaceExchangeCache3D& exchange) const {
  Field3D w;
  const auto gradient=mpiGradient(state,time,localMesh,exchange,w);
  ViscousFluxField3D flux;
  Field3D rhs;
  std::vector<Eigen::MatrixXd> faces;
  mpiCollectiveTry(exchange.communicator(),"NS3D viscous flux preparation",[&] {
    flux=computeNavierStokesViscousFluxes3D(*diffusion_,w,gradient);
    rhs=divergenceFromFluxes(state,w,gradient,flux,time,true);
    faces.resize(exchange.numInterfaces());
    for (int f=0; f<exchange.numInterfaces(); ++f) {
      const auto& face=localMesh.mpiInterfaceFaces()[f];
      faces[f].resize(numFaceNodes(),numVariables());
      for (int a=0; a<numFaceNodes(); ++a) {
        const int q=reference_.faceNodeIndices()(face.localFaceInElement,a);
        const Eigen::Vector3d normal=exchange.canonicalScaledNormals()[f].row(a).transpose();
        faces[f].row(a)=projectedFlux(flux,q,face.localElement,normal).transpose();
      }
      if (!faces[f].allFinite()) throw std::runtime_error("Non-finite MPI viscous flux.");
    }
  });
  const auto& remote=exchange.exchangeFaceData(numVariables(),faces);
  mpiCollectiveTry(exchange.communicator(),"NS3D viscous interface lifting",[&] {
    for (int f=0; f<exchange.numInterfaces(); ++f) {
      const auto& face=localMesh.mpiInterfaceFaces()[f];
      for (int a=0; a<numFaceNodes(); ++a) {
        // Both payloads use their own canonical outward normal. Reverse the
        // neighbor's sign BEFORE averaging, so the two ranks get exact opposites.
        const Eigen::VectorXd trace=.5*(faces[f].row(a)-remote[f].row(a)).transpose();
        liftFlux(rhs,flux,face.localElement,face.localFaceInElement,a,trace);
      }
    }
  });
  return rhs;
}

}  // namespace dgsem
