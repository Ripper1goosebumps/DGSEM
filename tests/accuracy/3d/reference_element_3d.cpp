#include "tests/common/test_utils_3d.hpp"

#include "dgsem/reference_element_3d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace {

bool rejectsDegree(int degree) {
  try {
    const dgsem::OrthonormalLegendre3D reference(degree);
    (void)reference;
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

bool rejectsOverflowingDegree() {
  try {
    const dgsem::OrthonormalLegendre3D reference(
        std::numeric_limits<int>::max());
    (void)reference;
  } catch (const std::overflow_error&) {
    return true;
  }
  return false;
}

template <typename Function>
bool throwsOutOfRange(Function&& function) {
  try {
    function();
  } catch (const std::out_of_range&) {
    return true;
  }
  return false;
}

double integerPower(double value, int exponent) {
  double result = 1.0;
  for (int i = 0; i < exponent; ++i) {
    result *= value;
  }
  return result;
}

void checkTensorDerivative(const dgsem::OrthonormalLegendre3D& reference,
                           int rPower, int sPower, int tPower) {
  using dgsem::test::requireNear;

  const int n = reference.numNodes1D();
  const Eigen::MatrixXd& D = reference.differentiationMatrix1D();
  Eigen::VectorXd values(reference.numNodes());
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const int node = reference.volumeNodeIndex(i, j, k);
        values(node) = integerPower(reference.nodes1D()(i), rPower) *
                       integerPower(reference.nodes1D()(j), sPower) *
                       integerPower(reference.nodes1D()(k), tPower);
      }
    }
  }

  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        double derivativeR = 0.0;
        double derivativeS = 0.0;
        double derivativeT = 0.0;
        for (int q = 0; q < n; ++q) {
          derivativeR += D(i, q) * values(reference.volumeNodeIndex(q, j, k));
          derivativeS += D(j, q) * values(reference.volumeNodeIndex(i, q, k));
          derivativeT += D(k, q) * values(reference.volumeNodeIndex(i, j, q));
        }

        const double r = reference.nodes1D()(i);
        const double s = reference.nodes1D()(j);
        const double t = reference.nodes1D()(k);
        const double exactR =
            rPower == 0
                ? 0.0
                : rPower * integerPower(r, rPower - 1) *
                      integerPower(s, sPower) * integerPower(t, tPower);
        const double exactS =
            sPower == 0
                ? 0.0
                : sPower * integerPower(r, rPower) *
                      integerPower(s, sPower - 1) * integerPower(t, tPower);
        const double exactT =
            tPower == 0
                ? 0.0
                : tPower * integerPower(r, rPower) *
                      integerPower(s, sPower) * integerPower(t, tPower - 1);

        requireNear(derivativeR, exactR, 2.0e-12,
                    "Three-dimensional r-line differentiation mismatch.");
        requireNear(derivativeS, exactS, 2.0e-12,
                    "Three-dimensional s-line differentiation mismatch.");
        requireNear(derivativeT, exactT, 2.0e-12,
                    "Three-dimensional t-line differentiation mismatch.");
      }
    }
  }
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  require(rejectsDegree(-1),
          "OrthonormalLegendre3D should reject negative degree.");
  require(rejectsDegree(0),
          "OrthonormalLegendre3D should reject degree zero.");
  require(rejectsOverflowingDegree(),
          "OrthonormalLegendre3D should reject overflowing node counts.");

  constexpr int degree = 4;
  const dgsem::OrthonormalLegendre3D reference(degree);
  const int n = degree + 1;

  require(reference.degree() == degree,
          "OrthonormalLegendre3D degree mismatch.");
  require(reference.numNodes1D() == n,
          "OrthonormalLegendre3D one-dimensional node count mismatch.");
  require(reference.numNodes() == n * n * n,
          "OrthonormalLegendre3D volume-node count mismatch.");
  require(reference.numFaceNodes() == n * n,
          "OrthonormalLegendre3D face-node count mismatch.");
  require(reference.faceNodeIndices().rows() ==
              dgsem::OrthonormalLegendre3D::kNumFaces &&
              reference.faceNodeIndices().cols() == n * n,
          "OrthonormalLegendre3D face-node table shape mismatch.");
  require(throwsOutOfRange([&] { reference.volumeNodeIndex(n, 0, 0); }),
          "Volume-node indexing should reject an invalid tensor index.");
  require(throwsOutOfRange([&] { reference.faceLocalNodeIndex(0, n); }),
          "Face-node indexing should reject an invalid tensor index.");
  require(throwsOutOfRange([&] {
            reference.faceNodeIndex(
                dgsem::OrthonormalLegendre3D::kNumFaces, 0, 0);
          }),
          "Face-node indexing should reject an invalid local face.");

  requireNear(reference.weights().sum(), 8.0, 2.0e-13,
              "Reference hexahedron quadrature weights should sum to eight.");
  requireNear(reference.faceWeights().sum(), 4.0, 1.0e-13,
              "Reference face quadrature weights should sum to four.");

  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < n; ++i) {
        const int node = reference.volumeNodeIndex(i, j, k);
        require(node == i + n * (j + n * k),
                "Three-dimensional volume-node flattening mismatch.");
        requireNear(reference.rNodes()(node), reference.nodes1D()(i), 0.0,
                    "Reference r-coordinate mismatch.");
        requireNear(reference.sNodes()(node), reference.nodes1D()(j), 0.0,
                    "Reference s-coordinate mismatch.");
        requireNear(reference.tNodes()(node), reference.nodes1D()(k), 0.0,
                    "Reference t-coordinate mismatch.");
        requireNear(reference.weights()(node),
                    reference.weights1D()(i) * reference.weights1D()(j) *
                        reference.weights1D()(k),
                    1.0e-15, "Reference tensor weight mismatch.");
      }
    }
  }

  for (int face = 0; face < dgsem::OrthonormalLegendre3D::kNumFaces;
       ++face) {
    std::set<int> nodesOnFace;
    for (int v = 0; v < n; ++v) {
      for (int u = 0; u < n; ++u) {
        const int faceNode = reference.faceLocalNodeIndex(u, v);
        require(faceNode == u + n * v,
                "Three-dimensional face-node flattening mismatch.");
        const int node = reference.faceNodeIndex(face, u, v);
        require(reference.faceNodeIndices()(face, faceNode) == node,
                "Face-node accessor and table disagree.");
        nodesOnFace.insert(node);

        switch (face) {
          case dgsem::OrthonormalLegendre3D::kLeftFace:
            requireNear(reference.rNodes()(node), -1.0, 1.0e-15,
                        "Left face must satisfy r = -1.");
            requireNear(reference.sNodes()(node), reference.nodes1D()(u), 0.0,
                        "Left face u-coordinate should be s.");
            requireNear(reference.tNodes()(node), reference.nodes1D()(v), 0.0,
                        "Left face v-coordinate should be t.");
            break;
          case dgsem::OrthonormalLegendre3D::kRightFace:
            requireNear(reference.rNodes()(node), 1.0, 1.0e-15,
                        "Right face must satisfy r = +1.");
            break;
          case dgsem::OrthonormalLegendre3D::kBottomFace:
            requireNear(reference.sNodes()(node), -1.0, 1.0e-15,
                        "Bottom face must satisfy s = -1.");
            requireNear(reference.rNodes()(node), reference.nodes1D()(u), 0.0,
                        "Bottom face u-coordinate should be r.");
            requireNear(reference.tNodes()(node), reference.nodes1D()(v), 0.0,
                        "Bottom face v-coordinate should be t.");
            break;
          case dgsem::OrthonormalLegendre3D::kTopFace:
            requireNear(reference.sNodes()(node), 1.0, 1.0e-15,
                        "Top face must satisfy s = +1.");
            break;
          case dgsem::OrthonormalLegendre3D::kBackFace:
            requireNear(reference.tNodes()(node), -1.0, 1.0e-15,
                        "Back face must satisfy t = -1.");
            requireNear(reference.rNodes()(node), reference.nodes1D()(u), 0.0,
                        "Back face u-coordinate should be r.");
            requireNear(reference.sNodes()(node), reference.nodes1D()(v), 0.0,
                        "Back face v-coordinate should be s.");
            break;
          case dgsem::OrthonormalLegendre3D::kFrontFace:
            requireNear(reference.tNodes()(node), 1.0, 1.0e-15,
                        "Front face must satisfy t = +1.");
            break;
        }

        requireNear(reference.faceWeights()(faceNode),
                    reference.weights1D()(u) * reference.weights1D()(v),
                    1.0e-15, "Reference face tensor weight mismatch.");
      }
    }
    require(static_cast<int>(nodesOnFace.size()) == reference.numFaceNodes(),
            "A reference face must contain n^2 unique nodes.");
  }

  requireNear(reference.faceLiftScale(
                  dgsem::OrthonormalLegendre3D::kLeftFace),
              1.0 / reference.weights1D()(0), 1.0e-15,
              "Negative reference-face lift scale mismatch.");
  requireNear(reference.faceLiftScale(
                  dgsem::OrthonormalLegendre3D::kFrontFace),
              1.0 / reference.weights1D()(n - 1), 1.0e-15,
              "Positive reference-face lift scale mismatch.");

  checkTensorDerivative(reference, 4, 3, 2);
  checkTensorDerivative(reference, 0, 2, 4);

  const double r = 0.13;
  const double s = -0.27;
  const double t = 0.41;
  const Eigen::VectorXd phi = reference.evalBasis(r, s, t);
  const Eigen::VectorXd dphiR = reference.evalBasisDerivativeR(r, s, t);
  const Eigen::VectorXd dphiS = reference.evalBasisDerivativeS(r, s, t);
  const Eigen::VectorXd dphiT = reference.evalBasisDerivativeT(r, s, t);
  require(phi.size() == reference.numNodes() &&
              dphiR.size() == reference.numNodes() &&
              dphiS.size() == reference.numNodes() &&
              dphiT.size() == reference.numNodes(),
          "Three-dimensional basis evaluation size mismatch.");

  const Eigen::VectorXd phiR = reference.lineReference().evalBasis(r);
  const Eigen::VectorXd phiS = reference.lineReference().evalBasis(s);
  const Eigen::VectorXd phiT = reference.lineReference().evalBasis(t);
  const Eigen::VectorXd lineDerivativeR =
      reference.lineReference().evalBasisDerivative(r);
  const Eigen::VectorXd lineDerivativeS =
      reference.lineReference().evalBasisDerivative(s);
  const Eigen::VectorXd lineDerivativeT =
      reference.lineReference().evalBasisDerivative(t);
  const int basisNode = reference.volumeNodeIndex(2, 1, 3);
  requireNear(phi(basisNode), phiR(2) * phiS(1) * phiT(3), 1.0e-15,
              "Three-dimensional tensor basis value mismatch.");
  requireNear(dphiR(basisNode),
              lineDerivativeR(2) * phiS(1) * phiT(3), 1.0e-15,
              "Three-dimensional tensor basis r-derivative mismatch.");
  requireNear(dphiS(basisNode),
              phiR(2) * lineDerivativeS(1) * phiT(3), 1.0e-15,
              "Three-dimensional tensor basis s-derivative mismatch.");
  requireNear(dphiT(basisNode),
              phiR(2) * phiS(1) * lineDerivativeT(3), 1.0e-15,
              "Three-dimensional tensor basis t-derivative mismatch.");

  const double lineCondition =
      reference.lineReference().vandermondeConditionNumber();
  requireNear(reference.vandermondeConditionNumber(),
              lineCondition * lineCondition * lineCondition, 1.0e-13,
              "Tensor-product Vandermonde condition number mismatch.");

  return 0;
}
