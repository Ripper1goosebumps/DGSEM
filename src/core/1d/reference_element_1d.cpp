#include "dgsem/core/1d/reference_element_1d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace dgsem {
namespace {

inline double endpointLegendreDerivative(int n, double x) {
  if (n == 0) {
    return 0.0;
  }
  const double base = 0.5 * static_cast<double>(n) * static_cast<double>(n + 1);
  if (x > 0.0) {
    return base;
  }
  const double sign = ((n + 1) % 2 == 0) ? 1.0 : -1.0;
  return sign * base;
}

}  // namespace

OrthonormalLegendre1D::OrthonormalLegendre1D(int degree) : degree_(degree) {
  if (degree_ < 0) {
    throw std::invalid_argument("Polynomial degree must be >= 0 for DGSEM.");
  }

  const int np = numNodes();
  nodes_.setZero(np);
  weights_.setZero(np);
  V_.setZero(np, np);
  Vr_.setZero(np, np);
  D_.setZero(np, np);
  LIFT_.setZero(np, 2);

  buildGLLNodesWeights();
  buildReferenceMatrices();
}

double OrthonormalLegendre1D::normalizedScale(int n) {
  return std::sqrt((2.0 * static_cast<double>(n) + 1.0) / 2.0);
}

void OrthonormalLegendre1D::legendreAndDerivative(int n, double x, double& pn,
                                                  double& dpn) {
  if (n == 0) {
    pn = 1.0;
    dpn = 0.0;
    return;
  }

  double pnm1 = 1.0;
  double pnCur = x;

  if (n == 1) {
    pn = pnCur;
    dpn = 1.0;
    return;
  }

  for (int k = 1; k < n; ++k) {
    const double kp1 = static_cast<double>(k + 1);
    const double pnp1 =
        ((2.0 * static_cast<double>(k) + 1.0) * x * pnCur - static_cast<double>(k) * pnm1) /
        kp1;
    pnm1 = pnCur;
    pnCur = pnp1;
  }

  pn = pnCur;

  const double oneMinusX2 = 1.0 - x * x;
  if (std::abs(oneMinusX2) < 32.0 * std::numeric_limits<double>::epsilon()) {
    dpn = endpointLegendreDerivative(n, x);
    return;
  }

  dpn = static_cast<double>(n) * (pnm1 - x * pn) / oneMinusX2;
}

void OrthonormalLegendre1D::buildGLLNodesWeights() {
  const int N = degree_;
  const int np = numNodes();
  const double pi = std::acos(-1.0);

  if (N == 0) {
    nodes_(0) = 0.0;
    weights_(0) = 2.0;
    return;
  }

  nodes_(0) = -1.0;
  nodes_(N) = 1.0;

  for (int i = 1; i < N; ++i) {
    double x = -std::cos(pi * static_cast<double>(i) / static_cast<double>(N));

    for (int iter = 0; iter < 100; ++iter) {
      double pn = 0.0;
      double dpn = 0.0;
      double pnm1 = 0.0;
      double dpnm1 = 0.0;

      legendreAndDerivative(N, x, pn, dpn);
      legendreAndDerivative(N - 1, x, pnm1, dpnm1);

      const double q = pnm1 - x * pn;
      const double dq = dpnm1 - pn - x * dpn;
      const double dx = -q / dq;
      x += dx;

      if (std::abs(dx) < 5e-15) {
        break;
      }
    }

    nodes_(i) = x;
  }

  for (int i = 0; i < np; ++i) {
    double pn = 0.0;
    double dpn = 0.0;
    legendreAndDerivative(N, nodes_(i), pn, dpn);
    weights_(i) = 2.0 /
                  (static_cast<double>(N) * static_cast<double>(N + 1) * pn * pn);
  }
}

void OrthonormalLegendre1D::buildReferenceMatrices() {
  const int np = numNodes();

  for (int i = 0; i < np; ++i) {
    for (int n = 0; n <= degree_; ++n) {
      double pn = 0.0;
      double dpn = 0.0;
      legendreAndDerivative(n, nodes_(i), pn, dpn);

      const double c = normalizedScale(n);
      V_(i, n) = c * pn;
      Vr_(i, n) = c * dpn;
    }
  }

  D_ = V_.transpose().colPivHouseholderQr().solve(Vr_.transpose()).transpose();

  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(np, 2);
  E(0, 0) = 1.0;
  E(np - 1, 1) = 1.0;
  LIFT_ = weights_.cwiseInverse().asDiagonal() * E;
}

Eigen::VectorXd OrthonormalLegendre1D::evalBasis(double x) const {
  Eigen::VectorXd phi = Eigen::VectorXd::Zero(numNodes());
  for (int n = 0; n <= degree_; ++n) {
    double pn = 0.0;
    double dpn = 0.0;
    legendreAndDerivative(n, x, pn, dpn);
    phi(n) = normalizedScale(n) * pn;
  }
  return phi;
}

Eigen::VectorXd OrthonormalLegendre1D::evalBasisDerivative(double x) const {
  Eigen::VectorXd dphi = Eigen::VectorXd::Zero(numNodes());
  for (int n = 0; n <= degree_; ++n) {
    double pn = 0.0;
    double dpn = 0.0;
    legendreAndDerivative(n, x, pn, dpn);
    dphi(n) = normalizedScale(n) * dpn;
  }
  return dphi;
}

double OrthonormalLegendre1D::vandermondeConditionNumber() const {
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(V_);
  const auto& s = svd.singularValues();
  if (s.size() == 0 || s(s.size() - 1) == 0.0) {
    return std::numeric_limits<double>::infinity();
  }
  return s(0) / s(s.size() - 1);
}

}  // namespace dgsem
