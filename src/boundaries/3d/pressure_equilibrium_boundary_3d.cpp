#include "dgsem/boundaries/3d/pressure_equilibrium_boundary_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {
using Equation=PressureEquilibriumMulticomponentEulerEquation3D;
const Equation& requireEquation(const HyperbolicEquation3D& generic) {
  const auto* eq=dynamic_cast<const Equation*>(&generic);
  if(!eq) throw std::invalid_argument("Pressure-equilibrium boundary requires PressureEquilibriumMulticomponentEulerEquation3D.");
  return *eq;
}
void valid(const Equation& eq,const Eigen::VectorXd& u) {
  if(!eq.isAdmissible(u,0,std::numeric_limits<double>::min(),std::numeric_limits<double>::min()))
    throw std::invalid_argument("Pressure-equilibrium boundary state is inadmissible.");
}
}  // namespace
PressureEquilibriumFixedStateBoundary3D::PressureEquilibriumFixedStateBoundary3D(Eigen::VectorXd state):state_(std::move(state)) {
  if(state_.size()<6 || !state_.allFinite()) throw std::invalid_argument("Invalid fixed pressure-equilibrium boundary state.");
}
void PressureEquilibriumFixedStateBoundary3D::validateForEquation(const HyperbolicEquation3D& generic) const { valid(requireEquation(generic),state_); }
Eigen::VectorXd PressureEquilibriumFixedStateBoundary3D::exteriorState(const HyperbolicEquation3D& eq,
    const HyperbolicFaceGeometry3D&,const Eigen::VectorXd&,double time) const {
  validateForEquation(eq);if(!std::isfinite(time)) throw std::invalid_argument("Nonfinite boundary time.");return state_;
}
PressureEquilibriumAnalyticBoundary3D::PressureEquilibriumAnalyticBoundary3D(PressureEquilibriumStateFunction3D function):function_(std::move(function)) {
  if(!function_) throw std::invalid_argument("Empty analytic pressure-equilibrium boundary.");
}
void PressureEquilibriumAnalyticBoundary3D::validateForEquation(const HyperbolicEquation3D& eq) const { requireEquation(eq); }
Eigen::VectorXd PressureEquilibriumAnalyticBoundary3D::exteriorState(const HyperbolicEquation3D& generic,
    const HyperbolicFaceGeometry3D& face,const Eigen::VectorXd&,double time) const {
  const auto& eq=requireEquation(generic);
  if(!std::isfinite(time) || !face.coordinate.allFinite()) throw std::invalid_argument("Invalid analytic boundary coordinate/time.");
  auto state=function_(face.coordinate,time);valid(eq,state);return state;
}
void PressureEquilibriumExtrapolateBoundary3D::validateForEquation(const HyperbolicEquation3D& eq) const { requireEquation(eq); }
Eigen::VectorXd PressureEquilibriumExtrapolateBoundary3D::exteriorState(const HyperbolicEquation3D& generic,
    const HyperbolicFaceGeometry3D&,const Eigen::VectorXd& interior,double time) const {
  valid(requireEquation(generic),interior);
  if(!std::isfinite(time)) throw std::invalid_argument("Nonfinite boundary time.");return interior;
}
void PressureEquilibriumSlipWallBoundary3D::validateForEquation(const HyperbolicEquation3D& eq) const { requireEquation(eq); }
Eigen::VectorXd PressureEquilibriumSlipWallBoundary3D::exteriorState(const HyperbolicEquation3D& generic,
    const HyperbolicFaceGeometry3D& face,const Eigen::VectorXd& interior,double time) const {
  valid(requireEquation(generic),interior);
  if(!std::isfinite(time) || !face.outwardNormal.allFinite() || std::abs(face.outwardNormal.norm()-1)>2e-11)
    throw std::invalid_argument("Pressure-equilibrium wall requires a finite unit normal/time.");
  Eigen::VectorXd exterior=interior;
  exterior.head<3>()-=2*interior.head<3>().dot(face.outwardNormal)*face.outwardNormal;
  return exterior;
}
}  // namespace dgsem
