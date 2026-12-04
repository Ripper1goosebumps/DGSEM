#pragma once

#include "dgsem/boundaries/3d/euler_boundary_3d.hpp"
#include "dgsem/boundaries/3d/parabolic_boundary_3d.hpp"

namespace dgsem {

using EulerPrimitiveBoundaryFunction3D =
    std::function<EulerPrimitiveState3D(const Eigen::Vector3d&, double)>;
using ScalarOpenBoundaryFunction3D =
    std::function<double(const Eigen::Vector3d&, double)>;
using DirectionOpenBoundaryFunction3D =
    std::function<Eigen::Vector3d(const Eigen::Vector3d&, double)>;

enum class ViscousOpenBoundaryTreatment3D {
  // Trixi-style do-nothing: W*=W_inner and Fv*=Fv_inner.n.
  kExtrapolate,
  // Remove normal derivatives of velocity and temperature in the flux only.
  // Tangential derivatives (and hence cross shear) are retained.
  kZeroNormalGradient,
};

// A matched pair must be registered on BOTH parts of the NS operator.
// Only the current constant-mu, primitive-gradient, R=1 model is supported.
struct NavierStokesOpenBoundaryPair3D {
  std::shared_ptr<HyperbolicBoundaryCondition3D> hyperbolic;
  std::shared_ptr<ParabolicBoundaryCondition3D> parabolic;
  void registerBoundary(const std::string& name,
      HyperbolicBoundaryRegistry3D& hyperbolicRegistry,
      ParabolicBoundaryRegistry3D& parabolicRegistry) const;
};

// Inlet/farfield viscous traces use the SAME characteristic boundary state
// as the Euler part, not independent density/pressure/temperature constraints.
// Dirichlet gradient traces are actual W*, not reflected ghost states.
// Divergence returns the inner constitutive flux, as in Trixi's NS Dirichlet BC.
NavierStokesOpenBoundaryPair3D makeSupersonicInflowNavierStokesBoundary3D(
    EulerPrimitiveBoundaryFunction3D state);
NavierStokesOpenBoundaryPair3D makeSupersonicInflowNavierStokesBoundary3D(
    EulerPrimitiveState3D state);
NavierStokesOpenBoundaryPair3D makeSupersonicOutflowNavierStokesBoundary3D(
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
NavierStokesOpenBoundaryPair3D makeSubsonicInflowNavierStokesBoundary3D(
    EulerPrimitiveBoundaryFunction3D reference);
NavierStokesOpenBoundaryPair3D makeSubsonicInflowNavierStokesBoundary3D(
    EulerPrimitiveState3D reference);

// Subsonic outflow imposes static pressure; locally supersonic outflow ignores
// that pressure. Backflow uses an inward/tangential characteristic reference.
// Roundoff-scale velocities at stagnation corners are tolerated. Without an
// explicit backflow reference, finite reversal is rejected.
NavierStokesOpenBoundaryPair3D makePressureOutflowNavierStokesBoundary3D(
    ScalarOpenBoundaryFunction3D pressure,
    EulerPrimitiveBoundaryFunction3D backflowReference={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
NavierStokesOpenBoundaryPair3D makePressureOutflowNavierStokesBoundary3D(
    double pressure, EulerPrimitiveBoundaryFunction3D backflowReference={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
NavierStokesOpenBoundaryPair3D makeCharacteristicFarfieldNavierStokesBoundary3D(
    EulerPrimitiveBoundaryFunction3D reference,
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
NavierStokesOpenBoundaryPair3D makeCharacteristicFarfieldNavierStokesBoundary3D(
    EulerPrimitiveState3D reference,
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
NavierStokesOpenBoundaryPair3D makeTotalConditionInflowNavierStokesBoundary3D(
    ScalarOpenBoundaryFunction3D totalPressure,
    ScalarOpenBoundaryFunction3D totalTemperature,
    DirectionOpenBoundaryFunction3D direction);
NavierStokesOpenBoundaryPair3D makeTotalConditionInflowNavierStokesBoundary3D(
    double totalPressure,double totalTemperature,Eigen::Vector3d direction);

// Full prescribed state, intended for analytic boundary verification or an
// explicitly prescribed inflow, NOT a generic subsonic open-boundary recipe.
NavierStokesOpenBoundaryPair3D makeDirichletNavierStokesBoundary3D(
    EulerPrimitiveBoundaryFunction3D state);
NavierStokesOpenBoundaryPair3D makeDirichletNavierStokesBoundary3D(
    EulerPrimitiveState3D state);

}  // namespace dgsem
