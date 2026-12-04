#pragma once

#include "dgsem/boundaries/3d/navier_stokes_open_boundary_3d.hpp"
#include "dgsem/boundaries/3d/pressure_equilibrium_boundary_3d.hpp"
#include "dgsem/equations/3d/pressure_equilibrium_multicomponent_euler_3d.hpp"

namespace dgsem {

// Callbacks return FULL Q, including independent theta, at each RK stage.
// The pair registers both hyperbolic and BR1 boundary objects. It supports
// any number of components, including exactly absent components.
using PressureEquilibriumOpenBoundaryPair3D = NavierStokesOpenBoundaryPair3D;

// Acoustic characteristic speed of the theta-extended PDE:
// Dp/Dt + (1 + 1/theta)*p*div(u) = 0. At caloric closure this equals
// equation.soundSpeed(). The latter's legacy gamma_mix wave-speed estimate
// is deliberately unchanged, even for states with a closure mismatch.
double pressureEquilibriumBoundaryAcousticSpeed3D(
    const PressureEquilibriumMulticomponentEulerEquation3D& equation,
    const Eigen::VectorXd& state);

PressureEquilibriumOpenBoundaryPair3D makeSupersonicInflowPressureEquilibriumNSBoundary3D(
    PressureEquilibriumStateFunction3D state);
PressureEquilibriumOpenBoundaryPair3D makeSupersonicInflowPressureEquilibriumNSBoundary3D(
    Eigen::VectorXd state);
PressureEquilibriumOpenBoundaryPair3D makeSupersonicOutflowPressureEquilibriumNSBoundary3D(
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
PressureEquilibriumOpenBoundaryPair3D makeSubsonicInflowPressureEquilibriumNSBoundary3D(
    PressureEquilibriumStateFunction3D reference);
PressureEquilibriumOpenBoundaryPair3D makeSubsonicInflowPressureEquilibriumNSBoundary3D(
    Eigen::VectorXd reference);

// Local isentropic acoustic matching, with composition, theta, entropy and
// tangential velocity selected by the resulting contact direction. This is
// an approximate characteristic boundary, not an exact nonreflecting BC.
PressureEquilibriumOpenBoundaryPair3D makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(
    PressureEquilibriumStateFunction3D reference,
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
PressureEquilibriumOpenBoundaryPair3D makeCharacteristicFarfieldPressureEquilibriumNSBoundary3D(
    Eigen::VectorXd reference,
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);

// Static pressure is imposed only for subsonic outflow. Finite reversal
// requires an explicit inward/tangential reference; its characteristic state
// replaces the outlet constraint. Supersonic outflow ignores both callbacks.
PressureEquilibriumOpenBoundaryPair3D makePressureOutflowPressureEquilibriumNSBoundary3D(
    ScalarOpenBoundaryFunction3D pressure,
    PressureEquilibriumStateFunction3D backflowReference={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);
PressureEquilibriumOpenBoundaryPair3D makePressureOutflowPressureEquilibriumNSBoundary3D(
    double pressure, PressureEquilibriumStateFunction3D backflowReference={},
    ViscousOpenBoundaryTreatment3D treatment=ViscousOpenBoundaryTreatment3D::kExtrapolate);

// Analytic verification / explicitly prescribed inflow, not a generic
// subsonic open boundary. Both parts receive the same full prescribed Q.
PressureEquilibriumOpenBoundaryPair3D makeDirichletPressureEquilibriumNSBoundary3D(
    PressureEquilibriumStateFunction3D state);
PressureEquilibriumOpenBoundaryPair3D makeDirichletPressureEquilibriumNSBoundary3D(
    Eigen::VectorXd state);

}  // namespace dgsem
