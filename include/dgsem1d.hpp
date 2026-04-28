#pragma once

#include "dgsem/core/1d/field_1d.hpp"
#include "dgsem/core/1d/mesh_1d.hpp"
#include "dgsem/core/1d/reference_element_1d.hpp"

#include "dgsem/equations/1d/equation_1d.hpp"
#include "dgsem/equations/1d/euler_1d.hpp"

#include "dgsem/boundaries/1d/euler_boundary_1d.hpp"
#include "dgsem/boundaries/1d/hyperbolic_boundary_1d.hpp"
#include "dgsem/fluxes/1d/hyperbolic_numerical_flux_1d.hpp"
#include "dgsem/limiters/1d/hyperbolic_limiters_1d.hpp"

#include "dgsem/operators/1d/solver_1d.hpp"
#include "dgsem/operators/1d/spatial_operator_1d.hpp"
#include "dgsem/time/1d/time_integrator_1d.hpp"
