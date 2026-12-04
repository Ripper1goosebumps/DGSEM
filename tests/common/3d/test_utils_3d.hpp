#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem::test {

inline void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

inline void requireNear(double value, double expected, double tolerance,
                        const char* message) {
  if (std::abs(value - expected) > tolerance) {
    throw std::runtime_error(message);
  }
}

}  // namespace dgsem::test
