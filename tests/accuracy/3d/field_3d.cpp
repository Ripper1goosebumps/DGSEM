#include "tests/common/test_utils_3d.hpp"

#include "dgsem/field_3d.hpp"

#include <stdexcept>

namespace {

template <typename Exception, typename Function>
bool throws(Function&& function) {
  try {
    function();
  } catch (const Exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  using dgsem::test::require;
  using dgsem::test::requireNear;

  require(throws<std::invalid_argument>([] { dgsem::Field3D(0, 8, 1); }),
          "Field3D should reject zero variables.");
  require(throws<std::invalid_argument>([] { dgsem::Field3D(1, 0, 1); }),
          "Field3D should reject zero nodes per element.");
  require(throws<std::invalid_argument>([] { dgsem::Field3D(1, 8, 0); }),
          "Field3D should reject zero elements.");

  dgsem::Field3D lhs(5, 27, 4);
  dgsem::Field3D rhs(5, 27, 4);
  require(lhs.numVars() == 5 && lhs.numNodesPerElement() == 27 &&
              lhs.numElements() == 4 && !lhs.empty(),
          "Field3D shape metadata mismatch.");

  for (int var = 0; var < lhs.numVars(); ++var) {
    require(lhs.var(var).rows() == 27 && lhs.var(var).cols() == 4,
            "Field3D variable-matrix shape mismatch.");
    requireNear(lhs.var(var).norm(), 0.0, 0.0,
                "Field3D constructor should zero initialize storage.");
    lhs.var(var).setConstant(static_cast<double>(var + 1));
    rhs.var(var).setConstant(0.25 * static_cast<double>(var + 1));
  }

  const dgsem::Field3D sum = lhs + rhs;
  const dgsem::Field3D difference = lhs - rhs;
  const dgsem::Field3D scaledLeft = 2.0 * lhs;
  const dgsem::Field3D scaledRight = lhs * 3.0;
  for (int var = 0; var < lhs.numVars(); ++var) {
    const double value = static_cast<double>(var + 1);
    requireNear(sum.var(var)(3, 2), 1.25 * value, 0.0,
                "Field3D addition mismatch.");
    requireNear(difference.var(var)(3, 2), 0.75 * value, 0.0,
                "Field3D subtraction mismatch.");
    requireNear(scaledLeft.var(var)(3, 2), 2.0 * value, 0.0,
                "Left Field3D scalar multiplication mismatch.");
    requireNear(scaledRight.var(var)(3, 2), 3.0 * value, 0.0,
                "Right Field3D scalar multiplication mismatch.");
  }

  lhs += rhs;
  lhs -= rhs;
  for (int var = 0; var < lhs.numVars(); ++var) {
    requireNear(lhs.var(var)(0, 0), static_cast<double>(var + 1), 0.0,
                "Field3D compound arithmetic mismatch.");
  }
  lhs.setZero();
  for (int var = 0; var < lhs.numVars(); ++var) {
    requireNear(lhs.var(var).norm(), 0.0, 0.0,
                "Field3D setZero mismatch.");
  }

  require(throws<std::out_of_range>([&] { lhs.var(-1); }),
          "Field3D should reject negative variable indices.");
  require(throws<std::out_of_range>([&] { lhs.var(lhs.numVars()); }),
          "Field3D should reject out-of-range variable indices.");
  require(throws<std::invalid_argument>([&] {
            const dgsem::Field3D incompatible(5, 27, 3);
            (void)(lhs + incompatible);
          }),
          "Field3D arithmetic should reject incompatible shapes.");

  const dgsem::Field3D empty;
  require(dgsem::Field3D::zerosLike(empty).empty(),
          "zerosLike should preserve an empty Field3D.");
  return 0;
}
