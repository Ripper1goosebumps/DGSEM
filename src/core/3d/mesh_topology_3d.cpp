#include "dgsem/core/3d/mesh_topology_3d.hpp"

#include <stdexcept>

namespace dgsem {

std::pair<int, int> FacePermutation3D::matchedSecondaryCoordinates(
    int primaryU, int primaryV, int numNodes1D) const {
  if (numNodes1D < 1) {
    throw std::invalid_argument("Face permutation requires numNodes1D >= 1.");
  }
  if (primaryU < 0 || primaryU >= numNodes1D || primaryV < 0 ||
      primaryV >= numNodes1D) {
    throw std::out_of_range("Primary face-node coordinate out of range.");
  }

  int secondaryU = swapUV ? primaryV : primaryU;
  int secondaryV = swapUV ? primaryU : primaryV;
  if (flipU) {
    secondaryU = numNodes1D - 1 - secondaryU;
  }
  if (flipV) {
    secondaryV = numNodes1D - 1 - secondaryV;
  }
  return {secondaryU, secondaryV};
}

int FacePermutation3D::matchedSecondaryNode(int primaryU, int primaryV,
                                             int numNodes1D) const {
  const auto [secondaryU, secondaryV] =
      matchedSecondaryCoordinates(primaryU, primaryV, numNodes1D);
  return secondaryU + numNodes1D * secondaryV;
}

}  // namespace dgsem
