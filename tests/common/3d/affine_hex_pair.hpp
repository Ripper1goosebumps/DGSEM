#pragma once

#include "dgsem3d.hpp"
#include <array>
#include <map>
#include <tuple>

namespace dgsem::test {

inline std::shared_ptr<UnstructuredHexMesh3D> makeAffineHexPairTest(const OrthonormalLegendre3D& reference,
                                                  int swap, int flipU, int flipV) {
  std::vector<MeshPoint3D> points;
  std::map<std::tuple<int,int,int>, int> ids;
  std::vector<HexElementNodes3D> cells;
  const std::array<std::array<int,3>,8> corners{{{{0,0,0}},{{1,0,0}},{{1,1,0}},{{0,1,0}},
                                                {{0,0,1}},{{1,0,1}},{{1,1,1}},{{0,1,1}}}};
  const int sy = flipU ? -1 : 1, sz = flipV ? -1 : 1;
  const int sx = sy * sz * (swap ? -1 : 1);
  for (int e = 0; e < 2; ++e) {
    HexElementNodes3D cell;
    for (int c = 0; c < 8; ++c) {
      const auto& l = corners[c];
      int x = l[0], y = l[1], z = l[2];
      if (e == 1) {
        x = 1 + (sx*(2*l[0]-1)+1)/2;
        y = (sy*(2*l[swap ? 2 : 1]-1)+1)/2;
        z = (sz*(2*l[swap ? 1 : 2]-1)+1)/2;
      }
      const auto key = std::make_tuple(x,y,z);
      if (!ids.count(key)) {
        ids[key] = static_cast<int>(points.size());
        points.push_back({static_cast<double>(x),static_cast<double>(y),static_cast<double>(z)});
      }
      cell[c] = ids.at(key);
    }
    cells.push_back(cell);
  }
  std::vector<HexBoundaryFace3D> boundaries;
  for (const auto& cell : cells) for (int f = 0; f < 6; ++f) {
    const auto face = hexLocalFaceCornerNodes3D(cell, f);
    bool internal = true;
    for (int id : face) internal = internal && points[id].x == 1;
    if (!internal) boundaries.push_back({face, "outer"});
  }
  return std::make_shared<UnstructuredHexMesh3D>(points, cells, boundaries, reference);
}

}  // namespace dgsem::test

