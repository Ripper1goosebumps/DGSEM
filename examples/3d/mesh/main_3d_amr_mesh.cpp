#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"
#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/io/3d/adaptive_mesh_vtu_output_3d.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
double exact(double x, double y, double z) {
  return 1 + .1 * x + .2 * y - .05 * z + .03 * x * y * z + .04 * x * y;
}
double integral(const dgsem::AdaptiveField3D& u,
                const dgsem::AdaptiveLeafGeometry3D& g,
                const dgsem::OrthonormalLegendre3D& ref) {
  double sum = 0;
  for (int e = 0; e < u.numElements(); ++e)
    sum += (ref.weights().array() * g.elements().jacobian.col(e).array() *
            u.var(0).col(e).array())
               .sum();
  return sum;
}
} // namespace
int main(int argc, char** argv) {
  try {
    int degree = 3, base = 2, maximum = 3;
    bool periodic = false;
    std::filesystem::path output = "amr_mesh_3d";
    for (int a = 1; a < argc; ++a) {
      const std::string arg = argv[a];
      if (arg == "--help") {
        std::cout << "Native 3D AMR grid/transfer example (serial; no PDE "
                     "evolution)\n"
                  << "--degree=3 --base-level=2 --max-level=3 --periodic=0 "
                     "--output=amr_mesh_3d\n";
        return 0;
      }
      const auto split = arg.find('=');
      if (split == std::string::npos)
        throw std::invalid_argument("Expected --key=value.");
      const auto key = arg.substr(0, split), value = arg.substr(split + 1);
      if (key == "--output") {
        output = value;
        continue;
      }
      std::size_t consumed = 0;
      const int number = std::stoi(value, &consumed);
      if (consumed != value.size())
        throw std::invalid_argument("Invalid integer option.");
      if (key == "--degree")
        degree = number;
      else if (key == "--base-level")
        base = number;
      else if (key == "--max-level")
        maximum = number;
      else if (key == "--periodic" && (number == 0 || number == 1))
        periodic = number != 0;
      else
        throw std::invalid_argument("Unknown or invalid AMR mesh option: " +
                                    key);
    }
    if (degree < 1 || degree > 8 || base < 0 || maximum < base || maximum > 5 ||
        output.empty())
      throw std::invalid_argument(
          "Mesh demo requires degree 1..8 and 0 <= base <= max <= 5.");
    using namespace dgsem;
    const OrthonormalLegendre3D ref(degree);
    const CartesianHexMesh3D roots(-1, 1, -1, 1, -1, 1, 1, 1, 1, ref,
                                   {periodic, periodic, periodic});
    const OctForestConnectivityBuilder3D builder(roots.topology());
    const DGSEMAMRTransfer3D transfer(ref);
    OctForest3D forest(1);
    forest.refineUniformly(base);
    auto geometry = buildAdaptiveLeafGeometry3D(roots, forest, ref);
    AdaptiveField3D u(1, ref.numNodes(), forest);
    for (int e = 0; e < u.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q)
        u.var(0)(q, e) =
            exact(geometry.elements().x(q, e), geometry.elements().y(q, e),
                  geometry.elements().z(q, e));
    const double initial = integral(u, geometry, ref);
    std::uint64_t revision = 0;
    auto report = [&](const char* phase) {
      const auto connectivity = builder.build(forest);
      double volume = 0, error = 0;
      for (int e = 0; e < u.numElements(); ++e) {
        volume += (ref.weights().array() *
                   geometry.elements().jacobian.col(e).array())
                      .sum();
        for (int q = 0; q < ref.numNodes(); ++q)
          error = std::max(error, std::abs(u.var(0)(q, e) -
                                           exact(geometry.elements().x(q, e),
                                                 geometry.elements().y(q, e),
                                                 geometry.elements().z(q, e))));
      }
      const auto path = output / (std::string(phase) + ".vtu");
      writeAdaptiveMeshVtu3D(path, geometry, ref, &u, 0, revision);
      std::cout << "Phase " << phase << ": degree = " << degree
                << ", leaf_elements = " << forest.numLeaves() << ", levels = ["
                << forest.minimumLeafLevel() << ", "
                << forest.maximumLeafLevel() << "]"
                << ", dofs = "
                << static_cast<std::uint64_t>(u.numElements()) * ref.numNodes()
                << ", interfaces = " << connectivity.interfaces.size()
                << ", boundaries = " << connectivity.boundaryFaces.size()
                << ", mortars = " << connectivity.mortars.size()
                << ", mesh_revision = " << revision << ", volume = " << volume
                << ", integral_change = "
                << integral(u, geometry, ref) - initial
                << ", polynomial_linf_error = " << error << "\nVTU: " << path
                << '\n';
    };
    std::cout << std::setprecision(12)
              << "DGSEM 3D native octree AMR foundation example\n"
              << "Execution: serial grid adaptation and conservative transfer\n"
              << "Domain: [-1, 1]^3; boundary: "
              << (periodic ? "periodic" : "physical") << "\n"
              << "Degree: " << degree << "; base level: " << base
              << "; maximum level: " << maximum << '\n';
    report("initial");
    std::vector<CellId3D> parents;
    for (int level = base; level < maximum; ++level) {
      std::vector<CellId3D> requests;
      for (const auto& id : forest.leafCells())
        if (id.level() < maximum) {
          const auto loc = logicalLocation3D(id);
          const double h = std::ldexp(2.0, -id.level());
          const Eigen::Vector3d center(-1 + (loc.x + .5) * h,
                                       -1 + (loc.y + .5) * h,
                                       -1 + (loc.z + .5) * h);
          if (std::abs(center.norm() - .6) < .12 + .5 * h)
            requests.push_back(id);
        }
      if (requests.empty())
        break;
      auto next = forest;
      const auto result = builder.refineBalanced(next, requests, maximum);
      auto nextGeometry = buildAdaptiveLeafGeometry3D(roots, next, ref);
      auto nextU =
          transfer.transferConservative(u, geometry, next, nextGeometry);
      parents.insert(parents.end(), result.requestedRefinedParents.begin(),
                     result.requestedRefinedParents.end());
      parents.insert(parents.end(), result.balanceRefinedParents.begin(),
                     result.balanceRefinedParents.end());
      forest = std::move(next);
      geometry = std::move(nextGeometry);
      u = std::move(nextU);
      ++revision;
    }
    report("refined");
    auto next = forest;
    builder.coarsenBalanced(next, parents, base);
    auto nextGeometry = buildAdaptiveLeafGeometry3D(roots, next, ref);
    auto nextU = transfer.transferConservative(u, geometry, next, nextGeometry);
    forest = std::move(next);
    geometry = std::move(nextGeometry);
    u = std::move(nextU);
    ++revision;
    report("coarsened");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
