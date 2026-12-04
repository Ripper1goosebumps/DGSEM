#include "dgsem/core/3d/amr/dgsem_amr_transfer_3d.hpp"
#include "dgsem/core/3d/amr/distributed_adaptive_mesh_storage_3d.hpp"
#include "dgsem/core/3d/amr/oct_forest_connectivity_3d.hpp"
#include "dgsem/core/3d/hexa/cartesian_hex_mesh_3d.hpp"
#include "dgsem/core/3d/hexa/curvilinear_hex_mesh_3d.hpp"
#include "dgsem/core/3d/hexa/unstructured_hex_mesh_3d.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>

namespace {
using namespace dgsem;
void check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
void near(double a, double b, double tolerance, const char* message) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tolerance)
    throw std::runtime_error(std::string(message) + ": " + std::to_string(a) +
                             " vs " + std::to_string(b));
}
template <class Exception = std::exception, class F>
void rejects(F&& f, const char* message) {
  bool caught = false;
  try {
    f();
  } catch (const Exception&) {
    caught = true;
  }
  check(caught, message);
}
double integrate(const AdaptiveField3D& u, const AdaptiveLeafGeometry3D& g,
                 const OrthonormalLegendre3D& ref, int v) {
  double total = 0;
  for (int e = 0; e < u.numElements(); ++e)
    total += (ref.weights().array() * g.elements().jacobian.col(e).array() *
              u.var(v).col(e).array())
                 .sum();
  return total;
}
void testIdsAndForest() {
  const auto root = CellId3D::root(0);
  for (int c = 0; c < 8; ++c) {
    const auto id = root.child(static_cast<OctChild3D>(c));
    const auto loc = logicalLocation3D(id);
    check(loc.x == static_cast<unsigned>(c & 1) &&
              loc.y == static_cast<unsigned>((c >> 1) & 1) &&
              loc.z == static_cast<unsigned>((c >> 2) & 1),
          "Morton xyz convention");
    check(id.parent().value() == root && root.isAncestorOf(id),
          "Morton parent/ancestor");
  }
  rejects<std::invalid_argument>(
      [] { CellId3D(0, std::uint64_t{1} << 63, 21); },
      "Unused Morton bit must be rejected");
  auto deepest = root;
  for (int l = 0; l < 21; ++l)
    deepest = deepest.child(OctChild3D::kFrontUpperRight);
  const auto loc = logicalLocation3D(deepest);
  check(loc.x == (1U << 21) - 1 && loc.y == loc.x && loc.z == loc.x,
        "Maximum level coordinates");
  rejects<std::overflow_error>(
      [&] { deepest.child(OctChild3D::kBackLowerLeft); }, "Morton overflow");
  check(mortonEnd3D(deepest) == MortonBoundary3D{1, 0},
        "Morton end normalization");
  OctForest3D forest(2);
  forest.refineUnbalanced(root);
  check(forest.numLeaves() == 9, "Eight-child leaf count");
  const auto before = forest.leafCells();
  rejects(
      [&] {
        forest.refineUnbalanced(std::vector<CellId3D>{
            root.child(OctChild3D::kBackLowerLeft), CellId3D::root(3)});
      },
      "Invalid batch refinement");
  check(forest.leafCells() == before, "Failed batch mutated forest");
  forest.coarsenUnbalanced(root);
  check(forest.numLeaves() == 2, "Eight-child coarsening");
  forest.refineUniformly(2);
  check(forest.numLeaves() == 128, "Uniform octree coverage");
  AdaptiveLeafLayout3D(forest).validateCompletePartition();
  rejects<std::invalid_argument>(
      [&] {
        AdaptiveLeafLayout3D(1, {root, root.child(OctChild3D::kBackLowerLeft)});
      },
      "Overlapping leaves");
  const AdaptiveLeafLayout3D partial(1,
                                     {root.child(OctChild3D::kBackLowerLeft)});
  rejects<std::invalid_argument>([&] { partial.validateCompletePartition(); },
                                 "Partial set is not a serial partition");
}
void testBalanceAndGeometry() {
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D roots(0, 2, 0, 1, 0, 1, 2, 1, 1, ref);
  const OctForestConnectivityBuilder3D builder(roots.topology());
  const auto left = CellId3D::root(0), right = CellId3D::root(1);
  OctForest3D forest(2);
  forest.refineUnbalanced(left);
  const auto boundaryChild = left.child(OctChild3D::kBackLowerRight);
  forest.refineUnbalanced(boundaryChild);
  check(!builder.isTwoToOneBalanced(forest),
        "Unbalanced root interface missed");
  rejects<std::invalid_argument>([&] { builder.build(forest); },
                                 "Unbalanced mortar accepted");
  const auto added = builder.enforceTwoToOneBalance(forest, 2);
  check(added.size() == 1 && added[0] == right,
        "Balance did not refine root neighbor");
  const auto topology = builder.build(forest);
  check(topology.numCoveredLeafFaces() == 6 * forest.numLeaves() &&
            !topology.mortars.empty(),
        "Adaptive face coverage");
  const auto snapshot = forest.leafCells();
  const auto deepest = boundaryChild.child(OctChild3D::kBackLowerLeft);
  rejects([&] { builder.refineBalanced(forest, deepest, 2); },
          "Maximum level refinement accepted");
  check(snapshot == forest.leafCells(),
        "Failed balanced refinement mutated forest");
  const auto skipped = builder.coarsenBalanced(forest, {right});
  check(skipped.skippedParents.size() == 1 && snapshot == forest.leafCells(),
        "Unbalanced coarsening not vetoed");
  auto geometry = buildAdaptiveLeafGeometry3D(roots, forest, ref);
  double volume = 0;
  for (int e = 0; e < geometry.layout().numElements(); ++e) {
    volume +=
        (ref.weights().array() * geometry.elements().jacobian.col(e).array())
            .sum();
    const auto& id = geometry.layout().cell(e);
    const double h = std::ldexp(1.0, -id.level());
    near(geometry.elements().jacobian(0, e), h * h * h / 8, 2e-15,
         "Leaf Jacobian");
    for (int f = 0; f < 6; ++f) {
      const auto face = geometry.faceGeometry(id, f, ref.numFaceNodes());
      const double component =
          f / 2 == 0 ? face.nx(0) : (f / 2 == 1 ? face.ny(0) : face.nz(0));
      near(component, f % 2 ? 1 : -1, 2e-15, "Outward face normal");
      near(face.sJ(0), h * h / 4, 2e-15, "Leaf face Jacobian");
    }
  }
  near(volume, 2, 5e-14, "Physical volume coverage");
  const auto result =
      builder.coarsenBalanced(forest, {right, left, boundaryChild});
  check(result.skippedParents.empty() && forest.numLeaves() == 2,
        "Deepest-first balanced coarsening");
  const CartesianHexMesh3D periodic(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                    {true, true, true});
  const OctForestConnectivityBuilder3D periodicBuilder(periodic.topology());
  OctForest3D periodicForest(1);
  check(periodicBuilder.build(periodicForest).interfaces.size() == 3,
        "Self-periodic root faces");
  periodicForest.refineUniformly(1);
  periodicBuilder.refineBalanced(
      periodicForest, CellId3D::root(0).child(OctChild3D::kBackLowerLeft), 2);
  const auto periodicFaces = periodicBuilder.build(periodicForest);
  check(periodicFaces.boundaryFaces.empty() &&
            periodicFaces.numCoveredLeafFaces() ==
                6 * periodicForest.numLeaves(),
        "Periodic mortar coverage");
  bool periodicMortar = false;
  for (const auto& m : periodicFaces.mortars)
    periodicMortar |= m.periodic;
  check(periodicMortar, "Periodic coarse/fine mortar missing");
  const CurvilinearHexMesh3D curved(
      1, 1, 1, ref, [](double r, double s, double t) {
        return Eigen::Vector3d(r + .03 * (1 - r * r) * (1 - s * s), s, t);
      });
  rejects<std::invalid_argument>(
      [&] { buildAdaptiveLeafGeometry3D(curved, OctForest3D(1), ref); },
      "Curved nodal root silently flattened");
}
void checkMortarGeometry(const AdaptiveMortar3D& m,
                         const AdaptiveLeafGeometry3D& geometry,
                         const OrthonormalLegendre3D& ref) {
  const auto coarse = geometry.faceGeometry(m.coarse.cell, m.coarse.localFace,
                                            ref.numFaceNodes());
  const int last = ref.numNodes1D() - 1;
  auto point = [&](const FaceGeometry3D& f, int q) {
    return Eigen::Vector3d(f.x(q), f.y(q), f.z(q));
  };
  const Eigen::Vector3d p = point(coarse, 0),
                        du = point(coarse, ref.faceLocalNodeIndex(last, 0)) - p,
                        dv = point(coarse, ref.faceLocalNodeIndex(0, last)) - p;
  for (int c = 0; c < 4; ++c) {
    const auto fine = geometry.faceGeometry(
        m.fineFaces[c].cell, m.fineFaces[c].localFace, ref.numFaceNodes());
    near(4 * fine.sJ(0), coarse.sJ(0), 2e-13, "Mortar face area ratio");
    near((Eigen::Vector3d(coarse.nx(0), coarse.ny(0), coarse.nz(0)) +
          Eigen::Vector3d(fine.nx(0), fine.ny(0), fine.nz(0)))
             .norm(),
         0, 2e-13, "Mortar opposing normals");
    for (int v = 0; v <= last; ++v)
      for (int u = 0; u <= last; ++u) {
        const auto uv = m.finePermutations[c].matchedSecondaryCoordinates(
            u, v, ref.numNodes1D());
        const double a = ((c & 1) + .5 * (ref.nodes1D()(u) + 1)) * .5;
        const double b = (((c >> 1) & 1) + .5 * (ref.nodes1D()(v) + 1)) * .5;
        const Eigen::Vector3d expected =
            p + a * du + b * dv + m.coarseToFineTranslation;
        near((point(fine, ref.faceLocalNodeIndex(uv.first, uv.second)) -
              expected)
                 .norm(),
             0, 4e-13, "Mortar quadrant/node orientation");
      }
  }
}
void testFaceOrientations() {
  const OrthonormalLegendre3D ref(3);
  const int bits[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
                          {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  for (int swap = 0; swap < 2; ++swap)
    for (int fu = 0; fu < 2; ++fu)
      for (int fv = 0; fv < 2; ++fv) {
        const FacePermutation3D permutation{swap != 0, fu != 0, fv != 0};
        const FacePermutation3D inverse =
            swap ? FacePermutation3D{true, fv != 0, fu != 0} : permutation;
        const int determinant = (swap ? -1 : 1) * (fu ? -1 : 1) * (fv ? -1 : 1);
        std::vector<MeshPoint3D> points;
        std::vector<HexElementNodes3D> elements(2);
        std::map<std::tuple<int, int, int>, int> ids;
        for (int root = 0; root < 2; ++root)
          for (int c = 0; c < 8; ++c) {
            int x = bits[c][0], y = bits[c][1], z = bits[c][2];
            if (root) {
              const auto yz = inverse.matchedSecondaryCoordinates(y, z, 2);
              y = yz.first;
              z = yz.second;
              x = determinant > 0 ? 1 + x : 2 - x;
            }
            const auto key = std::make_tuple(x, y, z);
            auto it = ids.find(key);
            if (it == ids.end()) {
              const int index = static_cast<int>(points.size());
              points.push_back({double(x), double(y), double(z)});
              it = ids.emplace(key, index).first;
            }
            elements[root][c] = it->second;
          }
        std::map<std::array<int, 4>, int> faceCounts;
        for (const auto& element : elements)
          for (int f = 0; f < 6; ++f) {
            auto nodes = hexLocalFaceCornerNodes3D(element, f);
            std::sort(nodes.begin(), nodes.end());
            ++faceCounts[nodes];
          }
        std::vector<HexBoundaryFace3D> boundaries;
        for (const auto& face : faceCounts)
          if (face.second == 1)
            boundaries.push_back({face.first, "wall"});
        const UnstructuredHexMesh3D roots(points, elements, boundaries, ref);
        const OctForestConnectivityBuilder3D builder(roots.topology());
        OctForest3D forest(2);
        forest.refineUnbalanced(CellId3D::root(1));
        auto faces = builder.build(forest);
        check(faces.mortars.size() == 1, "Oriented affine root mortar count");
        checkMortarGeometry(faces.mortars[0],
                            buildAdaptiveLeafGeometry3D(roots, forest, ref),
                            ref);
        // Also exercise inversion when the coarse root is the secondary side.
        OctForest3D opposite(2);
        opposite.refineUnbalanced(CellId3D::root(0));
        checkMortarGeometry(builder.build(opposite).mortars[0],
                            buildAdaptiveLeafGeometry3D(roots, opposite, ref),
                            ref);
      }
  const CartesianHexMesh3D roots(0, 3, 0, 3, 0, 3, 3, 3, 3, ref);
  OctForest3D forest(27);
  forest.refineUnbalanced(CellId3D::root(13));
  const auto geometry = buildAdaptiveLeafGeometry3D(roots, forest, ref);
  const auto faces =
      OctForestConnectivityBuilder3D(roots.topology()).build(forest);
  check(faces.mortars.size() == 6, "All-six-direction mortar coverage");
  for (const auto& m : faces.mortars)
    checkMortarGeometry(m, geometry, ref);

  const CartesianHexMesh3D periodic(0, 1, 0, 1, 0, 1, 1, 1, 1, ref,
                                    {true, true, true});
  OctForest3D periodicForest(1);
  periodicForest.refineUniformly(1);
  const OctForestConnectivityBuilder3D pb(periodic.topology());
  pb.refineBalanced(periodicForest,
                    CellId3D::root(0).child(OctChild3D::kBackLowerLeft), 2);
  const auto pg = buildAdaptiveLeafGeometry3D(periodic, periodicForest, ref);
  for (const auto& m : pb.build(periodicForest).mortars)
    checkMortarGeometry(m, pg, ref);

  const OrthonormalLegendre3D linear(1);
  const CartesianHexMesh3D lowOrderRoot(0, 1, 0, 1, 0, 1, 1, 1, 1, linear);
  const auto localGeometry = buildAdaptiveCellGeometry3D(
      lowOrderRoot, {CellId3D::root(0).child(OctChild3D::kFrontUpperRight)},
      ref);
  near(localGeometry.jacobian(0, 0), 1. / 64, 2e-15,
       "Mixed root/leaf reference orders");
}
void testRepeatedTopologyChanges() {
  const OrthonormalLegendre3D ref(2);
  const CartesianHexMesh3D roots(0, 2, 0, 2, 0, 2, 2, 2, 2, ref,
                                 {true, true, true});
  const OctForestConnectivityBuilder3D builder(roots.topology());
  OctForest3D forest(8);
  std::mt19937 random(527);
  for (int iteration = 0; iteration < 16; ++iteration) {
    std::vector<CellId3D> eligible;
    for (const auto& id : forest.leafCells())
      if (id.level() < 3)
        eligible.push_back(id);
    std::shuffle(eligible.begin(), eligible.end(), random);
    if (eligible.size() > 3)
      eligible.resize(3);
    builder.refineBalanced(forest, eligible, 3);
    std::set<CellId3D> parentSet;
    for (const auto& id : forest.leafCells())
      if (!id.isRoot())
        parentSet.insert(*id.parent());
    std::vector<CellId3D> parents(parentSet.begin(), parentSet.end());
    std::shuffle(parents.begin(), parents.end(), random);
    if (parents.size() > 3)
      parents.resize(3);
    builder.coarsenBalanced(forest, parents);
    const auto faces = builder.build(forest);
    check(faces.boundaryFaces.empty() &&
              faces.numCoveredLeafFaces() == 6 * forest.numLeaves(),
          "Repeated periodic refine/coarsen face coverage");
    double rootVolume = 0;
    for (const auto& id : forest.leafCells())
      rootVolume += std::ldexp(1.0, -3 * id.level());
    near(rootVolume, 8, 1e-13, "Repeated adaptive root coverage");
  }
}
void testTransfer() {
  std::mt19937 generator(98213);
  std::uniform_real_distribution<double> random(-1, 1);
  for (int degree = 1; degree <= 4; ++degree) {
    const OrthonormalLegendre3D ref(degree);
    const DGSEMAMRTransfer3D transfer(ref);
    Eigen::VectorXd parent(ref.numNodes());
    for (int q = 0; q < parent.size(); ++q)
      parent(q) = random(generator);
    std::array<Eigen::VectorXd, 8> children;
    for (int c = 0; c < 8; ++c)
      children[c] = transfer.prolongToChild(parent, static_cast<OctChild3D>(c));
    near((transfer.restrictFromChildren(children) - parent)
             .cwiseAbs()
             .maxCoeff(),
         0, 3e-12, "Tensor polynomial round trip");
    // Independent interpolation evaluation at mapped coordinates.
    for (int c = 0; c < 8; ++c)
      for (int q = 0; q < ref.numNodes(); ++q) {
        const double r = .5 * (ref.rNodes()(q) + ((c & 1) ? 1 : -1));
        const double s = .5 * (ref.sNodes()(q) + ((c & 2) ? 1 : -1));
        const double t = .5 * (ref.tNodes()(q) + ((c & 4) ? 1 : -1));
        // evalBasis is modal: reconstruct via nodal cardinal products instead.
        double expected = 0;
        for (int k = 0; k <= degree; ++k)
          for (int j = 0; j <= degree; ++j)
            for (int i = 0; i <= degree; ++i) {
              double cardinal = 1;
              for (int a = 0; a <= degree; ++a) {
                if (a != i)
                  cardinal *= (r - ref.nodes1D()(a)) /
                              (ref.nodes1D()(i) - ref.nodes1D()(a));
                if (a != j)
                  cardinal *= (s - ref.nodes1D()(a)) /
                              (ref.nodes1D()(j) - ref.nodes1D()(a));
                if (a != k)
                  cardinal *= (t - ref.nodes1D()(a)) /
                              (ref.nodes1D()(k) - ref.nodes1D()(a));
              }
              expected += cardinal * parent(ref.volumeNodeIndex(i, j, k));
            }
        near(children[c](q), expected, 2e-12,
             "Independent child interpolation");
      }
    // Discontinuous arbitrary child data tests restriction conservation.
    double fineIntegral = 0;
    for (auto& child : children) {
      for (int q = 0; q < child.size(); ++q)
        child(q) = random(generator);
      fineIntegral += .125 * ref.weights().dot(child);
    }
    near(ref.weights().dot(transfer.restrictFromChildren(children)),
         fineIntegral, 3e-12, "Eight-child restriction conservation");
  }
  const OrthonormalLegendre3D ref(3);
  const DGSEMAMRTransfer3D transfer(ref);
  const CartesianHexMesh3D roots(-2, 1, -1, 3, 0, 5, 2, 1, 1, ref);
  const OctForestConnectivityBuilder3D builder(roots.topology());
  OctForest3D forest(2);
  forest.refineUniformly(1);
  auto geometry = buildAdaptiveLeafGeometry3D(roots, forest, ref);
  AdaptiveField3D state(7, ref.numNodes(), forest);
  const Eigen::Vector3d velocity(.7, -.2, .3);
  const double pressure = 1.2;
  for (int e = 0; e < state.numElements(); ++e)
    for (int q = 0; q < ref.numNodes(); ++q) {
      const double air = 1 + .02 * geometry.elements().x(q, e),
                   helium = .3 + .01 * geometry.elements().y(q, e);
      const double theta = 2.5 + .02 * geometry.elements().z(q, e),
                   rho = air + helium;
      for (int d = 0; d < 3; ++d)
        state.var(d)(q, e) = rho * velocity(d);
      state.var(3)(q, e) = pressure * theta + .5 * rho * velocity.squaredNorm();
      state.var(4)(q, e) = air;
      state.var(5)(q, e) = helium;
      state.var(6)(q, e) = theta;
    }
  std::array<double, 7> initial;
  for (int v = 0; v < 7; ++v)
    initial[v] = integrate(state, geometry, ref, v);
  const auto baseline = forest;
  for (int cycle = 0; cycle < 4; ++cycle) {
    auto next = forest;
    const auto parent = forest.leafCells().at(3);
    builder.refineBalanced(next, parent, 3);
    auto nextGeometry = buildAdaptiveLeafGeometry3D(roots, next, ref);
    auto nextState =
        transfer.transferConservative(state, geometry, next, nextGeometry);
    for (int e = 0; e < nextState.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q) {
        const double rho = nextState.var(4)(q, e) + nextState.var(5)(q, e);
        const Eigen::Vector3d m(nextState.var(0)(q, e), nextState.var(1)(q, e),
                                nextState.var(2)(q, e));
        near((m / rho - velocity).norm(), 0, 2e-12,
             "Pressure-equilibrium transfer velocity");
        near((nextState.var(3)(q, e) - .5 * m.squaredNorm() / rho) /
                 nextState.var(6)(q, e),
             pressure, 2e-12, "Pressure-equilibrium transfer pressure");
        near(nextState.var(6)(q, e),
             2.5 + .02 * nextGeometry.elements().z(q, e), 2e-12,
             "Independent theta was altered during transfer");
      }
    for (int v = 0; v < 7; ++v)
      near(integrate(nextState, nextGeometry, ref, v), initial[v], 2e-10,
           "Physical transfer integral");
    next = baseline;
    auto coarseGeometry = buildAdaptiveLeafGeometry3D(roots, next, ref);
    state = transfer.transferConservative(nextState, nextGeometry, next,
                                          coarseGeometry);
    forest = std::move(next);
    geometry = std::move(coarseGeometry);
  }
  for (int v = 0; v < 7; ++v)
    near(integrate(state, geometry, ref, v), initial[v], 3e-10,
         "Repeated AMR transfer integral");

  // A calorically consistent constant-p, constant-T contact with different
  // gas constants and heat capacities. Test both multilevel directions.
  const CartesianHexMesh3D box(0, 1, 0, 1, 0, 1, 1, 1, 1, ref);
  OctForest3D contactForest(1);
  auto contactGeometry = buildAdaptiveLeafGeometry3D(box, contactForest, ref);
  AdaptiveField3D contact(7, ref.numNodes(), contactForest);
  constexpr double temperature = 2, gasAir = 1, gasHe = 2.5, cvAir = 2.5,
                   cvHe = 3.75;
  for (int q = 0; q < ref.numNodes(); ++q) {
    const double mole = .2 + .3 * contactGeometry.elements().x(q, 0);
    const double air = (1 - mole) * pressure / (gasAir * temperature),
                 helium = mole * pressure / (gasHe * temperature);
    const double rho = air + helium,
                 theta = (air * cvAir + helium * cvHe) * temperature / pressure;
    for (int d = 0; d < 3; ++d)
      contact.var(d)(q, 0) = rho * velocity(d);
    contact.var(3)(q, 0) = pressure * theta + .5 * rho * velocity.squaredNorm();
    contact.var(4)(q, 0) = air;
    contact.var(5)(q, 0) = helium;
    contact.var(6)(q, 0) = theta;
  }
  for (int level : {2, 0}) {
    OctForest3D next(1);
    next.refineUniformly(level);
    auto g = buildAdaptiveLeafGeometry3D(box, next, ref);
    auto u = transfer.transferConservative(contact, contactGeometry, next, g);
    for (int e = 0; e < u.numElements(); ++e)
      for (int q = 0; q < ref.numNodes(); ++q) {
        const double air = u.var(4)(q, e), helium = u.var(5)(q, e),
                     rho = air + helium;
        const Eigen::Vector3d momentum(u.var(0)(q, e), u.var(1)(q, e),
                                       u.var(2)(q, e));
        const double internal =
            u.var(3)(q, e) - .5 * momentum.squaredNorm() / rho;
        near(internal / u.var(6)(q, e), pressure, 3e-12,
             "Isothermal contact pressure");
        const double t = internal / (cvAir * air + cvHe * helium);
        near(t, temperature, 3e-12, "Isothermal contact temperature");
        near((gasAir * air + gasHe * helium) * t, pressure, 3e-12,
             "Contact EOS closure");
      }
    contact = std::move(u);
    contactGeometry = std::move(g);
    contactForest = std::move(next);
  }
}
void testOwnerLocalContracts() {
  const auto root = CellId3D::root(0);
  const MortonPartition3D partition(
      1, {{0, 0},
          {0, 0},
          mortonBegin3D(root.child(OctChild3D::kFrontLowerLeft)),
          {1, 0}});
  for (int c = 0; c < 8; ++c)
    check(partition.ownerOf(root.child(static_cast<OctChild3D>(c))) ==
              (c < 4 ? 1 : 2),
          "Morton ownership with empty rank");
  rejects<std::invalid_argument>([&] { partition.ownerOf(root); },
                                 "Parent crossing rank boundary accepted");
  const OrthonormalLegendre3D ref(3);
  const CartesianHexMesh3D roots(0, 2, 0, 1, 0, 1, 2, 1, 1, ref);
  const OctForestConnectivityBuilder3D builder(roots.topology());
  OctForest3D forest(2);
  forest.refineUnbalanced(root);
  const auto faces = builder.build(forest);
  const auto owned = faces.mortars.at(0).fineFaces[0].cell;
  using Kind = DistributedLocalLeafKind3D;
  std::map<CellId3D, Kind> needed{{owned, Kind::kOwned}};
  auto ghost = [&](const CellId3D& id) {
    if (id != owned)
      needed[id] = Kind::kFaceGhost;
  };
  for (const auto& f : faces.interfaces) {
    if (f.primary.cell == owned)
      ghost(f.secondary.cell);
    if (f.secondary.cell == owned)
      ghost(f.primary.cell);
  }
  for (const auto& m : faces.mortars) {
    bool touches = m.coarse.cell == owned;
    for (const auto& f : m.fineFaces)
      touches |= f.cell == owned;
    if (!touches)
      continue;
    if (m.coarse.cell == owned)
      for (const auto& f : m.fineFaces)
        ghost(f.cell);
    else {
      ghost(m.coarse.cell);
      for (const auto& f : m.fineFaces)
        if (needed.find(f.cell) == needed.end())
          needed.emplace(f.cell, Kind::kTopologyHalo);
    }
  }
  std::vector<DistributedLocalLeaf3D> records;
  for (const auto& entry : needed)
    records.push_back(
        {entry.first, entry.first == owned ? 0 : 1, entry.second});
  const DistributedLocalLeafForest3D local(2, forest.numLeaves(), 0, 2,
                                           records);
  check(!local.topologyHaloCells().empty(),
        "Test did not create topology-only mortar halo");
  const auto localFaces = builder.buildLocal(
      local.knownLayout(), [&](const auto& id) { return local.owns(id); });
  check(localFaces.mortars.size() == 1, "Owner-local mortar completion");
  const DistributedAdaptiveMeshStorage3D storage(roots, ref, local);
  check(storage.ownedGeometry().layout().numElements() == 1 &&
            storage.faceGhostGeometry().layout().numElements() ==
                static_cast<int>(local.faceGhostCells().size()),
        "Geometry allocated for topology halos");
  std::vector<CellId3D> incomplete = local.knownLayout().leafCells();
  const auto halo = local.topologyHaloCells().front();
  incomplete.erase(std::find(incomplete.begin(), incomplete.end(), halo));
  rejects(
      [&] {
        builder.buildLocal(AdaptiveLeafLayout3D(2, incomplete),
                           [&](const auto& id) { return id == owned; });
      },
      "Missing mortar halo accepted");
  const DistributedLocalLeafForest3D empty(2, UINT64_C(4294967297), 2, 3, {});
  const DistributedAdaptiveMeshStorage3D emptyStorage(roots, ref, empty);
  AdaptiveField3D emptyField(7, ref.numNodes(), empty.ownedLayout());
  check(emptyField.values().empty() && emptyField.numVars() == 7 &&
            emptyField.var(0).rows() == ref.numNodes() &&
            emptyField.var(0).cols() == 0,
        "Empty owner-local field shape");
  const auto sum =
      emptyField.values() + Field3D::zerosLike(emptyField.values());
  check(sum.numVars() == 7 && sum.numNodesPerElement() == ref.numNodes() &&
            sum.numElements() == 0,
        "Empty field arithmetic lost shape");
  check(builder.buildLocal(empty.knownLayout(),
                           [](const CellId3D&) { return false; })
                .numCoveredLeafFaces() == 0,
        "Empty rank connectivity");
  rejects<std::invalid_argument>([] { Field3D(1, 8, 0); },
                                 "Legacy Field3D constructor contract changed");
}
} // namespace
int main() {
  try {
    testIdsAndForest();
    std::cout << "IDs and octree invariants: PASS\n";
    testBalanceAndGeometry();
    std::cout << "Balance, periodic connectivity and geometry: PASS\n";
    testFaceOrientations();
    std::cout << "Eight face orientations and six directions: PASS\n";
    testRepeatedTopologyChanges();
    std::cout << "Repeated periodic topology changes: PASS\n";
    testTransfer();
    std::cout << "Conservative transfer and pressure equilibrium: PASS\n";
    testOwnerLocalContracts();
    std::cout << "Owner-local and empty-rank contracts: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
