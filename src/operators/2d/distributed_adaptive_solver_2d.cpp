#include "dgsem/operators/2d/distributed_adaptive_solver_2d.hpp"

#include "dgsem/core/2d/amr/coarsening_delay_2d.hpp"
#include "dgsem/core/2d/mesh_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace dgsem {
namespace {

#if DGSEM_USE_MPI

void checkMpiError(int errorCode, const char* context) {
  if (errorCode != MPI_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed.");
  }
}

#endif

void communicatorRankAndSize(MPI_Comm communicator, int& rank, int& size) {
#if DGSEM_USE_MPI
  checkMpiError(MPI_Comm_rank(communicator, &rank), "MPI_Comm_rank");
  checkMpiError(MPI_Comm_size(communicator, &size), "MPI_Comm_size");
#else
  (void)communicator;
  rank = 0;
  size = 1;
#endif
}

bool allRanksTrue(bool localValue, MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const int local = localValue ? 1 : 0;
  int global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce distributed adaptive validation");
  return global != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

bool agreedCollectiveDecision(bool localValue,
                              MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const int local = localValue ? 1 : 0;
  int minimum = 0;
  int maximum = 0;
  checkMpiError(MPI_Allreduce(&local, &minimum, 1, MPI_INT, MPI_MIN,
                              communicator),
                "MPI_Allreduce termination decision minimum");
  checkMpiError(MPI_Allreduce(&local, &maximum, 1, MPI_INT, MPI_MAX,
                              communicator),
                "MPI_Allreduce termination decision maximum");
  if (minimum != maximum) {
    throw std::runtime_error(
        "Distributed adaptive termination predicate disagreed across "
        "MPI ranks.");
  }
  return minimum != 0;
#else
  (void)communicator;
  return localValue;
#endif
}

bool isValidTimeScheme(DistributedAdaptiveTimeScheme2D scheme) {
  return scheme == DistributedAdaptiveTimeScheme2D::kForwardEuler ||
         scheme == DistributedAdaptiveTimeScheme2D::kSSPRK3 ||
         scheme == DistributedAdaptiveTimeScheme2D::kSSPRK54 ||
         scheme ==
             DistributedAdaptiveTimeScheme2D::kCarpenterKennedy2N54 ||
         scheme ==
             DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive;
}

void validateLocalField(const Field2D& field,
                        const DistributedLeafDirectory2D& directory,
                        int numVariables, int numNodes,
                        const char* context) {
  if (directory.numLocalLeaves() == 0) {
    if (!field.empty()) {
      throw std::invalid_argument(std::string(context) +
                                  " expected an empty local field.");
    }
    return;
  }
  if (field.empty() || field.numVars() != numVariables ||
      field.numNodesPerElement() != numNodes ||
      field.numElements() != directory.numLocalLeaves()) {
    throw std::invalid_argument(std::string(context) +
                                " local field shape mismatch.");
  }
  for (const DistributedLeafRecord2D& record : directory.localRecords()) {
    const int localElement = record.ownerLocalIndex;
    for (int variable = 0; variable < field.numVars(); ++variable) {
      for (int node = 0; node < field.numNodesPerElement(); ++node) {
        if (!std::isfinite(field.var(variable)(node, localElement))) {
          throw std::runtime_error(
              std::string(context) +
              " contains a non-finite value on rank " +
              std::to_string(directory.rank()) + ", CellId(root=" +
              std::to_string(record.cell.rootId()) + ",path=" +
              std::to_string(record.cell.mortonPath()) + ",level=" +
              std::to_string(record.cell.level()) + "), local_element=" +
              std::to_string(localElement) + ", node=" +
              std::to_string(node) + ", variable=" +
              std::to_string(variable) + ".");
        }
      }
    }
  }
}

Field2D extractOwnedField(const AdaptiveField2D& globalField,
                          const DistributedLeafDirectory2D& directory) {
  if (directory.numLocalLeaves() == 0) {
    return {};
  }
  Field2D local(globalField.numVars(), globalField.numNodesPerElement(),
                directory.numLocalLeaves());
  for (const DistributedLeafRecord2D& leaf : directory.localRecords()) {
    for (int variable = 0; variable < globalField.numVars(); ++variable) {
      local.var(variable).col(leaf.ownerLocalIndex) =
          globalField.var(variable).col(leaf.globalLeafIndex);
    }
  }
  return local;
}

void requireCompatibleStages(const Field2D& lhs, const Field2D& rhs,
                             const char* context) {
  if (lhs.empty() || rhs.empty()) {
    if (lhs.empty() && rhs.empty()) {
      return;
    }
    throw std::logic_error(std::string(context) +
                           " stage emptiness mismatch.");
  }
  lhs.assertCompatible(rhs, context);
}

void addScaled(Field2D& state, const Field2D& increment, double scale,
               const char* context) {
  requireCompatibleStages(state, increment, context);
  if (state.empty()) {
    return;
  }
  for (int variable = 0; variable < state.numVars(); ++variable) {
    state.var(variable) += scale * increment.var(variable);
  }
}

Field2D affineCombination(double lhsScale, const Field2D& lhs,
                          double rhsScale, const Field2D& rhs,
                          const char* context) {
  requireCompatibleStages(lhs, rhs, context);
  if (lhs.empty()) {
    return {};
  }
  Field2D result = Field2D::zerosLike(lhs);
  for (int variable = 0; variable < lhs.numVars(); ++variable) {
    result.var(variable) = lhsScale * lhs.var(variable) +
                           rhsScale * rhs.var(variable);
  }
  return result;
}

// Carpenter--Kennedy (1994), Solution 3. These positive A magnitudes use
// residual_i = rhs_i - A_i * residual_{i-1}, which is algebraically
// identical to OrdinaryDiffEq/Trixi's negative A coefficients. Keep this
// tableau bit-for-bit aligned with time_integrator_2d.cpp.
constexpr std::array<double, 5> kDistributedCarpenterKennedy2N54A = {
    0.0,
    567301805773.0 / 1357537059087.0,
    2404267990393.0 / 2016746695238.0,
    3550918686646.0 / 2091501179385.0,
    1275806237668.0 / 842570457699.0};
constexpr std::array<double, 5> kDistributedCarpenterKennedy2N54B = {
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};
constexpr std::array<double, 5> kDistributedCarpenterKennedy2N54C = {
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0};
constexpr std::array<const char*, 5>
    kDistributedCarpenterKennedy2N54StageNames = {
        "CarpenterKennedy2N54 stage 1 RHS",
        "CarpenterKennedy2N54 stage 2 RHS",
        "CarpenterKennedy2N54 stage 3 RHS",
        "CarpenterKennedy2N54 stage 4 RHS",
        "CarpenterKennedy2N54 stage 5 RHS"};

constexpr int kDistributedRDPK3SpFSAL49StagesAfterFirst = 8;
constexpr int kDistributedRDPK3SpFSAL49Order = 3;

struct DistributedRDPK3SpFSAL49Tableau2D {
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst>
      gamma1;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst>
      gamma2;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst>
      gamma3;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst>
      delta;
  double beta1 = 0.0;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst> beta;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst> c;
  double bhat1 = 0.0;
  std::array<double, kDistributedRDPK3SpFSAL49StagesAfterFirst> bhat;
  double bhatFsal = 0.0;
};

const DistributedRDPK3SpFSAL49Tableau2D&
distributedRDPK3SpFSAL49Tableau() {
  // Keep these coefficients bit-for-bit identical to the fixed-mesh
  // RDPK3SpFSAL49 integrator in time_integrator_2d.cpp.
  static const DistributedRDPK3SpFSAL49Tableau2D table = {
      {-4.655641447335068552684422206224169103e+00,
       -7.720265099645871829248487209517314217e-01,
       -4.024436690519806086742256154738379161e+00,
       -2.129676284018530966221583708648634733e-02,
       -2.435022509790109546199372365866450709e+00,
       1.985627297131987000579523283542615256e-02,
       -2.810791146791038566946663374735713961e-01,
       1.689434168754859644351230590422137972e-01},
      {2.499262792574495009336242992898153462e+00,
       5.866820377718875577451517985847920081e-01,
       1.205146086523094569925592464380295241e+00,
       3.474793722186732780030762737753849272e-01,
       1.321346060965113109321230804210670518e+00,
       3.119636464694193615946633676950358444e-01,
       4.351419539684379261368971206040518552e-01,
       2.359698130028753572503744518147537768e-01},
      {0.0,
       0.0,
       7.621006678721315291614677352949377871e-01,
       -1.981182504339400567765766904309673119e-01,
       -6.228959218699007450469629366684127462e-01,
       -3.752248380775956442989480369774937099e-01,
       -3.355438309135169811915662336248989661e-01,
       -4.560955005031121479972862973705108039e-02},
      {1.262923876648114432874834923838556100e+00,
       7.574967189685911558308119415539596711e-01,
       5.163589453140728104667573195005629833e-01,
       -2.746327421802609557034437892013640319e-02,
       -4.382673178127944142238606608356542890e-01,
       1.273587294602656522645691372699677063e+00,
       -6.294740283927400326554066998751383342e-01,
       0.0},
      2.836343005184365275160654678626695428e-01,
      {9.736500104654741223716056170419660217e-01,
       3.382359225242515288768487569778320563e-01,
       -3.584943611106183357043212309791897386e-01,
       -4.113944068471528211627210454497620358e-03,
       1.427968894048586363415504654313371031e+00,
       1.808470948394314017665968411915568633e-02,
       1.605770645946802213926893453819236685e-01,
       2.952227015964591648775833803635147962e-01},
      {2.836343005184365275160654678626695428e-01,
       5.484076570002894365286665352032296535e-01,
       3.687228761669438493478872632332010073e-01,
       -6.806126440140844191258463830024463902e-01,
       3.518526124230705801739919476290327750e-01,
       1.665941994879593315477304663913129942e+00,
       9.715279295934715835299192116436237065e-01,
       9.051569840159589594903399929316959062e-01},
      2.483675912451591196775756814283216443e-02 -
          4.503732627263753698356970706617404465e-02,
      {1.866327774562103796990092260942180726e-01 -
           1.859217303699847950262276860012454333e-01,
       5.671080795936984495604436622517631183e-02 -
           3.329729672569717599759560403851202805e-02,
       -3.447695439149287702616943808570747099e-03 -
           -4.784204180958975587114459316829942677e-03,
       3.602245056516636472203469198006404016e-03 -
           4.055835961031310727671557609188874328e-03,
       4.545570622145088936800484247980581766e-01 -
           4.185027772596074197662616795629003544e-01,
       -2.434665289427612407531544765622888855e-04 -
           -4.381901968919326084347037216500072323e-03,
       6.642755361103549971517945063138312147e-02 -
           2.712843796446089829255188189179448399e-02,
       1.613697079523505006226025497715177578e-01 -
           2.952227015964591648775833803635147962e-01},
      4.955424859358438183052504342394102722e-02};
  return table;
}

bool sameDistributedRDPKStepTime(double lhs, double rhs) {
  const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
  return std::abs(lhs - rhs) <=
         100.0 * std::numeric_limits<double>::epsilon() * scale;
}

double clampDistributedRDPKTimeStep(
    double dt, const RDPK3SpFSAL49Options2D& options) {
  return std::min(std::max(dt, options.minTimeStep),
                  options.maxTimeStep);
}

double nextDistributedRDPKTimeStep(
    double dt, double errorEstimate,
    const RDPK3SpFSAL49Options2D& options) {
  double factor = options.minFactor;
  if (std::isfinite(errorEstimate) && errorEstimate > 0.0) {
    factor =
        options.safetyFactor *
        std::pow(errorEstimate,
                 -1.0 /
                     static_cast<double>(
                         kDistributedRDPK3SpFSAL49Order + 1));
    factor =
        std::min(std::max(factor, options.minFactor),
                 options.maxFactor);
  } else if (errorEstimate == 0.0) {
    factor = options.maxFactor;
  }
  return clampDistributedRDPKTimeStep(dt * factor, options);
}

void assignDistributedRDPKScaled(
    Field2D& output, double scale, const Field2D& input) {
  requireCompatibleStages(output, input,
                          "Distributed RDPK scaled assignment");
  if (output.empty()) {
    return;
  }
  for (int variable = 0; variable < output.numVars(); ++variable) {
    output.var(variable) = scale * input.var(variable);
  }
}

void assignDistributedRDPKLinear2(
    Field2D& output, double lhsScale, const Field2D& lhs,
    double rhsScale, const Field2D& rhs) {
  requireCompatibleStages(lhs, rhs,
                          "Distributed RDPK two-field assignment");
  requireCompatibleStages(output, lhs,
                          "Distributed RDPK two-field output");
  if (output.empty()) {
    return;
  }
  for (int variable = 0; variable < output.numVars(); ++variable) {
    output.var(variable) =
        lhsScale * lhs.var(variable) + rhsScale * rhs.var(variable);
  }
}

void assignDistributedRDPKLinear4(
    Field2D& output, double a, const Field2D& x, double b,
    const Field2D& y, double c, const Field2D& z, double d,
    const Field2D& w) {
  requireCompatibleStages(x, y,
                          "Distributed RDPK four-field assignment");
  requireCompatibleStages(x, z,
                          "Distributed RDPK four-field assignment");
  requireCompatibleStages(x, w,
                          "Distributed RDPK four-field assignment");
  requireCompatibleStages(output, x,
                          "Distributed RDPK four-field output");
  if (output.empty()) {
    return;
  }
  for (int variable = 0; variable < output.numVars(); ++variable) {
    output.var(variable) =
        a * x.var(variable) + b * y.var(variable) +
        c * z.var(variable) + d * w.var(variable);
  }
}

double distributedRDPKWeightedRmsErrorNorm(
    const Field2D& error, const Field2D& previous,
    const Field2D& current,
    const RDPK3SpFSAL49Options2D& options,
    MPI_Comm communicator) {
  requireCompatibleStages(
      error, previous, "Distributed RDPK error/previous");
  requireCompatibleStages(
      error, current, "Distributed RDPK error/current");

  double localSquareSum = 0.0;
  double localDofCount = 0.0;
  if (!error.empty()) {
    for (int variable = 0; variable < error.numVars(); ++variable) {
      const Eigen::MatrixXd& residual = error.var(variable);
      const Eigen::MatrixXd& oldState = previous.var(variable);
      const Eigen::MatrixXd& newState = current.var(variable);
      for (int element = 0; element < residual.cols(); ++element) {
        for (int node = 0; node < residual.rows(); ++node) {
          const double scale =
              options.absoluteTolerance +
              options.relativeTolerance *
                  std::max(
                      std::abs(oldState(node, element)),
                      std::abs(newState(node, element)));
          const double normalized =
              residual(node, element) / scale;
          localSquareSum += normalized * normalized;
          localDofCount += 1.0;
        }
      }
    }
  }

  const double globalSquareSum =
      mpiAllReduceSum(localSquareSum, communicator);
  const double globalDofCount =
      mpiAllReduceSum(localDofCount, communicator);
  if (!(globalDofCount > 0.0) ||
      !std::isfinite(globalDofCount)) {
    throw std::runtime_error(
        "Distributed RDPK3SpFSAL49 error norm has no global "
        "degrees of freedom.");
  }
  return std::sqrt(globalSquareSum / globalDofCount);
}

double rootReferenceJacobianScale(const CellId2D& cell) {
  return std::ldexp(1.0, 2 * cell.level());
}

QuadForest2D reconstructForestFromDirectory(
    std::size_t numRoots,
    const DistributedLeafCatalog2D& catalog) {
  QuadForest2D forest(numRoots);
  std::set<CellId2D> ancestors;
  int maximumLevel = 0;
  std::vector<CellId2D> desiredLeaves;
  desiredLeaves.reserve(catalog.globalRecords().size());
  for (const DistributedLeafRecord2D& record :
       catalog.globalRecords()) {
    desiredLeaves.push_back(record.cell);
    maximumLevel = std::max(maximumLevel, record.cell.level());
    std::optional<CellId2D> ancestor = record.cell.parent();
    while (ancestor.has_value()) {
      ancestors.insert(*ancestor);
      ancestor = ancestor->parent();
    }
  }
  for (int level = 0; level < maximumLevel; ++level) {
    std::vector<CellId2D> toRefine;
    for (const CellId2D& leaf : forest.leafCells()) {
      if (leaf.level() == level && ancestors.count(leaf) != 0) {
        toRefine.push_back(leaf);
      }
    }
    if (!toRefine.empty()) {
      forest.refineUnbalanced(toRefine, CellId2D::kMaxLevel);
    }
  }
  if (forest.leafCells() != desiredLeaves) {
    throw std::logic_error(
        "Distributed AMR directory does not describe a valid quad forest.");
  }
  return forest;
}

std::vector<CellId2D> globalLeafCells(
    const DistributedLeafCatalog2D& catalog) {
  return catalog.leafCells();
}

QuadForestConnectivity2D buildRankLocalConnectivity(
    const QuadForestConnectivityBuilder2D& builder,
    const AdaptiveLeafLayout2D& layout,
    const DistributedLeafCatalog2D& catalog, int rank) {
  return builder.buildLocal(
      layout, [&catalog, rank](const CellId2D& cell) {
        return catalog.ownerOf(cell) == rank;
      });
}

std::size_t allReduceSizeSum(std::size_t localValue,
                             MPI_Comm communicator) {
#if DGSEM_USE_MPI
  const std::uint64_t local = static_cast<std::uint64_t>(localValue);
  std::uint64_t global = 0;
  checkMpiError(MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_SUM,
                              communicator),
                "MPI_Allreduce distributed AMR count");
  if (global >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::overflow_error(
        "Distributed AMR global count exceeds size_t range.");
  }
  return static_cast<std::size_t>(global);
#else
  (void)communicator;
  return localValue;
#endif
}

std::vector<std::pair<CellId2D, std::size_t>>
gatherCoarseningDelayHistory(
    const std::vector<std::pair<CellId2D, std::size_t>>& localHistory,
    int size, MPI_Comm communicator) {
  constexpr int kHistoryWords = 4;
  if (localHistory.size() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "Distributed AMR local coarsening history is too large for MPI.");
  }
  std::vector<std::uint64_t> localWords;
  localWords.reserve(kHistoryWords * localHistory.size());
  for (const auto& entry : localHistory) {
    localWords.push_back(static_cast<std::uint64_t>(entry.first.rootId()));
    localWords.push_back(entry.first.mortonPath());
    localWords.push_back(static_cast<std::uint64_t>(entry.first.level()));
    localWords.push_back(static_cast<std::uint64_t>(entry.second));
  }

  std::vector<int> entryCounts(static_cast<std::size_t>(size), 0);
  const int localCount = static_cast<int>(localHistory.size());
#if DGSEM_USE_MPI
  checkMpiError(MPI_Allgather(&localCount, 1, MPI_INT, entryCounts.data(), 1,
                              MPI_INT, communicator),
                "MPI_Allgather distributed AMR coarsening history counts");
#else
  (void)communicator;
  entryCounts[0] = localCount;
#endif
  std::vector<int> wordCounts(entryCounts.size(), 0);
  std::vector<int> wordDisplacements(entryCounts.size(), 0);
  int totalWords = 0;
  for (int rank = 0; rank < size; ++rank) {
    const int entries = entryCounts[static_cast<std::size_t>(rank)];
    if (entries < 0 ||
        entries > std::numeric_limits<int>::max() / kHistoryWords ||
        totalWords > std::numeric_limits<int>::max() -
                         kHistoryWords * entries) {
      throw std::overflow_error(
          "Distributed AMR coarsening history exceeds MPI int range.");
    }
    wordDisplacements[static_cast<std::size_t>(rank)] = totalWords;
    wordCounts[static_cast<std::size_t>(rank)] = kHistoryWords * entries;
    totalWords += kHistoryWords * entries;
  }
  std::vector<std::uint64_t> gatheredWords(
      static_cast<std::size_t>(totalWords), std::uint64_t{0});
#if DGSEM_USE_MPI
  checkMpiError(
      MPI_Allgatherv(localWords.empty() ? nullptr : localWords.data(),
                     static_cast<int>(localWords.size()), MPI_UINT64_T,
                     gatheredWords.empty() ? nullptr : gatheredWords.data(),
                     wordCounts.data(), wordDisplacements.data(),
                     MPI_UINT64_T, communicator),
      "MPI_Allgatherv distributed AMR coarsening history");
#else
  gatheredWords = localWords;
#endif

  std::vector<std::pair<CellId2D, std::size_t>> history;
  history.reserve(static_cast<std::size_t>(totalWords / kHistoryWords));
  for (int offset = 0; offset < totalWords; offset += kHistoryWords) {
    const std::uint64_t levelWord =
        gatheredWords[static_cast<std::size_t>(offset + 2)];
    const std::uint64_t countWord =
        gatheredWords[static_cast<std::size_t>(offset + 3)];
    if (levelWord > static_cast<std::uint64_t>(CellId2D::kMaxLevel) ||
        countWord == 0 ||
        countWord > static_cast<std::uint64_t>(
                        std::numeric_limits<std::size_t>::max())) {
      throw std::invalid_argument(
          "Distributed AMR received invalid coarsening history.");
    }
    history.emplace_back(
        CellId2D(static_cast<CellId2D::RootId>(
                     gatheredWords[static_cast<std::size_t>(offset)]),
                 gatheredWords[static_cast<std::size_t>(offset + 1)],
                 static_cast<int>(levelWord)),
        static_cast<std::size_t>(countWord));
  }
  std::sort(history.begin(), history.end(),
            [](const auto& lhs, const auto& rhs) {
              return lhs.first < rhs.first;
            });
  for (std::size_t index = 1; index < history.size(); ++index) {
    if (history[index - 1].first == history[index].first) {
      throw std::logic_error(
          "Distributed AMR coarsening history has multiple owners.");
    }
  }
  return history;
}

}  // namespace

DistributedAdaptiveAMRState2D::DistributedAdaptiveAMRState2D(
    const AdaptiveLeafLayout2D& layout,
    const QuadForestConnectivity2D& connectivity,
    std::unique_ptr<DistributedLeafDirectory2D> directory,
    std::unique_ptr<DistributedAdaptiveMeshStorage2D> localMesh,
    Field2D localSolution,
    std::unique_ptr<AdaptiveMPITraceExchangeCache2D> traceExchange,
    std::uint64_t meshRevision)
    : numRoots_(layout.numRoots()),
      directory_(std::move(directory)),
      localMesh_(std::move(localMesh)),
      localSolution_(std::move(localSolution)),
      traceExchange_(std::move(traceExchange)),
      meshRevision_(meshRevision) {
  if (!directory_ || !localMesh_ || !traceExchange_) {
    throw std::invalid_argument(
        "Distributed AMR state requires directory, local mesh, and trace "
        "cache.");
  }
  localMesh_->validate(*directory_);
  if (&traceExchange_->directory() != directory_.get()) {
    throw std::invalid_argument(
        "Distributed AMR state trace cache references another directory.");
  }
  std::size_t localOwnedMortars = 0;
  for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
    if (directory_->owns(mortar.coarse.cell)) {
      ++localOwnedMortars;
    }
  }
  numGlobalMortars_ = allReduceSizeSum(
      localOwnedMortars, traceExchange_->communicator());
  amrBoundaryExchange_ =
      std::make_unique<DistributedAMRBoundaryExchange2D>(
          *directory_, traceExchange_->communicator());
}

void DistributedAdaptiveAMRState2D::publish(
    const AdaptiveLeafLayout2D& layout,
    const QuadForestConnectivity2D& connectivity,
    std::unique_ptr<DistributedLeafDirectory2D> directory,
    std::unique_ptr<DistributedAdaptiveMeshStorage2D> localMesh,
    Field2D localSolution,
    std::unique_ptr<AdaptiveMPITraceExchangeCache2D> traceExchange) {
  if (meshRevision_ == std::numeric_limits<std::uint64_t>::max()) {
    throw std::overflow_error("Distributed AMR mesh revision overflowed.");
  }
  if (!directory || !localMesh || !traceExchange ||
      &traceExchange->directory() != directory.get()) {
    throw std::invalid_argument(
        "Distributed AMR publication metadata is inconsistent.");
  }
  localMesh->validate(*directory);
  std::size_t localOwnedMortars = 0;
  for (const AdaptiveMortar2D& mortar : connectivity.mortars) {
    if (directory->owns(mortar.coarse.cell)) {
      ++localOwnedMortars;
    }
  }
  const std::size_t numGlobalMortars = allReduceSizeSum(
      localOwnedMortars, traceExchange->communicator());
  auto amrBoundaryExchange =
      std::make_unique<DistributedAMRBoundaryExchange2D>(
          *directory, traceExchange->communicator());

  numRoots_ = layout.numRoots();
  numGlobalMortars_ = numGlobalMortars;
  directory_ = std::move(directory);
  localMesh_ = std::move(localMesh);
  amrBoundaryExchange_ = std::move(amrBoundaryExchange);
  localSolution_ = std::move(localSolution);
  traceExchange_ = std::move(traceExchange);
  ++meshRevision_;
}

int DistributedAdaptiveAMRState2D::maximumGlobalLeafLevel() const noexcept {
  return directory_->maximumGlobalLeafLevel();
}

QuadForest2D
DistributedAdaptiveAMRState2D::reconstructReplicatedForest() const {
  const DistributedLeafCatalog2D catalog =
      gatherDistributedLeafCatalog2D(*directory_,
                                     traceExchange_->communicator());
  return reconstructForestFromDirectory(numRoots_, catalog);
}

DistributedAdaptiveDGSolver2D::DistributedAdaptiveDGSolver2D(
    const Mesh2D& rootMesh, AdaptiveDGSpatialOperator2D spatial,
    AMRConfig2D amrConfig,
    DistributedAdaptiveTimeScheme2D timeScheme,
    MPI_Comm communicator,
    std::shared_ptr<DistributedAdaptiveHyperbolicStageHook2D> stageHook,
    std::shared_ptr<AdaptiveBR1ParabolicOperator2D> parabolic,
    RDPK3SpFSAL49Options2D adaptiveTimeOptions)
    : rootMesh_(&rootMesh),
      spatial_(std::move(spatial)),
      parabolic_(std::move(parabolic)),
      amrConfig_(amrConfig),
      timeScheme_(timeScheme),
      adaptiveTimeOptions_(adaptiveTimeOptions),
      stageHook_(std::move(stageHook)),
      communicator_(communicator),
      transfer_(spatial_.reference()),
      connectivityBuilder_(rootMesh.topology()),
      twoToOneBalancer_(rootMesh.topology(), communicator),
      loadBalancer_(communicator) {
  amrConfig_.validate();
  if (!isValidTimeScheme(timeScheme_)) {
    throw std::invalid_argument(
        "Distributed adaptive solver time scheme is invalid.");
  }
  if (timeScheme_ ==
      DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive) {
    adaptiveTimeOptions_.validate();
  }
  if (!stageHook_) {
    throw std::invalid_argument(
        "Distributed adaptive solver requires a stage hook.");
  }
  if (parabolic_) {
    if (parabolic_->numVariables() != spatial_.numVariables() ||
        parabolic_->numNodesPerElement() !=
            spatial_.numNodesPerElement() ||
        parabolic_->numFaceNodes() != spatial_.numFaceNodes() ||
        parabolic_->reference().degree() !=
            spatial_.reference().degree()) {
      throw std::invalid_argument(
          "Distributed adaptive Navier-Stokes operator shape "
          "mismatch.");
    }
    parabolic_->diffusion().validateForEquation(spatial_.equation());
  }
  communicatorRankAndSize(communicator_, rank_, size_);
}

const AdaptiveBR1ParabolicOperator2D&
DistributedAdaptiveDGSolver2D::parabolicOperator() const {
  if (!parabolic_) {
    throw std::logic_error(
        "Distributed adaptive solver has no parabolic operator.");
  }
  return *parabolic_;
}

DistributedAdaptiveAMRState2D
DistributedAdaptiveDGSolver2D::createInitialState(
    QuadForest2D forest, const AdaptiveField2D& globalInitialSolution,
    std::vector<int> ownerRanks, std::uint64_t meshRevision) const {
  forest.validate();
  if (forest.minimumLeafLevel() < amrConfig_.minLevel ||
      forest.maximumLeafLevel() > amrConfig_.maxLevel) {
    throw std::invalid_argument(
        "Distributed adaptive initial forest lies outside solver AMR level "
        "bounds.");
  }
  const AdaptiveLeafLayout2D layout(forest);
  if (globalInitialSolution.layout() != layout ||
      globalInitialSolution.numVars() != spatial_.numVariables() ||
      globalInitialSolution.numNodesPerElement() !=
          spatial_.numNodesPerElement()) {
    throw std::invalid_argument(
        "Distributed adaptive initial solution/forest/spatial mismatch.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(forest)) {
    throw std::invalid_argument(
        "Distributed adaptive initial forest must satisfy 2:1 balance.");
  }

  const DistributedLeafCatalog2D catalog(
      layout, size_, std::move(ownerRanks));
  QuadForestConnectivity2D connectivity =
      buildRankLocalConnectivity(
          connectivityBuilder_, layout, catalog, rank_);
  auto directory = std::make_unique<DistributedLeafDirectory2D>(
      catalog, connectivity, rank_, size_);
  Field2D localSolution =
      extractOwnedField(globalInitialSolution, *directory);
  auto localMesh =
      std::make_unique<DistributedAdaptiveMeshStorage2D>(
          *rootMesh_, spatial_.reference(), transfer_, connectivity,
          *directory);
  auto traceExchange =
      std::make_unique<AdaptiveMPITraceExchangeCache2D>(
          *directory, spatial_.reference(), communicator_);
  validateLocalField(localSolution, *directory, spatial_.numVariables(),
                     spatial_.numNodesPerElement(),
                     "Distributed adaptive initial state");
  return DistributedAdaptiveAMRState2D(
      layout, connectivity, std::move(directory),
      std::move(localMesh), std::move(localSolution),
      std::move(traceExchange), meshRevision);
}

DistributedAdaptiveAMRState2D
DistributedAdaptiveDGSolver2D::createRestartState(
    std::size_t numRoots, std::vector<CellId2D> globalLeafCells,
    std::vector<int> ownerRanks, Field2D localSolution,
    std::uint64_t meshRevision) const {
  if (numRoots != connectivityBuilder_.numRoots()) {
    throw std::invalid_argument(
        "Distributed adaptive restart root count does not match the mesh.");
  }
  AdaptiveLeafLayout2D layout(numRoots, std::move(globalLeafCells));
  int minimumLevel = CellId2D::kMaxLevel;
  for (const CellId2D& leaf : layout.leafCells()) {
    minimumLevel = std::min(minimumLevel, leaf.level());
  }
  if (minimumLevel < amrConfig_.minLevel ||
      layout.maximumLeafLevel() > amrConfig_.maxLevel) {
    throw std::invalid_argument(
        "Distributed adaptive restart layout lies outside solver AMR level "
        "bounds.");
  }
  if (!connectivityBuilder_.isTwoToOneBalanced(layout)) {
    throw std::invalid_argument(
        "Distributed adaptive restart layout must satisfy 2:1 balance.");
  }

  const DistributedLeafCatalog2D catalog(
      layout, size_, std::move(ownerRanks));
  QuadForestConnectivity2D connectivity =
      buildRankLocalConnectivity(
          connectivityBuilder_, layout, catalog, rank_);
  auto directory = std::make_unique<DistributedLeafDirectory2D>(
      catalog, connectivity, rank_, size_);
  validateLocalField(localSolution, *directory, spatial_.numVariables(),
                     spatial_.numNodesPerElement(),
                     "Distributed adaptive restart state");
  auto localMesh =
      std::make_unique<DistributedAdaptiveMeshStorage2D>(
          *rootMesh_, spatial_.reference(), transfer_, connectivity,
          *directory);
  auto traceExchange =
      std::make_unique<AdaptiveMPITraceExchangeCache2D>(
          *directory, spatial_.reference(), communicator_);
  return DistributedAdaptiveAMRState2D(
      layout, connectivity, std::move(directory),
      std::move(localMesh), std::move(localSolution),
      std::move(traceExchange), meshRevision);
}

Field2D DistributedAdaptiveDGSolver2D::computeHyperbolicRHS(
    const DistributedAdaptiveAMRState2D& state, double time,
    const AdaptiveRHSContext2D& rhsContext) const {
  return spatial_.computeDistributedHyperbolicRHS(
      state.localSolution(), state.localMesh(),
      state.directory(), state.traceExchange(), time, rhsContext);
}

double DistributedAdaptiveDGSolver2D::estimateHyperbolicDt(
    const DistributedAdaptiveAMRState2D& state, double cfl) const {
  return spatial_.estimateDistributedHyperbolicDt(
      state.localSolution(), state.localMesh().ownedGeometry(),
      state.directory(), cfl, communicator_);
}

Field2D DistributedAdaptiveDGSolver2D::computeNavierStokesRHS(
    const DistributedAdaptiveAMRState2D& state, double time,
    const AdaptiveRHSContext2D& rhsContext) const {
  if (!parabolic_) {
    throw std::logic_error(
        "Distributed adaptive Navier-Stokes RHS requires a parabolic "
        "operator.");
  }
  Field2D rhs = computeHyperbolicRHS(state, time, rhsContext);
  rhs += parabolic_->computeDistributedParabolicRHS(
      state.localSolution(), state.localMesh(), state.directory(),
      state.traceExchange(), time);
  return rhs;
}

double DistributedAdaptiveDGSolver2D::estimateParabolicDt(
    const DistributedAdaptiveAMRState2D& state,
    double cflParabolic) const {
  if (!parabolic_) {
    throw std::logic_error(
        "Distributed adaptive parabolic CFL requires a parabolic "
        "operator.");
  }
  return parabolic_->estimateDistributedParabolicDt(
      state.localSolution(), state.localMesh().ownedGeometry(),
      state.directory(), cflParabolic, communicator_);
}

double DistributedAdaptiveDGSolver2D::estimateNavierStokesDt(
    const DistributedAdaptiveAMRState2D& state, double cfl,
    double cflParabolic) const {
  return std::min(estimateHyperbolicDt(state, cfl),
                  estimateParabolicDt(state, cflParabolic));
}

void DistributedAdaptiveDGSolver2D::advanceOneStepHyperbolic(
    DistributedAdaptiveAMRState2D& state, double time, double dt,
    std::size_t attemptedStep) const {
  advanceOneStep(state, time, dt, attemptedStep, false);
}

void DistributedAdaptiveDGSolver2D::advanceOneStepNavierStokes(
    DistributedAdaptiveAMRState2D& state, double time, double dt,
    std::size_t attemptedStep) const {
  if (!parabolic_) {
    throw std::logic_error(
        "Distributed adaptive Navier-Stokes step requires a parabolic "
        "operator.");
  }
  advanceOneStep(state, time, dt, attemptedStep, true);
}

void DistributedAdaptiveDGSolver2D::advanceOneStep(
    DistributedAdaptiveAMRState2D& state, double time, double dt,
    std::size_t attemptedStep, bool includeParabolic) const {
  if (!std::isfinite(time) || !(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "Distributed adaptive time step requires finite time and dt > 0.");
  }
  if (timeScheme_ ==
      DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive) {
    throw std::logic_error(
        "Distributed adaptive RDPK3SpFSAL49 requires the error-controlled "
        "solveWithCfl loop.");
  }
  const auto evaluate = [&](const Field2D& stage, double stageTime,
                            const char* stageName) {
    Field2D rhs = spatial_.computeDistributedHyperbolicRHS(
        stage, state.localMesh(), state.directory(), state.traceExchange(),
        stageTime, AdaptiveRHSContext2D{stageName, attemptedStep});
    if (includeParabolic) {
      rhs += parabolic_->computeDistributedParabolicRHS(
          stage, state.localMesh(), state.directory(),
          state.traceExchange(), stageTime);
    }
    return rhs;
  };

  const Field2D initial = state.localSolution();
  if (timeScheme_ == DistributedAdaptiveTimeScheme2D::kForwardEuler) {
    Field2D updated = initial;
    addScaled(updated, evaluate(initial, time, "Forward Euler RHS"), dt,
              "Distributed Forward Euler");
    stageHook_->apply(spatial_, updated,
                      state.localMesh().ownedGeometry(),
                      state.directory());
    state.localSolution() = std::move(updated);
    return;
  }

  if (timeScheme_ == DistributedAdaptiveTimeScheme2D::kSSPRK54) {
    constexpr double beta10 = 0.39175222657189;
    constexpr double alpha20 = 0.444370493651235;
    constexpr double alpha21 = 0.555629506348765;
    constexpr double beta21 = 0.368410593050371;
    constexpr double alpha30 = 0.620101851488403;
    constexpr double alpha32 = 0.379898148511597;
    constexpr double beta32 = 0.251891774271694;
    constexpr double alpha40 = 0.178079954393132;
    constexpr double alpha43 = 0.821920045606868;
    constexpr double beta43 = 0.544974750228521;
    constexpr double alpha52 = 0.517231671970585;
    constexpr double alpha53 = 0.096059710526147;
    constexpr double beta53 = 0.06369246866629;
    constexpr double alpha54 = 0.386708617503269;
    constexpr double beta54 = 0.226007483236906;
    constexpr double c1 = 0.39175222657189;
    constexpr double c2 = 0.58607968931154;
    constexpr double c3 = 0.4745423631214;
    constexpr double c4 = 0.935010630967653;

    const auto applyHook = [&](Field2D& stage) {
      stageHook_->apply(spatial_, stage,
                        state.localMesh().ownedGeometry(),
                        state.directory());
    };

    Field2D stageTwo =
        initial + beta10 * dt *
                      evaluate(initial, time, "SSPRK54 stage 1 RHS");
    applyHook(stageTwo);
    stageTwo =
        alpha20 * initial + alpha21 * stageTwo +
        beta21 * dt *
            evaluate(stageTwo, time + c1 * dt, "SSPRK54 stage 2 RHS");
    applyHook(stageTwo);

    Field2D stageThree =
        alpha30 * initial + alpha32 * stageTwo +
        beta32 * dt *
            evaluate(stageTwo, time + c2 * dt, "SSPRK54 stage 3 RHS");
    applyHook(stageThree);
    const Field2D stageThreeRhs =
        evaluate(stageThree, time + c3 * dt, "SSPRK54 stage 4 RHS");

    Field2D stageFour =
        alpha40 * initial + alpha43 * stageThree +
        beta43 * dt * stageThreeRhs;
    applyHook(stageFour);

    state.localSolution() =
        alpha52 * stageTwo + alpha53 * stageThree +
        beta53 * dt * stageThreeRhs + alpha54 * stageFour +
        beta54 * dt *
            evaluate(stageFour, time + c4 * dt, "SSPRK54 stage 5 RHS");
    applyHook(state.localSolution());
    return;
  }

  if (timeScheme_ ==
      DistributedAdaptiveTimeScheme2D::kCarpenterKennedy2N54) {
    Field2D updated = initial;
    Field2D residual = Field2D::zerosLike(initial);
    for (std::size_t stage = 0;
         stage < kDistributedCarpenterKennedy2N54A.size(); ++stage) {
      const Field2D rhs = evaluate(
          updated,
          time + kDistributedCarpenterKennedy2N54C[stage] * dt,
          kDistributedCarpenterKennedy2N54StageNames[stage]);
      requireCompatibleStages(
          residual, rhs,
          "Distributed CarpenterKennedy2N54 residual");
      for (int variable = 0; variable < updated.numVars(); ++variable) {
        residual.var(variable) =
            rhs.var(variable) -
            kDistributedCarpenterKennedy2N54A[stage] *
                residual.var(variable);
        updated.var(variable) +=
            kDistributedCarpenterKennedy2N54B[stage] * dt *
            residual.var(variable);
      }
      stageHook_->apply(spatial_, updated,
                        state.localMesh().ownedGeometry(),
                        state.directory());
    }
    state.localSolution() = std::move(updated);
    return;
  }

  Field2D stageOne = initial;
  addScaled(stageOne,
            evaluate(initial, time, "SSPRK3 stage 1 RHS"), dt,
            "Distributed SSPRK3 stage one");
  stageHook_->apply(spatial_, stageOne,
                    state.localMesh().ownedGeometry(),
                    state.directory());

  Field2D stageOneEuler = stageOne;
  addScaled(stageOneEuler,
            evaluate(stageOne, time + dt, "SSPRK3 stage 2 RHS"), dt,
            "Distributed SSPRK3 stage two RHS");
  Field2D stageTwo = affineCombination(
      0.75, initial, 0.25, stageOneEuler,
      "Distributed SSPRK3 stage two");
  stageHook_->apply(spatial_, stageTwo,
                    state.localMesh().ownedGeometry(),
                    state.directory());

  Field2D stageTwoEuler = stageTwo;
  addScaled(stageTwoEuler,
            evaluate(stageTwo, time + 0.5 * dt,
                     "SSPRK3 stage 3 RHS"),
            dt,
            "Distributed SSPRK3 stage three RHS");
  state.localSolution() = affineCombination(
      1.0 / 3.0, initial, 2.0 / 3.0, stageTwoEuler,
      "Distributed SSPRK3 final stage");
  stageHook_->apply(spatial_, state.localSolution(),
                    state.localMesh().ownedGeometry(),
                    state.directory());
}

RDPK3SpFSAL49StepResult2D
DistributedAdaptiveDGSolver2D::advanceOneAdaptiveRDPK3SpFSAL49Step(
    DistributedAdaptiveAMRState2D& state, double time,
    double requestedDt, std::size_t attemptedStep,
    bool includeParabolic, Field2D& fsalFirst, bool& hasFsal,
    double& fsalTime) const {
  if (timeScheme_ !=
      DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive) {
    throw std::logic_error(
        "Distributed adaptive RDPK3SpFSAL49 step requires the matching "
        "time scheme.");
  }
  if (!std::isfinite(time) || !std::isfinite(requestedDt) ||
      !(requestedDt > 0.0)) {
    throw std::invalid_argument(
        "Distributed adaptive RDPK3SpFSAL49 requires finite time and "
        "requested dt > 0.");
  }
  if (includeParabolic && !parabolic_) {
    throw std::logic_error(
        "Distributed adaptive Navier-Stokes RDPK3SpFSAL49 requires a "
        "parabolic operator.");
  }

  const auto evaluate = [&](const Field2D& stage, double stageTime,
                            const char* stageName) {
    Field2D rhs = spatial_.computeDistributedHyperbolicRHS(
        stage, state.localMesh(), state.directory(),
        state.traceExchange(), stageTime,
        AdaptiveRHSContext2D{stageName, attemptedStep});
    if (includeParabolic) {
      rhs += parabolic_->computeDistributedParabolicRHS(
          stage, state.localMesh(), state.directory(),
          state.traceExchange(), stageTime);
    }
    return rhs;
  };
  const auto applyHook = [&](Field2D& stage) {
    stageHook_->apply(spatial_, stage,
                      state.localMesh().ownedGeometry(),
                      state.directory());
  };

  RDPK3SpFSAL49StepResult2D result;
  if (!hasFsal ||
      !sameDistributedRDPKStepTime(fsalTime, time)) {
    fsalFirst = evaluate(
        state.localSolution(), time,
        "RDPK3SpFSAL49 initial FSAL RHS");
    hasFsal = true;
    fsalTime = time;
    ++result.rhsEvaluations;
  } else {
    requireCompatibleStages(
        fsalFirst, state.localSolution(),
        "Distributed RDPK3SpFSAL49 cached FSAL RHS");
  }

  const Field2D previous = state.localSolution();
  const DistributedRDPK3SpFSAL49Tableau2D& table =
      distributedRDPK3SpFSAL49Tableau();
  double dt =
      std::min(requestedDt, adaptiveTimeOptions_.maxTimeStep);

  for (int attempt = 1;
       attempt <= adaptiveTimeOptions_.maxAttempts; ++attempt) {
    result.attempts = attempt;

    Field2D temporary = previous;
    Field2D current = Field2D::zerosLike(previous);
    assignDistributedRDPKLinear2(
        current, 1.0, temporary,
        table.beta1 * dt, fsalFirst);
    applyHook(current);

    Field2D error = Field2D::zerosLike(previous);
    assignDistributedRDPKScaled(
        error, table.bhat1 * dt, fsalFirst);

    for (int stage = 0;
         stage < kDistributedRDPK3SpFSAL49StagesAfterFirst;
         ++stage) {
      const Field2D stageRhs = evaluate(
          current, time + table.c[stage] * dt,
          "RDPK3SpFSAL49 stage RHS");
      ++result.rhsEvaluations;
      addScaled(
          temporary, current, table.delta[stage],
          "Distributed RDPK3SpFSAL49 temporary register");

      Field2D updated = Field2D::zerosLike(previous);
      assignDistributedRDPKLinear4(
          updated, table.gamma1[stage], current,
          table.gamma2[stage], temporary,
          table.gamma3[stage], previous,
          table.beta[stage] * dt, stageRhs);
      current = std::move(updated);
      applyHook(current);
      addScaled(
          error, stageRhs, table.bhat[stage] * dt,
          "Distributed RDPK3SpFSAL49 embedded error");
    }

    Field2D fsalLast = evaluate(
        current, time + dt,
        "RDPK3SpFSAL49 final FSAL RHS");
    ++result.rhsEvaluations;
    addScaled(
        error, fsalLast, table.bhatFsal * dt,
        "Distributed RDPK3SpFSAL49 final embedded error");

    const double errorEstimate =
        distributedRDPKWeightedRmsErrorNorm(
            error, previous, current, adaptiveTimeOptions_,
            communicator_);
    result.errorEstimate = errorEstimate;
    result.dtAccepted = dt;
    result.dtNext = nextDistributedRDPKTimeStep(
        dt, errorEstimate, adaptiveTimeOptions_);
    if (std::isfinite(errorEstimate) &&
        errorEstimate <= 1.0) {
      state.localSolution() = std::move(current);
      fsalFirst = std::move(fsalLast);
      fsalTime = time + dt;
      hasFsal = true;
      return result;
    }

    if (dt <=
        adaptiveTimeOptions_.minTimeStep *
            (1.0 +
             100.0 * std::numeric_limits<double>::epsilon())) {
      throw std::runtime_error(
          "Distributed RDPK3SpFSAL49 error estimate remains above "
          "tolerance at minimum dt.");
    }
    dt = result.dtNext;
  }

  throw std::runtime_error(
      "Distributed RDPK3SpFSAL49 exceeded the maximum number of "
      "rejected attempts.");
}

Field2D DistributedAdaptiveDGSolver2D::transferRefinedOwnedSolution(
    const DistributedAdaptiveAMRState2D& oldState,
    const ElementGeometryCache2D& newOwnedGeometry,
    const DistributedLeafDirectory2D& inheritedDirectory) const {
  if (inheritedDirectory.numLocalLeaves() == 0) {
    return {};
  }
  Field2D transferred(spatial_.numVariables(), spatial_.numNodesPerElement(),
                      inheritedDirectory.numLocalLeaves());
  for (int variable = 0; variable < transferred.numVars(); ++variable) {
    transferred.var(variable).setConstant(
        std::numeric_limits<double>::quiet_NaN());
  }
  const DistributedLeafDirectory2D& oldDirectory = oldState.directory();
  const ElementGeometryCache2D& oldElements =
      oldState.localMesh().ownedGeometry();

  for (const DistributedLeafRecord2D& newLeaf :
       inheritedDirectory.localRecords()) {
    CellId2D ancestor = newLeaf.cell;
    while (!oldDirectory.contains(ancestor) && !ancestor.isRoot()) {
      ancestor = ancestor.parent().value();
    }
    if (!oldDirectory.contains(ancestor) ||
        oldDirectory.ownerOf(ancestor) != rank_) {
      throw std::logic_error(
          "Distributed AMR refinement did not retain the source owner.");
    }
    const int oldLocal = oldDirectory.localIndex(ancestor);
    const int newLocal = newLeaf.ownerLocalIndex;

    if (ancestor == newLeaf.cell) {
      for (int variable = 0; variable < spatial_.numVariables(); ++variable) {
        transferred.var(variable).col(newLocal) =
            oldState.localSolution().var(variable).col(oldLocal);
      }
      continue;
    }

    const Eigen::ArrayXd oldDenominator =
        rootReferenceJacobianScale(ancestor) *
        oldElements.jacobian.col(oldLocal).array();
    const Eigen::ArrayXd newDenominator =
        rootReferenceJacobianScale(newLeaf.cell) *
        newOwnedGeometry.jacobian.col(newLocal).array();
    if (!(oldDenominator > 0.0).all() ||
        !oldDenominator.isFinite().all() ||
        !(newDenominator > 0.0).all() ||
        !newDenominator.isFinite().all()) {
      throw std::invalid_argument(
          "Distributed conservative AMR transfer requires positive finite "
          "Jacobians.");
    }
    for (int variable = 0; variable < spatial_.numVariables(); ++variable) {
      const Eigen::VectorXd weightedAncestor =
          (oldDenominator *
           oldState.localSolution()
               .var(variable)
               .col(oldLocal)
               .array())
              .matrix();
      const Eigen::VectorXd weightedDescendant =
          transfer_.prolongFromAncestor(weightedAncestor, ancestor,
                                        newLeaf.cell);
      transferred.var(variable).col(newLocal) =
          (weightedDescendant.array() / newDenominator).matrix();
    }
  }
  validateLocalField(transferred, inheritedDirectory,
                     spatial_.numVariables(),
                     spatial_.numNodesPerElement(),
                     "Distributed AMR refinement transfer");
  return transferred;
}

Field2D DistributedAdaptiveDGSolver2D::transferCoarsenedOwnedSolution(
    const Field2D& gatheredRefinedSolution,
    const ElementGeometryCache2D& refinedOwnedGeometry,
    const DistributedLeafDirectory2D& gatheredRefinedDirectory,
    const ElementGeometryCache2D& coarsenedOwnedGeometry,
    const DistributedLeafDirectory2D& coarsenedDirectory) const {
  if (coarsenedDirectory.numLocalLeaves() == 0) {
    return {};
  }
  Field2D transferred(spatial_.numVariables(), spatial_.numNodesPerElement(),
                      coarsenedDirectory.numLocalLeaves());
  for (int variable = 0; variable < transferred.numVars(); ++variable) {
    transferred.var(variable).setConstant(
        std::numeric_limits<double>::quiet_NaN());
  }
  for (const DistributedLeafRecord2D& newLeaf :
       coarsenedDirectory.localRecords()) {
    const int newLocal = newLeaf.ownerLocalIndex;
    if (gatheredRefinedDirectory.contains(newLeaf.cell)) {
      if (!gatheredRefinedDirectory.owns(newLeaf.cell)) {
        throw std::logic_error(
            "Distributed coarsening changed an unchanged leaf owner.");
      }
      const int oldLocal =
          gatheredRefinedDirectory.localIndex(newLeaf.cell);
      for (int variable = 0; variable < spatial_.numVariables(); ++variable) {
        transferred.var(variable).col(newLocal) =
            gatheredRefinedSolution.var(variable).col(oldLocal);
      }
      continue;
    }

    const std::array<CellId2D, 4> children = {
        newLeaf.cell.child(QuadChild2D::kLowerLeft),
        newLeaf.cell.child(QuadChild2D::kLowerRight),
        newLeaf.cell.child(QuadChild2D::kUpperLeft),
        newLeaf.cell.child(QuadChild2D::kUpperRight)};
    for (const CellId2D& child : children) {
      if (!gatheredRefinedDirectory.contains(child) ||
          !gatheredRefinedDirectory.owns(child)) {
        throw std::logic_error(
            "Distributed coarsening did not gather a complete sibling "
            "family on the parent owner.");
      }
    }

    const Eigen::ArrayXd parentDenominator =
        rootReferenceJacobianScale(newLeaf.cell) *
        coarsenedOwnedGeometry.jacobian.col(newLocal).array();
    if (!(parentDenominator > 0.0).all() ||
        !parentDenominator.isFinite().all()) {
      throw std::invalid_argument(
          "Distributed conservative restriction requires a positive finite "
          "parent Jacobian.");
    }
    for (int variable = 0; variable < spatial_.numVariables(); ++variable) {
      std::array<Eigen::VectorXd, 4> weightedChildren;
      for (int childIndex = 0; childIndex < 4; ++childIndex) {
        const CellId2D& child =
            children[static_cast<std::size_t>(childIndex)];
        const int childLocal = gatheredRefinedDirectory.localIndex(child);
        const Eigen::ArrayXd childDenominator =
            rootReferenceJacobianScale(child) *
            refinedOwnedGeometry.jacobian
                .col(childLocal)
                .array();
        if (!(childDenominator > 0.0).all() ||
            !childDenominator.isFinite().all()) {
          throw std::invalid_argument(
              "Distributed conservative restriction requires positive "
              "finite child Jacobians.");
        }
        weightedChildren[static_cast<std::size_t>(childIndex)] =
            (childDenominator *
             gatheredRefinedSolution
                 .var(variable)
                 .col(childLocal)
                 .array())
                .matrix();
      }
      const Eigen::VectorXd weightedParent =
          transfer_.restrictFromChildren(weightedChildren);
      transferred.var(variable).col(newLocal) =
          (weightedParent.array() / parentDenominator).matrix();
    }
  }
  validateLocalField(transferred, coarsenedDirectory,
                     spatial_.numVariables(),
                     spatial_.numNodesPerElement(),
                     "Distributed AMR coarsening transfer");
  return transferred;
}

DistributedAdaptiveDGSolver2D::AdaptationResult2D
DistributedAdaptiveDGSolver2D::adaptOnce(
    DistributedAdaptiveAMRState2D& state, double time,
    std::size_t acceptedSteps,
    const DistributedAdaptiveAMRControllerFunction2D& controller,
    bool allowCoarsening, bool applyCoarseningDelay,
    ConsecutiveAMRCoarseningDelay2D& coarseningDelay) const {
  const std::vector<AMRDecision> decisions =
      controller(state, time, acceptedSteps);
  bool locallyValid =
      decisions.size() == state.directory().localRecords().size();
  if (locallyValid) {
    for (const AMRDecision decision : decisions) {
      locallyValid = locallyValid && isValidAMRDecision(decision);
    }
  }
  if (!allRanksTrue(locallyValid, communicator_)) {
    throw std::invalid_argument(
        "Distributed AMR controller decisions must be valid and aligned "
        "with locally owned leaves.");
  }

  // This is the single replicated ownership publication for the AMR
  // transaction. It is discarded after the new local directory is published.
  const DistributedLeafCatalog2D currentCatalog =
      gatherDistributedLeafCatalog2D(state.directory(), communicator_);

  std::vector<CellId2D> localLeafCells;
  localLeafCells.reserve(state.directory().localRecords().size());
  for (const DistributedLeafRecord2D& record :
       state.directory().localRecords()) {
    localLeafCells.push_back(record.cell);
  }

  // Each stable Cell ID's streak is advanced only by its current owner. The
  // compact active history is then synchronized so a later repartition can
  // move responsibility without losing the streak.
  std::vector<std::pair<CellId2D, std::size_t>> localHistory;
  for (const auto& entry : coarseningDelay.snapshot()) {
    if (state.directory().owns(entry.first)) {
      localHistory.push_back(entry);
    }
  }
  ConsecutiveAMRCoarseningDelay2D localCoarseningDelay(
      coarseningDelay.requiredConsecutiveRequests());
  localCoarseningDelay.restore(localHistory, localLeafCells);
  AMRCoarseningDelayResult2D delayed = localCoarseningDelay.filter(
      localLeafCells, decisions,
      allowCoarsening && applyCoarseningDelay);
  coarseningDelay.restore(
      gatherCoarseningDelayHistory(localCoarseningDelay.snapshot(), size_,
                                   communicator_),
      globalLeafCells(currentCatalog));

  AdaptationResult2D result;
  result.controllerRequestedCoarsenedLeaves =
      allReduceSizeSum(delayed.controllerRequestedCoarsenedLeaves.size(),
                       communicator_);
  result.delayedCoarsenedLeaves =
      allReduceSizeSum(delayed.delayedCoarsenedLeaves.size(), communicator_);

  std::vector<CellId2D> localRefinementRequests;
  for (std::size_t local = 0; local < decisions.size(); ++local) {
    const CellId2D& cell = state.directory().localRecords()[local].cell;
    if (requestsRefinement(decisions[local]) &&
        cell.level() < amrConfig_.maxLevel) {
      localRefinementRequests.push_back(cell);
    }
  }
  std::vector<CellId2D> localCoarseningRequests;
  if (allowCoarsening) {
    for (std::size_t local = 0; local < delayed.decisions.size();
         ++local) {
      if (requestsCoarsening(delayed.decisions[local])) {
        localCoarseningRequests.push_back(localLeafCells[local]);
      }
    }
  }
  const DistributedCoarseningCoordinationResult2D coarseningRequests =
      twoToOneBalancer_.coordinateCoarseningRequests(
          currentCatalog, state.directory(), localCoarseningRequests);

  const DistributedBoundaryBalanceResult2D boundaryBalance =
      state.amrBoundaryExchange().completeRefinementRequests(
          state.localMesh().connectivity(), localRefinementRequests,
          amrConfig_.maxLevel);
  const DistributedBalancedRefinementResult2D balanced =
      twoToOneBalancer_.refineOwnedLocallyBalanced(
          currentCatalog, state.directory(),
          boundaryBalance.requestedRefinedParents,
          boundaryBalance.balanceRefinedParents,
          boundaryBalance.balanceIterations,
          boundaryBalance.exchangeRounds,
          amrConfig_.maxLevel);
  result.requestedRefinedParents =
      balanced.numGlobalRequestedRefinedParents;
  result.balanceRefinedParents =
      balanced.numGlobalBalanceRefinedParents;
  result.requestedCoarsenedLeaves =
      coarseningRequests.numGlobalRequestedLeaves;
  const AdaptiveLeafLayout2D refinedLayout(
      state.numRoots(), balanced.leafCells);

  std::vector<CellId2D> candidateParents;
  for (const CellId2D& parent :
       coarseningRequests.completeFamilyParents) {
    if (parent.level() < amrConfig_.minLevel) {
      continue;
    }
    const std::array<CellId2D, 4> children = {
        parent.child(QuadChild2D::kLowerLeft),
        parent.child(QuadChild2D::kLowerRight),
        parent.child(QuadChild2D::kUpperLeft),
        parent.child(QuadChild2D::kUpperRight)};
    const bool completeLeafFamily =
        std::all_of(children.begin(), children.end(),
                    [&refinedLayout](const CellId2D& child) {
                      return refinedLayout.contains(child);
                    });
    if (completeLeafFamily) {
      candidateParents.push_back(parent);
    }
  }
  result.candidateCoarsenedParents = candidateParents.size();

  AdaptiveLeafLayout2D stagedLayout = refinedLayout;
  BalancedCoarseningResult2D coarsening;
  if (!candidateParents.empty()) {
    coarsening = connectivityBuilder_.coarsenBalanced(
        stagedLayout, candidateParents, amrConfig_.minLevel);
  }
  result.coarsenedParents = coarsening.coarsenedParents.size();
  result.skippedCoarsenedParents = coarsening.skippedParents.size();
  result.meshChanged =
      balanced.meshChanged() || !coarsening.coarsenedParents.empty();
  if (!result.meshChanged) {
    return result;
  }

  const DistributedLeafCatalog2D inheritedCatalog(
      refinedLayout, size_, balanced.ownerRanks);
  QuadForestConnectivity2D refinedConnectivity =
      buildRankLocalConnectivity(
          connectivityBuilder_, refinedLayout, inheritedCatalog, rank_);
  auto inheritedDirectory =
      std::make_unique<DistributedLeafDirectory2D>(
          inheritedCatalog, refinedConnectivity, rank_, size_);
  auto inheritedLocalMesh =
      std::make_unique<DistributedAdaptiveMeshStorage2D>(
          *rootMesh_, spatial_.reference(), transfer_,
          refinedConnectivity, *inheritedDirectory);
  Field2D refinedLocalSolution = transferRefinedOwnedSolution(
      state, inheritedLocalMesh->ownedGeometry(), *inheritedDirectory);

  std::unique_ptr<QuadForestConnectivity2D> stagedConnectivity;
  std::unique_ptr<DistributedLeafDirectory2D> stagedDirectory;
  std::unique_ptr<DistributedAdaptiveMeshStorage2D> stagedLocalMesh;
  Field2D stagedLocalSolution;

  if (coarsening.coarsenedParents.empty()) {
    stagedConnectivity =
        std::make_unique<QuadForestConnectivity2D>(
            std::move(refinedConnectivity));
    stagedDirectory = std::move(inheritedDirectory);
    stagedLocalMesh = std::move(inheritedLocalMesh);
    stagedLocalSolution = std::move(refinedLocalSolution);
  } else {
    std::vector<int> gatherOwners = balanced.ownerRanks;
    for (const CellId2D& parent : coarsening.coarsenedParents) {
      const std::array<CellId2D, 4> children = {
          parent.child(QuadChild2D::kLowerLeft),
          parent.child(QuadChild2D::kLowerRight),
          parent.child(QuadChild2D::kUpperLeft),
          parent.child(QuadChild2D::kUpperRight)};
      int parentOwner = size_;
      for (const CellId2D& child : children) {
        parentOwner =
            std::min(parentOwner, inheritedCatalog.ownerOf(child));
      }
      if (parentOwner < 0 || parentOwner >= size_) {
        throw std::logic_error(
            "Distributed coarsening could not select a parent owner.");
      }
      for (const CellId2D& child : children) {
        const int globalIndex = inheritedCatalog.globalIndex(child);
        gatherOwners[static_cast<std::size_t>(globalIndex)] = parentOwner;
      }
    }

    DistributedMortonLoadBalanceResult2D gathered =
        loadBalancer_.migrateToOwners(
            refinedLayout, *inheritedDirectory, refinedLocalSolution,
            gatherOwners);
    result.ownershipChanged =
        result.ownershipChanged || gathered.ownershipChanged();
    result.migratedLeaves += static_cast<std::size_t>(
        gathered.statistics.migratedLeaves);
    result.migratedWeight += gathered.statistics.migratedWeight;
    const DistributedLeafCatalog2D gatheredCatalog(
        refinedLayout, size_, gathered.ownerRanks);
    const QuadForestConnectivity2D gatheredConnectivity =
        buildRankLocalConnectivity(
            connectivityBuilder_, refinedLayout, gatheredCatalog, rank_);
    auto gatheredDirectory =
        std::make_unique<DistributedLeafDirectory2D>(
            gatheredCatalog, gatheredConnectivity, rank_, size_);
    const DistributedAdaptiveMeshStorage2D gatheredLocalMesh(
        *rootMesh_, spatial_.reference(), transfer_, gatheredConnectivity,
        *gatheredDirectory);

    const AdaptiveLeafLayout2D& coarsenedLayout = stagedLayout;
    std::vector<int> coarsenedOwners;
    coarsenedOwners.reserve(
        static_cast<std::size_t>(coarsenedLayout.numElements()));
    for (const CellId2D& leaf : coarsenedLayout.leafCells()) {
      if (gatheredCatalog.contains(leaf)) {
        coarsenedOwners.push_back(gatheredCatalog.ownerOf(leaf));
        continue;
      }
      const std::array<CellId2D, 4> children = {
          leaf.child(QuadChild2D::kLowerLeft),
          leaf.child(QuadChild2D::kLowerRight),
          leaf.child(QuadChild2D::kUpperLeft),
          leaf.child(QuadChild2D::kUpperRight)};
      const int parentOwner = gatheredCatalog.ownerOf(children[0]);
      for (const CellId2D& child : children) {
        if (gatheredCatalog.ownerOf(child) != parentOwner) {
          throw std::logic_error(
              "Distributed coarsening sibling gather is inconsistent.");
        }
      }
      coarsenedOwners.push_back(parentOwner);
    }
    const DistributedLeafCatalog2D coarsenedCatalog(
        coarsenedLayout, size_, std::move(coarsenedOwners));
    stagedConnectivity =
        std::make_unique<QuadForestConnectivity2D>(
            buildRankLocalConnectivity(
                connectivityBuilder_, coarsenedLayout,
                coarsenedCatalog, rank_));
    stagedDirectory =
        std::make_unique<DistributedLeafDirectory2D>(
            coarsenedCatalog,
            *stagedConnectivity, rank_, size_);
    stagedLocalMesh =
        std::make_unique<DistributedAdaptiveMeshStorage2D>(
            *rootMesh_, spatial_.reference(), transfer_,
            *stagedConnectivity, *stagedDirectory);
    stagedLocalSolution = transferCoarsenedOwnedSolution(
        gathered.localField, gatheredLocalMesh.ownedGeometry(),
        *gatheredDirectory, stagedLocalMesh->ownedGeometry(),
        *stagedDirectory);
  }

  std::vector<CellId2D> refinedParents =
      balanced.requestedRefinedParents;
  refinedParents.insert(refinedParents.end(),
                        balanced.balanceRefinedParents.begin(),
                        balanced.balanceRefinedParents.end());
  stageHook_->applyAfterAMRTransfer(
      spatial_, state.localSolution(), state.localMesh().ownedGeometry(),
      state.directory(), stagedLocalSolution,
      stagedLocalMesh->ownedGeometry(), *stagedDirectory,
      refinedParents, coarsening.coarsenedParents);
  // The transfer-specific hook preserves a shared parent mean for refined
  // sibling groups. Follow it with a full-field pass so unchanged leaves and
  // leaves that passed through the coarsening gather migration are also
  // validated before any optional repartitioning.
  stageHook_->apply(spatial_, stagedLocalSolution,
                    stagedLocalMesh->ownedGeometry(), *stagedDirectory);

  if (amrConfig_.dynamicLoadBalancing) {
    DistributedMortonLoadBalanceResult2D loadBalance;
    if (amrConfig_.weightedLoadBalancingEnabled()) {
      const std::vector<double> localLeafWeights =
          makeTopologyWeightedLeafCosts2D(
              *stagedDirectory, *stagedConnectivity,
              amrConfig_.loadBalanceRemoteFaceWeight,
              amrConfig_.loadBalanceMortarWeight);
      loadBalance = loadBalancer_.rebalanceAndMigrate(
          stagedLayout, *stagedDirectory, stagedLocalSolution,
          localLeafWeights);
    } else {
      loadBalance = loadBalancer_.rebalanceAndMigrate(
          stagedLayout, *stagedDirectory, stagedLocalSolution);
    }
    stagedLocalSolution = std::move(loadBalance.localField);
    result.ownershipChanged =
        result.ownershipChanged || loadBalance.ownershipChanged();
    result.migratedLeaves += static_cast<std::size_t>(
        loadBalance.statistics.migratedLeaves);
    result.migratedWeight += loadBalance.statistics.migratedWeight;
    result.loadWeightImbalanceBefore =
        loadBalance.statistics.maximumToAverageWeightBefore;
    result.loadWeightImbalanceAfter =
        loadBalance.statistics.maximumToAverageWeightAfter;
    const DistributedLeafCatalog2D rebalancedCatalog(
        stagedLayout, size_, std::move(loadBalance.ownerRanks));
    stagedConnectivity =
        std::make_unique<QuadForestConnectivity2D>(
            buildRankLocalConnectivity(
                connectivityBuilder_, stagedLayout,
                rebalancedCatalog, rank_));
    stagedDirectory =
        std::make_unique<DistributedLeafDirectory2D>(
            rebalancedCatalog, *stagedConnectivity, rank_, size_);
    stagedLocalMesh =
        std::make_unique<DistributedAdaptiveMeshStorage2D>(
            *rootMesh_, spatial_.reference(), transfer_,
            *stagedConnectivity, *stagedDirectory);
    // Migration is expected to be bitwise state preserving. Reapply the
    // equation-specific stage hook after rebuilding owner-local geometry so
    // an incomplete or corrupted payload cannot reach the next CFL/RHS call.
    stageHook_->apply(spatial_, stagedLocalSolution,
                      stagedLocalMesh->ownedGeometry(), *stagedDirectory);
  }

  validateLocalField(stagedLocalSolution, *stagedDirectory,
                     spatial_.numVariables(),
                     spatial_.numNodesPerElement(),
                     "Distributed adaptive staged state");
  auto finalTraceExchange =
      std::make_unique<AdaptiveMPITraceExchangeCache2D>(
          *stagedDirectory, spatial_.reference(), communicator_);

  state.publish(stagedLayout, *stagedConnectivity,
                std::move(stagedDirectory), std::move(stagedLocalMesh),
                std::move(stagedLocalSolution),
                std::move(finalTraceExchange));

  // Refinement and coarsening replace stable leaf IDs. Drop streaks attached
  // to leaves that disappeared in this transaction immediately, rather than
  // waiting for the next controller evaluation to rebuild owner-local
  // history. This keeps a checkpoint written directly after AMR consistent
  // with the newly published leaf set.
  std::vector<std::pair<CellId2D, std::size_t>> activeHistory;
  for (const auto& entry : coarseningDelay.snapshot()) {
    if (stagedLayout.contains(entry.first)) {
      activeHistory.push_back(entry);
    }
  }
  coarseningDelay.restore(activeHistory, stagedLayout.leafCells());
  return result;
}

DistributedAdaptiveAMRCycleResult2D
DistributedAdaptiveDGSolver2D::adaptSteadyStateOnce(
    DistributedAdaptiveAMRState2D& state, double pseudoTime,
    std::size_t nonlinearIteration,
    const DistributedAdaptiveAMRControllerFunction2D& controller,
    bool allowCoarsening, bool applyCoarseningDelay,
    std::vector<std::pair<CellId2D, std::size_t>>&
        coarseningDelayHistory) const {
  if (!controller) {
    throw std::invalid_argument(
        "Steady-state AMR requires a nonempty controller.");
  }
  if (!std::isfinite(pseudoTime)) {
    throw std::invalid_argument(
        "Steady-state AMR requires a finite pseudo-time.");
  }

  ConsecutiveAMRCoarseningDelay2D coarseningDelay(
      static_cast<std::size_t>(amrConfig_.coarseningDelay));
  if (coarseningDelayHistory.empty()) {
    coarseningDelay.reset();
  } else {
    const DistributedLeafCatalog2D catalog =
        gatherDistributedLeafCatalog2D(
            state.directory(), communicator_);
    coarseningDelay.restore(
        coarseningDelayHistory, globalLeafCells(catalog));
  }

  const AdaptationResult2D internal = adaptOnce(
      state, pseudoTime, nonlinearIteration, controller,
      allowCoarsening, applyCoarseningDelay, coarseningDelay);
  coarseningDelayHistory = coarseningDelay.snapshot();

  DistributedAdaptiveAMRCycleResult2D result;
  result.meshChanged = internal.meshChanged;
  result.ownershipChanged = internal.ownershipChanged;
  result.requestedRefinedParents =
      internal.requestedRefinedParents;
  result.balanceRefinedParents =
      internal.balanceRefinedParents;
  result.controllerRequestedCoarsenedLeaves =
      internal.controllerRequestedCoarsenedLeaves;
  result.delayedCoarsenedLeaves =
      internal.delayedCoarsenedLeaves;
  result.requestedCoarsenedLeaves =
      internal.requestedCoarsenedLeaves;
  result.candidateCoarsenedParents =
      internal.candidateCoarsenedParents;
  result.coarsenedParents = internal.coarsenedParents;
  result.skippedCoarsenedParents =
      internal.skippedCoarsenedParents;
  result.migratedLeaves = internal.migratedLeaves;
  result.migratedWeight = internal.migratedWeight;
  result.loadWeightImbalanceBefore =
      internal.loadWeightImbalanceBefore;
  result.loadWeightImbalanceAfter =
      internal.loadWeightImbalanceAfter;
  return result;
}

DistributedAdaptiveSolveStatistics2D
DistributedAdaptiveDGSolver2D::solveHyperbolicWithCfl(
    DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
    double cfl, DistributedAdaptiveAMRControllerFunction2D controller,
    DistributedAdaptiveSolveObserverFunction2D observer,
    const DistributedAdaptiveSolveStart2D& start,
    DistributedAdaptiveSolveTerminationFunction2D termination,
    std::size_t terminationInterval) const {
  return solveWithCfl(
      state, t0, tEnd, cfl, 0.0, false, std::move(controller),
      std::move(observer), start, std::move(termination),
      terminationInterval);
}

DistributedAdaptiveSolveStatistics2D
DistributedAdaptiveDGSolver2D::solveNavierStokesWithCfl(
    DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
    double cfl, double cflParabolic,
    DistributedAdaptiveAMRControllerFunction2D controller,
    DistributedAdaptiveSolveObserverFunction2D observer,
    const DistributedAdaptiveSolveStart2D& start,
    DistributedAdaptiveSolveTerminationFunction2D termination,
    std::size_t terminationInterval) const {
  if (!parabolic_) {
    throw std::logic_error(
        "Distributed adaptive Navier-Stokes solve requires a "
        "parabolic operator.");
  }
  return solveWithCfl(
      state, t0, tEnd, cfl, cflParabolic, true,
      std::move(controller), std::move(observer), start,
      std::move(termination), terminationInterval);
}

DistributedAdaptiveSolveStatistics2D
DistributedAdaptiveDGSolver2D::solveWithCfl(
    DistributedAdaptiveAMRState2D& state, double t0, double tEnd,
    double cfl, double cflParabolic, bool includeParabolic,
    DistributedAdaptiveAMRControllerFunction2D controller,
    DistributedAdaptiveSolveObserverFunction2D observer,
    const DistributedAdaptiveSolveStart2D& start,
    DistributedAdaptiveSolveTerminationFunction2D termination,
    std::size_t terminationInterval) const {
  if (!std::isfinite(t0) || !std::isfinite(tEnd) || tEnd < t0) {
    throw std::invalid_argument(
        "Distributed adaptive solve requires finite tEnd >= t0.");
  }
  if (!(cfl > 0.0) || !std::isfinite(cfl)) {
    throw std::invalid_argument(
        "Distributed adaptive solve requires finite cfl > 0.");
  }
  if (includeParabolic &&
      (!(cflParabolic > 0.0) ||
       !std::isfinite(cflParabolic))) {
    throw std::invalid_argument(
        "Distributed adaptive Navier-Stokes solve requires finite "
        "cflParabolic > 0.");
  }
  if (termination && terminationInterval == 0) {
    throw std::invalid_argument(
        "Distributed adaptive solve termination interval must be positive.");
  }

  DistributedAdaptiveSolveStatistics2D statistics;
  statistics.acceptedStepsAtStart = start.acceptedSteps;
  statistics.acceptedStepsAtEnd = start.acceptedSteps;
  statistics.finalTime = t0;
  statistics.meshRevisionBefore = state.meshRevision();
  statistics.meshRevisionAfter = state.meshRevision();
  ConsecutiveAMRCoarseningDelay2D coarseningDelay(
      static_cast<std::size_t>(amrConfig_.coarseningDelay));
  if (start.coarseningDelayHistory.empty()) {
    coarseningDelay.reset();
  } else {
    // Nonempty restored history is a restart transaction; validate it against
    // a temporary catalog without making that catalog persistent.
    const DistributedLeafCatalog2D restartCatalog =
        gatherDistributedLeafCatalog2D(state.directory(), communicator_);
    coarseningDelay.restore(start.coarseningDelayHistory,
                            globalLeafCells(restartCatalog));
  }

  const auto accumulateAdaptation =
      [&](const AdaptationResult2D& result) {
        statistics.totalRequestedRefinedParents +=
            result.requestedRefinedParents;
        statistics.totalBalanceRefinedParents +=
            result.balanceRefinedParents;
        statistics.totalControllerRequestedCoarsenedLeaves +=
            result.controllerRequestedCoarsenedLeaves;
        statistics.totalDelayedCoarsenedLeaves +=
            result.delayedCoarsenedLeaves;
        statistics.totalRequestedCoarsenedLeaves +=
            result.requestedCoarsenedLeaves;
        statistics.totalCandidateCoarsenedParents +=
            result.candidateCoarsenedParents;
        statistics.totalCoarsenedParents += result.coarsenedParents;
        statistics.totalSkippedCoarsenedParents +=
            result.skippedCoarsenedParents;
        statistics.totalMigratedLeaves += result.migratedLeaves;
        statistics.totalMigratedWeight += result.migratedWeight;
        statistics.maximumLoadWeightImbalanceBefore = std::max(
            statistics.maximumLoadWeightImbalanceBefore,
            result.loadWeightImbalanceBefore);
        statistics.maximumLoadWeightImbalanceAfter = std::max(
            statistics.maximumLoadWeightImbalanceAfter,
            result.loadWeightImbalanceAfter);
        if (result.meshChanged) {
          ++statistics.meshChangingAdaptationCycles;
          ++statistics.communicationCacheRebuilds;
        }
        if (result.ownershipChanged) {
          ++statistics.ownershipChangingAdaptationCycles;
        }
      };

  if (controller && amrConfig_.adaptInitialCondition &&
      start.runInitialConditionAdaptation) {
    statistics.initialAdaptationConverged = false;
    const int maximumInitialCycles = std::max(10, amrConfig_.maxLevel + 1);
    for (int cycle = 0; cycle < maximumInitialCycles; ++cycle) {
      ++statistics.initialAdaptationCycles;
      ++statistics.controllerEvaluations;
      const AdaptationResult2D result = adaptOnce(
          state, t0, start.acceptedSteps, controller,
          !amrConfig_.adaptInitialConditionOnlyRefine, false,
          coarseningDelay);
      accumulateAdaptation(result);
      if (!result.meshChanged) {
        statistics.initialAdaptationConverged = true;
        break;
      }
    }
  }

  if (observer) {
    DistributedAdaptiveSolveObservation2D initial;
    initial.time = t0;
    initial.acceptedSteps = start.acceptedSteps;
    initial.initialState = true;
    initial.finalState = t0 == tEnd;
    initial.amrEvaluated = statistics.initialAdaptationCycles > 0;
    initial.meshChanged =
        state.meshRevision() != statistics.meshRevisionBefore;
    initial.requiredConsecutiveCoarseningRequests =
        coarseningDelay.requiredConsecutiveRequests();
    initial.loadWeightImbalanceBefore =
        statistics.maximumLoadWeightImbalanceBefore;
    initial.loadWeightImbalanceAfter =
        statistics.maximumLoadWeightImbalanceAfter;
    observer(state, initial);
  }

  double time = t0;
  const bool useAdaptiveRDPK3SpFSAL49 =
      timeScheme_ ==
      DistributedAdaptiveTimeScheme2D::kRDPK3SpFSAL49Adaptive;
  double adaptiveCandidateDt =
      adaptiveTimeOptions_.maxTimeStep;
  Field2D fsalFirst;
  bool hasFsal = false;
  double fsalTime = 0.0;
  std::uint64_t fsalMeshRevision = state.meshRevision();
  while (time < tEnd) {
    const double globalCflDt =
        includeParabolic
            ? estimateNavierStokesDt(
                  state, cfl, cflParabolic)
            : estimateHyperbolicDt(state, cfl);
    if (!(globalCflDt > 0.0) && !std::isinf(globalCflDt)) {
      throw std::runtime_error(
          "Distributed adaptive global CFL produced a non-positive or NaN "
          "time step.");
    }
    const double remaining = tEnd - time;
    const double requestedDt =
        useAdaptiveRDPK3SpFSAL49
            ? std::min(
                  {globalCflDt, adaptiveCandidateDt, remaining})
            : std::min(globalCflDt, remaining);
    if (!(requestedDt > 0.0) || !std::isfinite(requestedDt)) {
      throw std::runtime_error(
          "Distributed adaptive solver could not form a finite time step.");
    }

    if (statistics.acceptedSteps ==
            std::numeric_limits<std::size_t>::max() ||
        start.acceptedSteps >
            std::numeric_limits<std::size_t>::max() -
                statistics.acceptedSteps - 1) {
      throw std::overflow_error(
          "Distributed adaptive accepted-step counter overflowed.");
    }
    const std::size_t attemptedStep =
        start.acceptedSteps + statistics.acceptedSteps + 1;
    double dt = requestedDt;
    int rejectedAttempts = 0;
    int stepRhsEvaluations = 0;
    double errorEstimate = 0.0;
    double nextSuggestedStepSize = requestedDt;
    if (useAdaptiveRDPK3SpFSAL49) {
      if (fsalMeshRevision != state.meshRevision()) {
        hasFsal = false;
        fsalFirst = {};
        fsalTime = 0.0;
        fsalMeshRevision = state.meshRevision();
        adaptiveCandidateDt =
            adaptiveTimeOptions_.maxTimeStep;
        ++statistics.adaptiveFsalResets;
      }
      const RDPK3SpFSAL49StepResult2D step =
          advanceOneAdaptiveRDPK3SpFSAL49Step(
              state, time, requestedDt, attemptedStep,
              includeParabolic, fsalFirst, hasFsal, fsalTime);
      dt = step.dtAccepted;
      adaptiveCandidateDt = step.dtNext;
      rejectedAttempts = std::max(0, step.attempts - 1);
      stepRhsEvaluations = step.rhsEvaluations;
      errorEstimate = step.errorEstimate;
      nextSuggestedStepSize = step.dtNext;
    } else {
      advanceOneStep(
          state, time, dt, attemptedStep, includeParabolic);
      stepRhsEvaluations =
          timeScheme_ ==
                  DistributedAdaptiveTimeScheme2D::kForwardEuler
              ? 1
              : ((timeScheme_ ==
                          DistributedAdaptiveTimeScheme2D::kSSPRK54 ||
                  timeScheme_ ==
                      DistributedAdaptiveTimeScheme2D::
                          kCarpenterKennedy2N54)
                     ? 5
                     : 3);
    }
    statistics.rejectedSteps +=
        static_cast<std::size_t>(rejectedAttempts);
    statistics.rhsEvaluations +=
        static_cast<std::size_t>(stepRhsEvaluations);
    statistics.lastErrorEstimate = errorEstimate;
    statistics.nextSuggestedStepSize =
        nextSuggestedStepSize;
    const bool finalStep = dt == remaining;
    time = finalStep ? tEnd : time + dt;
    ++statistics.acceptedSteps;
    statistics.acceptedStepsAtEnd =
        start.acceptedSteps + statistics.acceptedSteps;
    statistics.finalTime = time;
    statistics.lastAcceptedStepSize = dt;
    if (statistics.acceptedSteps == 1) {
      statistics.minimumAcceptedStepSize = dt;
      statistics.maximumAcceptedStepSize = dt;
    } else {
      statistics.minimumAcceptedStepSize =
          std::min(statistics.minimumAcceptedStepSize, dt);
      statistics.maximumAcceptedStepSize =
          std::max(statistics.maximumAcceptedStepSize, dt);
    }

    DistributedAdaptiveSolveObservation2D observation;
    observation.time = time;
    observation.stepSize = dt;
    observation.acceptedSteps = statistics.acceptedStepsAtEnd;
    observation.rejectedAttempts = rejectedAttempts;
    observation.rhsEvaluations = stepRhsEvaluations;
    observation.errorEstimate = errorEstimate;
    observation.nextSuggestedStepSize =
        nextSuggestedStepSize;
    observation.finalState = finalStep;
    observation.requiredConsecutiveCoarseningRequests =
        coarseningDelay.requiredConsecutiveRequests();

    bool terminationRequested = false;
    const bool evaluateTermination =
        termination &&
        (finalStep ||
         statistics.acceptedStepsAtEnd % terminationInterval == 0);
    if (evaluateTermination) {
      observation.terminationConditionEvaluated = true;
      ++statistics.terminationConditionEvaluations;
      const bool localDecision = termination(state, observation);
      const bool globalDecision =
          agreedCollectiveDecision(localDecision, communicator_);
      terminationRequested = !finalStep && globalDecision;
      observation.terminationRequested = terminationRequested;
      if (terminationRequested) {
        observation.finalState = true;
        statistics.stoppedByTerminationCondition = true;
      }
    }

    bool amrEvaluated = false;
    AdaptationResult2D adaptation;
    if (controller && !finalStep && !terminationRequested &&
        amrConfig_.runtimeAdaptationEnabled() &&
        statistics.acceptedStepsAtEnd %
                static_cast<std::size_t>(amrConfig_.interval) ==
            0) {
      ++statistics.runtimeAdaptationCycles;
      ++statistics.controllerEvaluations;
      amrEvaluated = true;
      adaptation = adaptOnce(state, time, statistics.acceptedStepsAtEnd,
                             controller, true, true,
                             coarseningDelay);
      accumulateAdaptation(adaptation);
      if (useAdaptiveRDPK3SpFSAL49 &&
          (adaptation.meshChanged ||
           adaptation.ownershipChanged)) {
        hasFsal = false;
        fsalFirst = {};
        fsalTime = 0.0;
        fsalMeshRevision = state.meshRevision();
        adaptiveCandidateDt =
            adaptiveTimeOptions_.maxTimeStep;
        ++statistics.adaptiveFsalResets;
      }
    }

    if (observer) {
      observation.amrEvaluated = amrEvaluated;
      observation.meshChanged = adaptation.meshChanged;
      observation.ownershipChanged = adaptation.ownershipChanged;
      observation.requiredConsecutiveCoarseningRequests =
          coarseningDelay.requiredConsecutiveRequests();
      observation.controllerRequestedCoarsenedLeaves =
          adaptation.controllerRequestedCoarsenedLeaves;
      observation.delayedCoarsenedLeaves =
          adaptation.delayedCoarsenedLeaves;
      observation.coarsenedParents = adaptation.coarsenedParents;
      observation.loadWeightImbalanceBefore =
          adaptation.loadWeightImbalanceBefore;
      observation.loadWeightImbalanceAfter =
          adaptation.loadWeightImbalanceAfter;
      observer(state, observation);
    }
    if (terminationRequested) {
      break;
    }
  }

  statistics.meshRevisionAfter = state.meshRevision();
  statistics.coarseningDelayHistory = coarseningDelay.snapshot();
  return statistics;
}

}  // namespace dgsem
