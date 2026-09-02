#include "dgsem/time/2d/time_integrator_2d.hpp"

#include "dgsem/core/2d/mpi_interface_exchange_2d.hpp"
#include "dgsem/operators/2d/hyperbolic_parabolic_operator_2d.hpp"
#include "dgsem/operators/2d/spatial_operator_2d.hpp"
#include "dgsem/core/2d/static_local_mesh_2d.hpp"
#include "dgsem/utils/mpi_environment.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace dgsem {

namespace {

constexpr int kRDPK3SpFSAL49StagesAfterFirst = 8;
constexpr int kRDPK3SpFSAL49Order = 3;

constexpr std::array<double, 5> kCarpenterKennedy2N54A = {
    0.0,
    567301805773.0 / 1357537059087.0,
    2404267990393.0 / 2016746695238.0,
    3550918686646.0 / 2091501179385.0,
    1275806237668.0 / 842570457699.0};
constexpr std::array<double, 5> kCarpenterKennedy2N54B = {
    1432997174477.0 / 9575080441755.0,
    5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0,
    3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};
constexpr std::array<double, 5> kCarpenterKennedy2N54C = {
    0.0,
    1432997174477.0 / 9575080441755.0,
    2526269341429.0 / 6820363962896.0,
    2006345519317.0 / 3224310063776.0,
    2802321613138.0 / 2924317926251.0};

template <typename RhsEvaluator, typename StageHook>
void carpenterKennedy2N54Step(Field2D& state, double time, double dt,
                              RhsEvaluator&& rhs,
                              StageHook&& applyStageHook) {
  if (!(dt > 0.0) || !std::isfinite(dt)) {
    throw std::invalid_argument(
        "CarpenterKennedy2N54Integrator2D requires finite dt > 0.");
  }

  // Trixi.jl SimpleAlgorithm2N update:
  //   residual = rhs - a_i * residual
  //   state   += b_i * dt * residual
  // The spatial operator currently returns its RHS by value, so rhsState is
  // a transient field in addition to the two persistent 2N registers.
  Field2D residual = Field2D::zerosLike(state);
  for (std::size_t stage = 0; stage < kCarpenterKennedy2N54A.size(); ++stage) {
    const Field2D rhsState =
        rhs(state, time + kCarpenterKennedy2N54C[stage] * dt);
    state.assertCompatible(rhsState, "CarpenterKennedy2N54 RHS");
    for (int variable = 0; variable < state.numVars(); ++variable) {
      residual.var(variable) =
          rhsState.var(variable) -
          kCarpenterKennedy2N54A[stage] * residual.var(variable);
      state.var(variable) +=
          kCarpenterKennedy2N54B[stage] * dt * residual.var(variable);
    }
    applyStageHook(state);
  }
}

struct RDPK3SpFSAL49Tableau2D {
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> gamma1;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> gamma2;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> gamma3;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> delta;
  double beta1;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> beta;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> c;
  double bhat1;
  std::array<double, kRDPK3SpFSAL49StagesAfterFirst> bhat;
  double bhatFsal;
};

const RDPK3SpFSAL49Tableau2D& rdpk3SpFsal49Tableau() {
  static const RDPK3SpFSAL49Tableau2D table = {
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

void validateRDPK3SpFSAL49OptionsImpl(
    const RDPK3SpFSAL49Options2D& options) {
  if (!std::isfinite(options.absoluteTolerance) ||
      options.absoluteTolerance <= 0.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 absoluteTolerance must be positive.");
  }
  if (!std::isfinite(options.relativeTolerance) ||
      options.relativeTolerance <= 0.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 relativeTolerance must be positive.");
  }
  if (!std::isfinite(options.minTimeStep) || options.minTimeStep <= 0.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 minTimeStep must be positive.");
  }
  if (options.maxTimeStep <= 0.0 ||
      options.maxTimeStep < options.minTimeStep) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 maxTimeStep must be positive and >= minTimeStep.");
  }
  if (!std::isfinite(options.safetyFactor) || options.safetyFactor <= 0.0 ||
      options.safetyFactor >= 1.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 safetyFactor must be in (0, 1).");
  }
  if (!std::isfinite(options.minFactor) || options.minFactor <= 0.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 minFactor must be positive.");
  }
  if (!std::isfinite(options.maxFactor) ||
      options.maxFactor < options.minFactor) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 maxFactor must be finite and >= minFactor.");
  }
  if (options.maxAttempts < 1) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 maxAttempts must be positive.");
  }
}

bool sameStepTime(double lhs, double rhs) {
  const double scale = std::max({1.0, std::abs(lhs), std::abs(rhs)});
  return std::abs(lhs - rhs) <=
         100.0 * std::numeric_limits<double>::epsilon() * scale;
}

double clampTimeStep(double dt, const RDPK3SpFSAL49Options2D& options) {
  return std::min(std::max(dt, options.minTimeStep), options.maxTimeStep);
}

double nextAdaptiveTimeStep(double dt, double errorEstimate,
                            const RDPK3SpFSAL49Options2D& options) {
  double factor = options.minFactor;
  if (std::isfinite(errorEstimate) && errorEstimate > 0.0) {
    factor = options.safetyFactor *
             std::pow(errorEstimate,
                      -1.0 / static_cast<double>(kRDPK3SpFSAL49Order + 1));
    factor = std::min(std::max(factor, options.minFactor),
                      options.maxFactor);
  } else if (errorEstimate == 0.0) {
    factor = options.maxFactor;
  }
  return clampTimeStep(dt * factor, options);
}

void assignScaled(Field2D& out, double alpha, const Field2D& field) {
  out.assertCompatible(field, "assignScaled");
  for (int var = 0; var < out.numVars(); ++var) {
    out.var(var) = alpha * field.var(var);
  }
}

void assignLinear2(Field2D& out, double a, const Field2D& x,
                   double b, const Field2D& y) {
  x.assertCompatible(y, "assignLinear2");
  out.assertCompatible(x, "assignLinear2");
  for (int var = 0; var < out.numVars(); ++var) {
    out.var(var) = a * x.var(var) + b * y.var(var);
  }
}

void assignLinear4(Field2D& out, double a, const Field2D& x,
                   double b, const Field2D& y, double c,
                   const Field2D& z, double d, const Field2D& w) {
  x.assertCompatible(y, "assignLinear4");
  x.assertCompatible(z, "assignLinear4");
  x.assertCompatible(w, "assignLinear4");
  out.assertCompatible(x, "assignLinear4");
  for (int var = 0; var < out.numVars(); ++var) {
    out.var(var) = a * x.var(var) + b * y.var(var) +
                   c * z.var(var) + d * w.var(var);
  }
}

void addScaledInPlace(Field2D& out, double alpha, const Field2D& field) {
  out.assertCompatible(field, "addScaledInPlace");
  for (int var = 0; var < out.numVars(); ++var) {
    out.var(var) += alpha * field.var(var);
  }
}

double weightedRmsErrorNorm(const Field2D& error, const Field2D& previous,
                            const Field2D& current,
                            const RDPK3SpFSAL49Options2D& options,
                            MPI_Comm communicator) {
  error.assertCompatible(previous, "weightedRmsErrorNorm");
  error.assertCompatible(current, "weightedRmsErrorNorm");

  double localSquareSum = 0.0;
  double localDofCount = 0.0;
  for (int var = 0; var < error.numVars(); ++var) {
    const Eigen::MatrixXd& err = error.var(var);
    const Eigen::MatrixXd& prev = previous.var(var);
    const Eigen::MatrixXd& curr = current.var(var);
    for (int element = 0; element < err.cols(); ++element) {
      for (int node = 0; node < err.rows(); ++node) {
        const double scale =
            options.absoluteTolerance +
            options.relativeTolerance *
                std::max(std::abs(prev(node, element)),
                         std::abs(curr(node, element)));
        const double residual = err(node, element) / scale;
        localSquareSum += residual * residual;
        localDofCount += 1.0;
      }
    }
  }

  const double globalSquareSum =
      mpiAllReduceSum(localSquareSum, communicator);
  const double globalDofCount = mpiAllReduceSum(localDofCount, communicator);
  if (globalDofCount <= 0.0) {
    throw std::runtime_error("RDPK3SpFSAL49 error norm has no degrees of "
                             "freedom.");
  }
  return std::sqrt(globalSquareSum / globalDofCount);
}

template <typename RhsEvaluator>
RDPK3SpFSAL49StepResult2D adaptiveRDPK3SpFSAL49Step(
    const RDPK3SpFSAL49Options2D& options, Field2D& fsalFirst,
    bool& hasFsal, double& fsalTime, Field2D& state, double time,
    double requestedDt, MPI_Comm communicator, RhsEvaluator&& rhs) {
  if (!std::isfinite(requestedDt) || requestedDt <= 0.0) {
    throw std::invalid_argument(
        "RDPK3SpFSAL49 step requires a positive time step.");
  }

  RDPK3SpFSAL49StepResult2D result;
  if (!hasFsal || !sameStepTime(fsalTime, time)) {
    fsalFirst = rhs(state, time);
    hasFsal = true;
    fsalTime = time;
    ++result.rhsEvaluations;
  }

  const Field2D previous = state;
  const RDPK3SpFSAL49Tableau2D& table = rdpk3SpFsal49Tableau();
  double dt = std::min(requestedDt, options.maxTimeStep);

  for (int attempt = 1; attempt <= options.maxAttempts; ++attempt) {
    result.attempts = attempt;

    Field2D tmp = previous;
    Field2D current = Field2D::zerosLike(previous);
    assignLinear2(current, 1.0, tmp, table.beta1 * dt, fsalFirst);

    Field2D error = Field2D::zerosLike(previous);
    assignScaled(error, table.bhat1 * dt, fsalFirst);

    for (int stage = 0; stage < kRDPK3SpFSAL49StagesAfterFirst; ++stage) {
      const Field2D k = rhs(current, time + table.c[stage] * dt);
      ++result.rhsEvaluations;
      addScaledInPlace(tmp, table.delta[stage], current);

      Field2D updated = Field2D::zerosLike(previous);
      assignLinear4(updated, table.gamma1[stage], current,
                    table.gamma2[stage], tmp, table.gamma3[stage],
                    previous, table.beta[stage] * dt, k);
      current = std::move(updated);
      addScaledInPlace(error, table.bhat[stage] * dt, k);
    }

    Field2D fsalLast = rhs(current, time + dt);
    ++result.rhsEvaluations;
    addScaledInPlace(error, table.bhatFsal * dt, fsalLast);

    const double errorEstimate =
        weightedRmsErrorNorm(error, previous, current, options, communicator);
    result.errorEstimate = errorEstimate;
    result.dtAccepted = dt;
    result.dtNext = nextAdaptiveTimeStep(dt, errorEstimate, options);
    if (std::isfinite(errorEstimate) && errorEstimate <= 1.0) {
      state = std::move(current);
      fsalFirst = std::move(fsalLast);
      fsalTime = time + dt;
      hasFsal = true;
      return result;
    }

    if (dt <= options.minTimeStep *
                  (1.0 + 100.0 * std::numeric_limits<double>::epsilon())) {
      throw std::runtime_error(
          "RDPK3SpFSAL49 error estimate remains above tolerance at min dt.");
    }
    dt = result.dtNext;
  }

  throw std::runtime_error(
      "RDPK3SpFSAL49 exceeded the maximum number of rejected attempts.");
}

}  // namespace

void RDPK3SpFSAL49Options2D::validate() const {
  validateRDPK3SpFSAL49OptionsImpl(*this);
}

void NoOpHyperbolicStageHook2D::apply(const DGSpatialOperator2D& spatial,
                                      Field2D& state) const {
  (void)spatial;
  (void)state;
}

void HyperbolicStageHook2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);
  applyWithMPIInterfaceFaces(spatial, state, localMesh, exchangeCache);
}

void HyperbolicStageHook2D::applyWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state,
    const StaticLocalMesh2D& localMesh,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  (void)localMesh;
  (void)exchangeCache;
  apply(spatial, state);
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state,
                                                double dt) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolic(spatial, state, 0.0, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state, double time,
                                                double dt) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolic(spatial, state, time, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                                Field2D& state, double dt,
                                                const HyperbolicStageHook2D& stageHook) const {
  stepHyperbolic(spatial, state, 0.0, dt, stageHook);
}

void HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  static const NoOpHyperbolicStageHook2D noOpStageHook;
  stepHyperbolicWithMPIInterfaceFaces(spatial, state, time, dt, localMesh,
                                      noOpStageHook, communicator);
}

void HyperbolicTimeIntegrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  stepHyperbolicWithMPIInterfaceFaces(
      spatial, state, time, dt, localMesh, stageHook,
      exchangeCache.communicator());
}

void RK1Integrator2D::stepHyperbolic(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK1Integrator2D::stepHyperbolic requires dt > 0.");
  }
  state += dt * spatial.computeHyperbolicRHS(state, time);
  stageHook.apply(spatial, state);
}

void RK1Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  stepHyperbolicWithMPIInterfaceFaces(
      spatial, state, time, dt, localMesh, stageHook, exchangeCache);
}

void RK1Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK1Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires "
        "dt > 0.");
  }
  state += dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                    state, time, localMesh, exchangeCache);
  stageHook.applyWithMPIInterfaceFaces(
      spatial, state, localMesh, exchangeCache);
}

void RK4Integrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                     Field2D& state,
                                     double time, double dt,
                                     const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("RK4Integrator2D::stepHyperbolic requires dt > 0.");
  }

  const Field2D k1 = spatial.computeHyperbolicRHS(state, time);
  Field2D u1 = state + 0.5 * dt * k1;
  stageHook.apply(spatial, u1);
  const Field2D k2 = spatial.computeHyperbolicRHS(u1, time + 0.5 * dt);
  Field2D u2 = state + 0.5 * dt * k2;
  stageHook.apply(spatial, u2);
  const Field2D k3 = spatial.computeHyperbolicRHS(u2, time + 0.5 * dt);
  Field2D u3 = state + dt * k3;
  stageHook.apply(spatial, u3);
  const Field2D k4 = spatial.computeHyperbolicRHS(u3, time + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.apply(spatial, state);
}

void RK4Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires dt > 0.");
  }

  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);
  const Field2D k1 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      state, time, localMesh, exchangeCache);
  Field2D u1 = state + 0.5 * dt * k1;
  stageHook.applyWithMPIInterfaceFaces(spatial, u1, localMesh, exchangeCache);
  const Field2D k2 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u1, time + 0.5 * dt, localMesh, exchangeCache);
  Field2D u2 = state + 0.5 * dt * k2;
  stageHook.applyWithMPIInterfaceFaces(spatial, u2, localMesh, exchangeCache);
  const Field2D k3 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u2, time + 0.5 * dt, localMesh, exchangeCache);
  Field2D u3 = state + dt * k3;
  stageHook.applyWithMPIInterfaceFaces(spatial, u3, localMesh, exchangeCache);
  const Field2D k4 = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
      u3, time + dt, localMesh, exchangeCache);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.applyWithMPIInterfaceFaces(spatial, state, localMesh,
                                       exchangeCache);
}

void SSPRK3Integrator2D::stepHyperbolic(const DGSpatialOperator2D& spatial,
                                        Field2D& state,
                                        double time, double dt,
                                        const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument("SSPRK3Integrator2D::stepHyperbolic requires dt > 0.");
  }

  const Field2D u0 = state;

  Field2D u1 = u0 + dt * spatial.computeHyperbolicRHS(u0, time);
  stageHook.apply(spatial, u1);
  Field2D u2 =
      0.75 * u0 + 0.25 * (u1 + dt * spatial.computeHyperbolicRHS(u1, time + dt));
  stageHook.apply(spatial, u2);
  Field2D u3 = (1.0 / 3.0) * u0 +
               (2.0 / 3.0) * (u2 + dt * spatial.computeHyperbolicRHS(u2, time + 0.5 * dt));
  stageHook.apply(spatial, u3);

  state = std::move(u3);
}

void SSPRK3Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires dt > 0.");
  }

  const Field2D u0 = state;
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);

  Field2D u1 =
      u0 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                    u0, time, localMesh, exchangeCache);
  stageHook.applyWithMPIInterfaceFaces(spatial, u1, localMesh, exchangeCache);
  Field2D u2 =
      0.75 * u0 +
      0.25 * (u1 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                           u1, time + dt, localMesh, exchangeCache));
  stageHook.applyWithMPIInterfaceFaces(spatial, u2, localMesh, exchangeCache);
  Field2D u3 =
      (1.0 / 3.0) * u0 +
      (2.0 / 3.0) *
          (u2 + dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                         u2, time + 0.5 * dt, localMesh, exchangeCache));
  stageHook.applyWithMPIInterfaceFaces(spatial, u3, localMesh, exchangeCache);

  state = std::move(u3);
}

void SSPRK54Integrator2D::stepHyperbolic(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const HyperbolicStageHook2D& stageHook) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK54Integrator2D::stepHyperbolic requires dt > 0.");
  }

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

  const Field2D u0 = state;
  Field2D u2 =
      u0 + beta10 * dt * spatial.computeHyperbolicRHS(u0, time);
  stageHook.apply(spatial, u2);
  u2 = alpha20 * u0 + alpha21 * u2 +
       beta21 * dt * spatial.computeHyperbolicRHS(u2, time + c1 * dt);
  stageHook.apply(spatial, u2);
  Field2D u3 = alpha30 * u0 + alpha32 * u2 +
               beta32 * dt *
                   spatial.computeHyperbolicRHS(u2, time + c2 * dt);
  stageHook.apply(spatial, u3);
  const Field2D k3 =
      spatial.computeHyperbolicRHS(u3, time + c3 * dt);
  Field2D u4 = alpha40 * u0 + alpha43 * u3 + beta43 * dt * k3;
  stageHook.apply(spatial, u4);
  Field2D u5 =
      alpha52 * u2 + alpha53 * u3 + beta53 * dt * k3 + alpha54 * u4 +
      beta54 * dt * spatial.computeHyperbolicRHS(u4, time + c4 * dt);
  stageHook.apply(spatial, u5);
  state = std::move(u5);
}

void SSPRK54Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  stepHyperbolicWithMPIInterfaceFaces(
      spatial, state, time, dt, localMesh, stageHook, exchangeCache);
}

void SSPRK54Integrator2D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const StaticLocalMesh2D& localMesh,
    const HyperbolicStageHook2D& stageHook,
    const MPIInterfaceExchangeCache2D& exchangeCache) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK54Integrator2D::stepHyperbolicWithMPIInterfaceFaces requires "
        "dt > 0.");
  }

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

  const Field2D u0 = state;
  const auto rhs = [&](const Field2D& stageState, double stageTime) {
    return spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        stageState, stageTime, localMesh, exchangeCache);
  };
  const auto applyHook = [&](Field2D& stageState) {
    stageHook.applyWithMPIInterfaceFaces(
        spatial, stageState, localMesh, exchangeCache);
  };

  Field2D u2 = u0 + beta10 * dt * rhs(u0, time);
  applyHook(u2);
  u2 = alpha20 * u0 + alpha21 * u2 +
       beta21 * dt * rhs(u2, time + c1 * dt);
  applyHook(u2);
  Field2D u3 = alpha30 * u0 + alpha32 * u2 +
               beta32 * dt * rhs(u2, time + c2 * dt);
  applyHook(u3);
  const Field2D k3 = rhs(u3, time + c3 * dt);
  Field2D u4 = alpha40 * u0 + alpha43 * u3 + beta43 * dt * k3;
  applyHook(u4);
  Field2D u5 = alpha52 * u2 + alpha53 * u3 + beta53 * dt * k3 +
               alpha54 * u4 +
               beta54 * dt * rhs(u4, time + c4 * dt);
  applyHook(u5);
  state = std::move(u5);
}

void CarpenterKennedy2N54Integrator2D::stepHyperbolic(
    const DGSpatialOperator2D& spatial, Field2D& state, double time,
    double dt, const HyperbolicStageHook2D& stageHook) const {
  const auto rhs = [&](const Field2D& stageState, double stageTime) {
    return spatial.computeHyperbolicRHS(stageState, stageTime);
  };
  const auto applyHook = [&](Field2D& stageState) {
    stageHook.apply(spatial, stageState);
  };
  carpenterKennedy2N54Step(state, time, dt, rhs, applyHook);
}

void CarpenterKennedy2N54Integrator2D::
    stepHyperbolicWithMPIInterfaceFaces(
        const DGSpatialOperator2D& spatial, Field2D& state, double time,
        double dt, const StaticLocalMesh2D& localMesh,
        const HyperbolicStageHook2D& stageHook,
        MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache2D exchangeCache(
      localMesh, spatial.reference(), communicator);
  stepHyperbolicWithMPIInterfaceFaces(
      spatial, state, time, dt, localMesh, stageHook, exchangeCache);
}

void CarpenterKennedy2N54Integrator2D::
    stepHyperbolicWithMPIInterfaceFaces(
        const DGSpatialOperator2D& spatial, Field2D& state, double time,
        double dt, const StaticLocalMesh2D& localMesh,
        const HyperbolicStageHook2D& stageHook,
        const MPIInterfaceExchangeCache2D& exchangeCache) const {
  const auto rhs = [&](const Field2D& stageState, double stageTime) {
    return spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        stageState, stageTime, localMesh, exchangeCache);
  };
  const auto applyHook = [&](Field2D& stageState) {
    stageHook.applyWithMPIInterfaceFaces(
        spatial, stageState, localMesh, exchangeCache);
  };
  carpenterKennedy2N54Step(state, time, dt, rhs, applyHook);
}

void HyperbolicParabolicTimeIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double dt) const {
  step(spatial, state, 0.0, dt);
}

void HyperbolicParabolicTimeIntegrator2D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  stepWithMPIInterfaceFaces(spatial, state, 0.0, dt, localMesh,
                            communicator);
}

void RK4HyperbolicParabolicIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4HyperbolicParabolicIntegrator2D::step requires dt > 0.");
  }

  const Field2D k1 = spatial.computeRHS(state, time);
  const Field2D k2 = spatial.computeRHS(state + 0.5 * dt * k1,
                                        time + 0.5 * dt);
  const Field2D k3 = spatial.computeRHS(state + 0.5 * dt * k2,
                                        time + 0.5 * dt);
  const Field2D k4 = spatial.computeRHS(state + dt * k3, time + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

void RK4HyperbolicParabolicIntegrator2D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "RK4HyperbolicParabolicIntegrator2D::stepWithMPIInterfaceFaces requires dt > 0.");
  }

  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);
  const Field2D k1 =
      spatial.computeRHSWithMPIInterfaceFaces(state, time, localMesh,
                                              exchangeCache);
  const Field2D k2 = spatial.computeRHSWithMPIInterfaceFaces(
      state + 0.5 * dt * k1, time + 0.5 * dt, localMesh, exchangeCache);
  const Field2D k3 = spatial.computeRHSWithMPIInterfaceFaces(
      state + 0.5 * dt * k2, time + 0.5 * dt, localMesh, exchangeCache);
  const Field2D k4 = spatial.computeRHSWithMPIInterfaceFaces(
      state + dt * k3, time + dt, localMesh, exchangeCache);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

void SSPRK3HyperbolicParabolicIntegrator2D::step(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3HyperbolicParabolicIntegrator2D::step requires dt > 0.");
  }

  const Field2D u0 = state;
  const Field2D u1 = u0 + dt * spatial.computeRHS(u0, time);
  const Field2D u2 =
      0.75 * u0 + 0.25 * (u1 + dt * spatial.computeRHS(u1, time + dt));
  state = (1.0 / 3.0) * u0 +
          (2.0 / 3.0) *
              (u2 + dt * spatial.computeRHS(u2, time + 0.5 * dt));
}

void SSPRK3HyperbolicParabolicIntegrator2D::stepWithMPIInterfaceFaces(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt, const StaticLocalMesh2D& localMesh,
    MPI_Comm communicator) const {
  if (dt <= 0.0) {
    throw std::invalid_argument(
        "SSPRK3HyperbolicParabolicIntegrator2D::stepWithMPIInterfaceFaces requires dt > 0.");
  }

  const Field2D u0 = state;
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);
  const Field2D u1 =
      u0 + dt * spatial.computeRHSWithMPIInterfaceFaces(
                    u0, time, localMesh, exchangeCache);
  const Field2D u2 =
      0.75 * u0 +
      0.25 * (u1 + dt * spatial.computeRHSWithMPIInterfaceFaces(
                           u1, time + dt, localMesh, exchangeCache));
  state =
      (1.0 / 3.0) * u0 +
      (2.0 / 3.0) *
      (u2 + dt * spatial.computeRHSWithMPIInterfaceFaces(
                         u2, time + 0.5 * dt, localMesh, exchangeCache));
}

RDPK3SpFSAL49HyperbolicParabolicIntegrator2D::
    RDPK3SpFSAL49HyperbolicParabolicIntegrator2D(
        RDPK3SpFSAL49Options2D options)
    : options_(options) {
  options_.validate();
}

void RDPK3SpFSAL49HyperbolicParabolicIntegrator2D::reset() {
  hasFsal_ = false;
  fsalFirst_ = Field2D();
  fsalTime_ = 0.0;
}

RDPK3SpFSAL49StepResult2D
RDPK3SpFSAL49HyperbolicParabolicIntegrator2D::stepAdaptive(
    const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
    double time, double dt) {
  const auto rhs = [&](const Field2D& input, double rhsTime) {
    return spatial.computeRHS(input, rhsTime);
  };
  return adaptiveRDPK3SpFSAL49Step(options_, fsalFirst_, hasFsal_,
                                   fsalTime_, state, time, dt,
                                   MPI_COMM_WORLD, rhs);
}

RDPK3SpFSAL49StepResult2D
RDPK3SpFSAL49HyperbolicParabolicIntegrator2D::
    stepAdaptiveWithMPIInterfaceFaces(
        const DGHyperbolicParabolicOperator2D& spatial, Field2D& state,
        double time, double dt, const StaticLocalMesh2D& localMesh,
        MPI_Comm communicator) {
  const MPIInterfaceExchangeCache2D exchangeCache(localMesh,
                                                  spatial.reference(),
                                                  communicator);
  const auto rhs = [&](const Field2D& input, double rhsTime) {
    return spatial.computeRHSWithMPIInterfaceFaces(input, rhsTime, localMesh,
                                                   exchangeCache);
  };
  return adaptiveRDPK3SpFSAL49Step(options_, fsalFirst_, hasFsal_,
                                   fsalTime_, state, time, dt, communicator,
                                   rhs);
}

}  // namespace dgsem
