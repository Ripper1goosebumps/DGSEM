#include "dgsem/time/3d/time_integrator_3d.hpp"

#include "dgsem/core/3d/mpi_interface_exchange_3d.hpp"
#include "dgsem/core/3d/static_local_mesh_3d.hpp"
#include "dgsem/operators/3d/spatial_operator_3d.hpp"
#include "dgsem/equations/3d/nonconservative_equation_3d.hpp"
#include "dgsem/limiters/3d/pressure_equilibrium_positivity_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"

#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace dgsem {
namespace {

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

void validateStep(double time, double dt, const char* context) {
  if (!std::isfinite(time)) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite time.");
  }
  if (!std::isfinite(dt) || !(dt > 0.0)) {
    throw std::invalid_argument(std::string(context) +
                                " requires finite dt > 0.");
  }
}

void validateStage(const DGSpatialOperator3D& spatial,const Field3D& u) {
  if(u.numVars()!=spatial.numVariables() || u.numNodesPerElement()!=spatial.numNodesPerElement() ||
      u.numElements()!=spatial.numElements()) throw std::invalid_argument("PE3D stage shape mismatch.");
  for(int v=0;v<u.numVars();++v) if(!u.var(v).allFinite()) throw std::runtime_error("Nonfinite PE3D RK stage.");
}
void validateMPIStep(const DGSpatialOperator3D& spatial,const Field3D& u,double time,double dt,
    const StaticLocalMesh3D& local,const MPIInterfaceExchangeCache3D& exchange) {
  if(!dynamic_cast<const NonconservativeEquation3D*>(&spatial.equation())) return;
  const auto comm=exchange.communicator();
  mpiCollectiveTry(comm,"PE3D MPI time-step validation",[&] {
    validateStep(time,dt,"PE3D MPI step");validateStage(spatial,u);exchange.validateFor(local,spatial.reference());
    if(local.meshPtr().get()!=&spatial.mesh() || !std::isfinite(time+dt) || !(time+dt>time))
      throw std::invalid_argument("PE3D step: mesh mismatch or non-advancing time.");
  });
  for(double value:{time,dt}) {
    const double minimum=mpiAllReduceMin(value,comm),maximum=mpiAllReduceMax(value,comm);
    if(minimum!=maximum) throw std::invalid_argument("PE3D time/dt must agree on all MPI ranks.");
  }
}
void applyMPIStage(const DGSpatialOperator3D& spatial,const HyperbolicStageHook3D& hook,Field3D& u,MPI_Comm comm) {
  if(!dynamic_cast<const NonconservativeEquation3D*>(&spatial.equation())) { hook.applyWithMPI(spatial,u,comm);return; }
  mpiCollectiveTry(comm,"PE3D stage input",[&] { validateStage(spatial,u); });
  if(const auto* sequence=dynamic_cast<const SequentialHyperbolicStageHook3D*>(&hook)) {
    for(const auto& child:sequence->hooks()) applyMPIStage(spatial,*child,u,comm);
    return;
  }
  bool positive=false,other=false;
  try {
    mpiCollectiveTry(comm,"PE3D stage hook",[&] {
      try { hook.applyWithMPI(spatial,u,comm);validateStage(spatial,u); }
      catch(const HyperbolicPositivityFailure3D&) { positive=true;throw; }
      catch(...) { other=true;throw; }
    });
  } catch(const std::exception& error) {
    const double anyOther=mpiAllReduceMax(other ? 1.:0.,comm),anyPositive=mpiAllReduceMax(positive ? 1.:0.,comm);
    if(!anyOther && anyPositive) throw PressureEquilibriumPositivityFailure3D(error.what());
    throw;
  }
}

}  // namespace

void HyperbolicStageHook3D::applyWithMPI(
    const DGSpatialOperator3D& spatial, Field3D& state,
    MPI_Comm communicator) const {
  (void)communicator;
  apply(spatial, state);
}

void NoOpHyperbolicStageHook3D::apply(
    const DGSpatialOperator3D& spatial, Field3D& state) const {
  (void)spatial;
  (void)state;
}

void HyperbolicTimeIntegrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double dt) const {
  static const NoOpHyperbolicStageHook3D noOpStageHook{};
  stepHyperbolic(spatial, state, 0.0, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt) const {
  static const NoOpHyperbolicStageHook3D noOpStageHook{};
  stepHyperbolic(spatial, state, time, dt, noOpStageHook);
}

void HyperbolicTimeIntegrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double dt,
    const HyperbolicStageHook3D& stageHook) const {
  stepHyperbolic(spatial, state, 0.0, dt, stageHook);
}

void HyperbolicTimeIntegrator3D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const StaticLocalMesh3D& localMesh,
    const HyperbolicStageHook3D& stageHook, MPI_Comm communicator) const {
  const MPIInterfaceExchangeCache3D exchangeCache(
      localMesh, spatial.reference(), communicator);
  stepHyperbolicWithMPIInterfaceFaces(
      spatial, state, time, dt, localMesh, stageHook, exchangeCache);
}

void RK1Integrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const HyperbolicStageHook3D& stageHook) const {
  validateStep(time, dt, "RK1Integrator3D::stepHyperbolic");
  state += dt * spatial.computeHyperbolicRHS(state, time);
  stageHook.apply(spatial, state);
}

void RK1Integrator3D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const StaticLocalMesh3D& localMesh,
    const HyperbolicStageHook3D& stageHook,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchangeCache);
  validateStep(time, dt,
               "RK1Integrator3D::stepHyperbolicWithMPIInterfaceFaces");
  state += dt * spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
                    state, time, localMesh, exchangeCache);
  applyMPIStage(spatial,stageHook,state,exchangeCache.communicator());
}

void RK4Integrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const HyperbolicStageHook3D& stageHook) const {
  validateStep(time, dt, "RK4Integrator3D::stepHyperbolic");
  const Field3D k1 = spatial.computeHyperbolicRHS(state, time);
  Field3D firstStage = state + 0.5 * dt * k1;
  stageHook.apply(spatial, firstStage);
  const Field3D k2 =
      spatial.computeHyperbolicRHS(firstStage, time + 0.5 * dt);
  Field3D secondStage = state + 0.5 * dt * k2;
  stageHook.apply(spatial, secondStage);
  const Field3D k3 =
      spatial.computeHyperbolicRHS(secondStage, time + 0.5 * dt);
  Field3D thirdStage = state + dt * k3;
  stageHook.apply(spatial, thirdStage);
  const Field3D k4 = spatial.computeHyperbolicRHS(thirdStage, time + dt);
  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  stageHook.apply(spatial, state);
}

void RK4Integrator3D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const StaticLocalMesh3D& localMesh,
    const HyperbolicStageHook3D& stageHook,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchangeCache);
  validateStep(time, dt,
               "RK4Integrator3D::stepHyperbolicWithMPIInterfaceFaces");
  const auto rhs = [&](const Field3D& input, double rhsTime) {
    return spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        input, rhsTime, localMesh, exchangeCache);
  };
  const Field3D k1 = rhs(state, time);
  Field3D firstStage = state + 0.5 * dt * k1;
  applyMPIStage(spatial,stageHook,firstStage,exchangeCache.communicator());
  const Field3D k2 = rhs(firstStage, time + 0.5 * dt);
  Field3D secondStage = state + 0.5 * dt * k2;
  applyMPIStage(spatial,stageHook,secondStage,exchangeCache.communicator());
  const Field3D k3 = rhs(secondStage, time + 0.5 * dt);
  Field3D thirdStage = state + dt * k3;
  applyMPIStage(spatial,stageHook,thirdStage,exchangeCache.communicator());
  const Field3D k4 = rhs(thirdStage, time + dt);
  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
  applyMPIStage(spatial,stageHook,state,exchangeCache.communicator());
}

void SSPRK3Integrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const HyperbolicStageHook3D& stageHook) const {
  validateStep(time, dt, "SSPRK3Integrator3D::stepHyperbolic");
  const Field3D initial = state;
  Field3D firstStage =
      initial + dt * spatial.computeHyperbolicRHS(initial, time);
  stageHook.apply(spatial, firstStage);
  Field3D secondStage =
      0.75 * initial +
      0.25 *
          (firstStage +
           dt * spatial.computeHyperbolicRHS(firstStage, time + dt));
  stageHook.apply(spatial, secondStage);
  Field3D thirdStage =
      (1.0 / 3.0) * initial +
      (2.0 / 3.0) *
          (secondStage +
           dt * spatial.computeHyperbolicRHS(secondStage,
                                              time + 0.5 * dt));
  stageHook.apply(spatial, thirdStage);
  state = std::move(thirdStage);
}

void SSPRK3Integrator3D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const StaticLocalMesh3D& localMesh,
    const HyperbolicStageHook3D& stageHook,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchangeCache);
  validateStep(time, dt,
               "SSPRK3Integrator3D::stepHyperbolicWithMPIInterfaceFaces");
  const auto rhs = [&](const Field3D& input, double rhsTime) {
    return spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        input, rhsTime, localMesh, exchangeCache);
  };
  const Field3D initial = state;
  Field3D firstStage = initial + dt * rhs(initial, time);
  applyMPIStage(spatial,stageHook,firstStage,exchangeCache.communicator());
  Field3D secondStage =
      0.75 * initial +
      0.25 * (firstStage + dt * rhs(firstStage, time + dt));
  applyMPIStage(spatial,stageHook,secondStage,exchangeCache.communicator());
  Field3D thirdStage =
      (1.0 / 3.0) * initial +
      (2.0 / 3.0) *
          (secondStage + dt * rhs(secondStage, time + 0.5 * dt));
  applyMPIStage(spatial,stageHook,thirdStage,exchangeCache.communicator());
  state = std::move(thirdStage);
}

void SSPRK54Integrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const HyperbolicStageHook3D& stageHook) const {
  validateStep(time, dt, "SSPRK54Integrator3D::stepHyperbolic");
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

  const Field3D initial = state;
  Field3D secondStage =
      initial + beta10 * dt * spatial.computeHyperbolicRHS(initial, time);
  stageHook.apply(spatial, secondStage);
  secondStage =
      alpha20 * initial + alpha21 * secondStage +
      beta21 * dt *
          spatial.computeHyperbolicRHS(secondStage, time + c1 * dt);
  stageHook.apply(spatial, secondStage);
  Field3D thirdStage =
      alpha30 * initial + alpha32 * secondStage +
      beta32 * dt *
          spatial.computeHyperbolicRHS(secondStage, time + c2 * dt);
  stageHook.apply(spatial, thirdStage);
  const Field3D thirdRhs =
      spatial.computeHyperbolicRHS(thirdStage, time + c3 * dt);
  Field3D fourthStage = alpha40 * initial + alpha43 * thirdStage +
                        beta43 * dt * thirdRhs;
  stageHook.apply(spatial, fourthStage);
  Field3D fifthStage =
      alpha52 * secondStage + alpha53 * thirdStage +
      beta53 * dt * thirdRhs + alpha54 * fourthStage +
      beta54 * dt *
          spatial.computeHyperbolicRHS(fourthStage, time + c4 * dt);
  stageHook.apply(spatial, fifthStage);
  state = std::move(fifthStage);
}

void SSPRK54Integrator3D::stepHyperbolicWithMPIInterfaceFaces(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const StaticLocalMesh3D& localMesh,
    const HyperbolicStageHook3D& stageHook,
    const MPIInterfaceExchangeCache3D& exchangeCache) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchangeCache);
  validateStep(time, dt,
               "SSPRK54Integrator3D::stepHyperbolicWithMPIInterfaceFaces");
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
  const auto rhs = [&](const Field3D& input, double rhsTime) {
    return spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        input, rhsTime, localMesh, exchangeCache);
  };

  const Field3D initial = state;
  Field3D secondStage = initial + beta10 * dt * rhs(initial, time);
  applyMPIStage(spatial,stageHook,secondStage,exchangeCache.communicator());
  secondStage = alpha20 * initial + alpha21 * secondStage +
                beta21 * dt * rhs(secondStage, time + c1 * dt);
  applyMPIStage(spatial,stageHook,secondStage,exchangeCache.communicator());
  Field3D thirdStage = alpha30 * initial + alpha32 * secondStage +
                       beta32 * dt * rhs(secondStage, time + c2 * dt);
  applyMPIStage(spatial,stageHook,thirdStage,exchangeCache.communicator());
  const Field3D thirdRhs = rhs(thirdStage, time + c3 * dt);
  Field3D fourthStage = alpha40 * initial + alpha43 * thirdStage +
                        beta43 * dt * thirdRhs;
  applyMPIStage(spatial,stageHook,fourthStage,exchangeCache.communicator());
  Field3D fifthStage =
      alpha52 * secondStage + alpha53 * thirdStage +
      beta53 * dt * thirdRhs + alpha54 * fourthStage +
      beta54 * dt * rhs(fourthStage, time + c4 * dt);
  applyMPIStage(spatial,stageHook,fifthStage,exchangeCache.communicator());
  state = std::move(fifthStage);
}

void CarpenterKennedy2N54Integrator3D::stepHyperbolic(
    const DGSpatialOperator3D& spatial, Field3D& state, double time,
    double dt, const HyperbolicStageHook3D& stageHook) const {
  validateStep(time, dt,
               "CarpenterKennedy2N54Integrator3D::stepHyperbolic");
  Field3D residual = Field3D::zerosLike(state);
  for (std::size_t stage = 0; stage < kCarpenterKennedy2N54A.size();
       ++stage) {
    const Field3D rhs = spatial.computeHyperbolicRHS(
        state, time + kCarpenterKennedy2N54C[stage] * dt);
    state.assertCompatible(rhs, "CarpenterKennedy2N54Integrator3D RHS");
    for (int variable = 0; variable < state.numVars(); ++variable) {
      residual.var(variable) =
          rhs.var(variable) -
          kCarpenterKennedy2N54A[stage] * residual.var(variable);
      state.var(variable) +=
          kCarpenterKennedy2N54B[stage] * dt * residual.var(variable);
    }
    stageHook.apply(spatial, state);
  }
}

void CarpenterKennedy2N54Integrator3D::
    stepHyperbolicWithMPIInterfaceFaces(
        const DGSpatialOperator3D& spatial, Field3D& state, double time,
        double dt, const StaticLocalMesh3D& localMesh,
        const HyperbolicStageHook3D& stageHook,
        const MPIInterfaceExchangeCache3D& exchangeCache) const {
  validateMPIStep(spatial,state,time,dt,localMesh,exchangeCache);
  validateStep(
      time, dt,
      "CarpenterKennedy2N54Integrator3D::"
      "stepHyperbolicWithMPIInterfaceFaces");
  Field3D residual = Field3D::zerosLike(state);
  for (std::size_t stage = 0; stage < kCarpenterKennedy2N54A.size();
       ++stage) {
    const Field3D rhs = spatial.computeHyperbolicRHSWithMPIInterfaceFaces(
        state, time + kCarpenterKennedy2N54C[stage] * dt, localMesh,
        exchangeCache);
    state.assertCompatible(
        rhs, "CarpenterKennedy2N54Integrator3D MPI RHS");
    for (int variable = 0; variable < state.numVars(); ++variable) {
      residual.var(variable) =
          rhs.var(variable) -
          kCarpenterKennedy2N54A[stage] * residual.var(variable);
      state.var(variable) +=
          kCarpenterKennedy2N54B[stage] * dt * residual.var(variable);
    }
    applyMPIStage(spatial,stageHook,state,exchangeCache.communicator());
  }
}

}  // namespace dgsem
