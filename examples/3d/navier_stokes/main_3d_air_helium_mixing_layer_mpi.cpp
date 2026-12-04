#include "air_helium_mixing_options_3d.hpp"
#include "dgsem/utils/mpi_collective_guard.hpp"
#include <chrono>
#include <iostream>

namespace {
using namespace dgsem;
namespace mixing = dgsem::examples::air_helium;

void sumMatrix(Eigen::MatrixXd& values, MPI_Comm comm) {
#if DGSEM_USE_MPI
  Eigen::MatrixXd result(values.rows(), values.cols());
  if (MPI_Allreduce(values.data(), result.data(), static_cast<int>(values.size()), MPI_DOUBLE, MPI_SUM, comm) != MPI_SUCCESS)
    throw std::runtime_error("Mixing-layer profile reduction failed.");
  values = std::move(result);
#else
  (void)values; (void)comm;
#endif
}

void broadcastReference(mixing::ReferencePair& pair, const MPIEnvironment& mpi) {
#if DGSEM_USE_MPI
  int count = mpi.isRoot() ? static_cast<int>(pair.coarse.cols()) : 0;
  MPI_Bcast(&count, 1, MPI_INT, 0, mpi.communicator());
  mpiCollectiveTry(mpi.communicator(), "mixing reference receive allocation", [&] {
    if (count < 16 || count > 524288) throw std::runtime_error("Invalid reference broadcast dimensions.");
    if (!mpi.isRoot()) { pair.coarse.resize(7, count); pair.fine.resize(7, 2 * count); }
  });
  MPI_Bcast(pair.coarse.data(), 7 * count, MPI_DOUBLE, 0, mpi.communicator());
  MPI_Bcast(pair.fine.data(), 14 * count, MPI_DOUBLE, 0, mpi.communicator());
#else
  (void)pair; (void)mpi;
#endif
}

struct Statistics {
  Eigen::VectorXd integral = Eigen::VectorXd::Zero(6);
  Eigen::VectorXd minimum = Eigen::VectorXd::Constant(8, std::numeric_limits<double>::infinity());
  Eigen::VectorXd maximum = Eigen::VectorXd::Constant(8, -std::numeric_limits<double>::infinity());
  Eigen::VectorXd error = Eigen::VectorXd::Constant(10, std::numeric_limits<double>::quiet_NaN());
  Eigen::VectorXd linf = Eigen::VectorXd::Constant(10, std::numeric_limits<double>::quiet_NaN());
  Eigen::VectorXd referenceGap = Eigen::VectorXd::Constant(10, std::numeric_limits<double>::quiet_NaN());
  double volume = 0, mixingMeasure = 0, closure = 0, closureRelative = 0, maxDiffusivity = 0;
  double speciesFluxSum = 0, thetaFlux = 0, jHe = 0, heat = 0, enthalpy = 0, transverseDrift = 0;
};

Eigen::VectorXd stateAt(const Field3D& u, int q, int e) {
  Eigen::VectorXd value(u.numVars());
  for (int v = 0; v < u.numVars(); ++v) value(v) = u.var(v)(q, e);
  return value;
}

Statistics analyze(const mixing::Problem& problem, const OrthonormalLegendre3D& ref,
    const StaticLocalMesh3D& local, const Field3D& u, const ParabolicGradient3D& gradient,
    const mixing::ReferencePair* reference, MPI_Comm comm) {
  Statistics result;
  const auto& mesh = local.mesh(); const auto& eq = problem.equation();
  const auto normal = problem.parameters().normal();
  const auto initialTransverse = (problem.parameters().velocity - normal * normal.dot(problem.parameters().velocity)).eval();
  mpiCollectiveTry(comm, "mixing-layer local diagnostics", [&] {
    for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
      const auto state = stateAt(u, q, e); const auto obs = problem.observable(state);
      const auto extra = mixing::diagnostics(problem, state, stateAt(gradient.dWdx(), q, e),
          stateAt(gradient.dWdy(), q, e), stateAt(gradient.dWdz(), q, e));
      const double weight = ref.weights()(q) * mesh.jacobians()(q, e);
      result.volume += weight; result.integral += weight * state.head(6);
      result.mixingMeasure += weight * 4 * obs(6) * (1 - obs(6));
      Eigen::VectorXd bounds(8);
      bounds << obs(0), obs(4), obs(5), obs(7), obs(6), extra(2), extra(3), extra(4);
      result.minimum = result.minimum.cwiseMin(bounds); result.maximum = result.maximum.cwiseMax(bounds);
      result.closure = std::max(result.closure, std::abs(extra(1)));
      result.closureRelative = std::max(result.closureRelative, std::abs(extra(1)) / obs(4));
      result.maxDiffusivity = std::max(result.maxDiffusivity, extra(8));
      result.speciesFluxSum = std::max(result.speciesFluxSum, std::abs(extra(9)));
      result.thetaFlux = std::max(result.thetaFlux, std::abs(extra(10)));
      result.jHe = std::max(result.jHe, std::abs(extra(5)));
      result.heat = std::max(result.heat, std::abs(extra(6)));
      result.enthalpy = std::max(result.enthalpy, std::abs(extra(7)));
      const auto velocity = eq.velocity(state);
      result.transverseDrift = std::max(result.transverseDrift, (velocity - normal * normal.dot(velocity) - initialTransverse).norm());
    }
    if (reference) {
      result.error.setZero(); result.linf.setZero(); result.referenceGap.setZero();
      const OrthonormalLegendre3D analysis(2 * ref.degree() + 3);
      const auto& line = ref.lineReference();
      const Eigen::MatrixXd inverse = line.vandermonde().colPivHouseholderQr().solve(
          Eigen::MatrixXd::Identity(line.numNodes(), line.numNodes()));
      Eigen::MatrixXd p(analysis.numNodes1D(), line.numNodes());
      for (int i = 0; i < p.rows(); ++i) p.row(i) = line.evalBasis(analysis.nodes1D()(i)).transpose() * inverse;
      for (int e = 0; e < u.numElements(); ++e) {
        const auto x = mixing::tensorInterpolate(mesh.x().col(e), p);
        const auto y = mixing::tensorInterpolate(mesh.y().col(e), p);
        const auto z = mixing::tensorInterpolate(mesh.z().col(e), p);
        std::array<Eigen::VectorXd, 7> post;
        for (int v = 0; v < 7; ++v) post[v] = mixing::tensorInterpolate(u.var(v).col(e), p);
        for (int q = 0; q < analysis.numNodes(); ++q) {
          Eigen::VectorXd state(7); for (int v = 0; v < 7; ++v) state(v) = post[v](q);
          const double phase = problem.parameters().phase({x(q), y(q), z(q)});
          const auto fine = problem.observable(mixing::interpolatePeriodic(reference->fine, phase));
          const auto coarse = problem.observable(mixing::interpolatePeriodic(reference->coarse, phase));
          const auto error = (problem.observable(state) - fine).eval();
          const double weight = analysis.weights()(q) * mesh.jacobians()(0, e); // affine Cartesian geometry
          result.error.array() += weight * error.array().square();
          result.referenceGap.array() += weight * (fine - coarse).array().square();
          result.linf = result.linf.cwiseMax(error.cwiseAbs());
        }
      }
    }
  });
  result.volume = mpiAllReduceSum(result.volume, comm);
  result.mixingMeasure = mpiAllReduceSum(result.mixingMeasure, comm) / result.volume;
  for (int v = 0; v < 6; ++v) result.integral(v) = mpiAllReduceSum(result.integral(v), comm);
  for (int v = 0; v < 8; ++v) {
    result.minimum(v) = mpiAllReduceMin(result.minimum(v), comm);
    result.maximum(v) = mpiAllReduceMax(result.maximum(v), comm);
  }
  for (double* v : {&result.closure, &result.closureRelative, &result.maxDiffusivity,
                    &result.speciesFluxSum, &result.thetaFlux, &result.jHe, &result.heat,
                    &result.enthalpy, &result.transverseDrift}) *v = mpiAllReduceMax(*v, comm);
  if (reference) for (int v = 0; v < 10; ++v) {
    result.error(v) = std::sqrt(mpiAllReduceSum(result.error(v), comm) / result.volume);
    result.referenceGap(v) = std::sqrt(mpiAllReduceSum(result.referenceGap(v), comm) / result.volume);
    result.linf(v) = mpiAllReduceMax(result.linf(v), comm);
  }
  return result;
}

const std::array<const char*, 20> plotNames{{"density", "velocity_x", "velocity_y", "velocity_z",
    "pressure_theta", "temperature", "Y_He", "theta", "rho_air", "rho_helium", "pressure_EOS",
    "closure_mismatch", "mu", "kappa", "D_He", "J_He_rhs_normal", "fourier_rhs_normal",
    "diffusion_enthalpy_rhs_normal", "max_diffusivity", "total_energy"}};

Eigen::VectorXd plotValues(const mixing::Problem& problem, const Eigen::VectorXd& q,
    const Eigen::VectorXd& dx, const Eigen::VectorXd& dy, const Eigen::VectorXd& dz) {
  Eigen::VectorXd value(20);
  value << problem.observable(q), mixing::diagnostics(problem, q, dx, dy, dz).head(9), q(3);
  return value;
}

Eigen::VectorXd nodalWeights(const OrthonormalLegendre3D& ref, const Eigen::Vector3d& xi) {
  const auto& line = ref.lineReference();
  const Eigen::MatrixXd inverse = line.vandermonde().colPivHouseholderQr().solve(
      Eigen::MatrixXd::Identity(line.numNodes(), line.numNodes()));
  std::array<Eigen::RowVectorXd, 3> p;
  for (int d = 0; d < 3; ++d) p[d] = line.evalBasis(xi(d)).transpose() * inverse;
  Eigen::VectorXd weight(ref.numNodes());
  for (int k = 0; k < ref.numNodes1D(); ++k) for (int j = 0; j < ref.numNodes1D(); ++j)
    for (int i = 0; i < ref.numNodes1D(); ++i) weight(ref.volumeNodeIndex(i, j, k)) = p[0](i) * p[1](j) * p[2](k);
  return weight;
}

void writeProfile(const std::filesystem::path& path, const mixing::Problem& problem,
    const mixing::Options& c, const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local,
    const Field3D& u, const ParabolicGradient3D& gradient, int k,
    const mixing::ReferencePair& reference, bool initial, const MPIEnvironment& mpi) {
  // Each sample has exactly one owning element, even on MPI/periodic faces.
  Eigen::MatrixXd data = Eigen::MatrixXd::Zero(21, c.profilePoints);
  const auto wave = c.physical.wavevector();
  mpiCollectiveTry(mpi.communicator(), "mixing profile interpolation", [&] {
    for (int i = 0; i < c.profilePoints; ++i) {
      const double phase = double(i) / c.profilePoints;
      const Eigen::Vector3d x = c.physical.length * wave * phase / wave.squaredNorm();
      std::array<int, 3> cell; Eigen::Vector3d xi;
      for (int d = 0; d < 3; ++d) {
        const double position = x(d) / c.physical.length * k;
        cell[d] = std::min(k - 1, static_cast<int>(std::floor(position)));
        xi(d) = 2 * (position - cell[d]) - 1;
      }
      const int globalElement = cell[0] + k * (cell[1] + k * cell[2]);
      if (!local.partition().ownsGlobalElement(globalElement)) continue;
      const int element = local.localElement(globalElement);
      const auto weights = nodalWeights(ref, xi);
      Eigen::VectorXd q(7); for (int v = 0; v < 7; ++v) q(v) = weights.dot(u.var(v).col(element));
      std::array<Eigen::VectorXd, 3> derivative;
      const Field3D* fields[]{&gradient.dWdx(), &gradient.dWdy(), &gradient.dWdz()};
      for (int d = 0; d < 3; ++d) {
        derivative[d].resize(fields[d]->numVars());
        for (int v = 0; v < fields[d]->numVars(); ++v) derivative[d](v) = weights.dot(fields[d]->var(v).col(element));
      }
      data.col(i).head(20) = plotValues(problem, q, derivative[0], derivative[1], derivative[2]);
      data(20, i) = 1;
    }
  });
  sumMatrix(data, mpi.communicator());
  mpiCollectiveTry(mpi.communicator(), "mixing profile CSV", [&] {
    if (!mpi.isRoot()) return;
    if ((data.row(20).array() != 1).any()) throw std::runtime_error("Mixing profile has missing/duplicate owners.");
    std::ofstream out(path); if (!out) throw std::runtime_error("Cannot write mixing profile.");
    out << "phase,s,x,y,z";
    for (auto name : plotNames) out << ',' << name;
    for (auto name : mixing::observableNames) out << ",reference_" << name;
    for (auto name : mixing::observableNames) out << ",coarse_reference_" << name;
    out << '\n' << std::setprecision(17);
    for (int i = 0; i < c.profilePoints; ++i) {
      const double phase = double(i) / c.profilePoints;
      const Eigen::Vector3d x = c.physical.length * wave * phase / wave.squaredNorm();
      out << phase << ',' << phase * c.physical.normalPeriod() << ',' << x(0) << ',' << x(1) << ',' << x(2);
      for (int v = 0; v < 20; ++v) out << ',' << data(v, i);
      const auto fine = problem.observable(initial ? problem.initial(phase) : mixing::interpolatePeriodic(reference.fine, phase));
      const auto coarse = problem.observable(initial ? problem.initial(phase) : mixing::interpolatePeriodic(reference.coarse, phase));
      for (int v = 0; v < 10; ++v) out << ',' << fine(v);
      for (int v = 0; v < 10; ++v) out << ',' << coarse(v);
      out << '\n';
    }
    out.flush(); if (!out) throw std::runtime_error("Mixing profile write failed.");
  });
}

void historyHeader(std::ostream& out) {
  out << "sample,time,degree,mpi_ranks,num_elements_x,num_elements_y,num_elements_z,dofs,mesh_size,steps,Y_He_rms_l2_error,observed_order,expected_order,Y_He_reference_gap_rms_l2";
  for (auto name : mixing::observableNames) out << ',' << name << "_rms_l2_error," << name << "_linf_error," << name << "_reference_gap_rms_l2," << name << "_observed_order";
  for (auto name : {"rho", "pressure", "temperature", "theta", "Y_He", "mu", "kappa", "D_He"}) out << ',' << name << "_min," << name << "_max";
  for (auto name : {"momentum_x", "momentum_y", "momentum_z", "energy", "mass_air", "mass_helium"}) out << ',' << name << ',' << name << "_change";
  out << ",mass_air_relative_change,mass_helium_relative_change,energy_relative_change,mixing_measure,integral_mixing_width,closure_mismatch_linf,closure_relative_linf,species_flux_sum_linf,theta_viscous_flux_linf,J_He_rhs_linf,fourier_rhs_linf,diffusion_enthalpy_rhs_linf,transverse_velocity_drift_linf,max_diffusivity,dt_hyperbolic,dt_parabolic,dt_accepted,rejected_attempts,positivity_limited,positivity_failed,wall_time,transport,direction\n";
}

double observedOrder(double previous, double error, double ratio) {
  return previous > 1e-14 && error > 1e-14 ? std::log(previous / error) / std::log(ratio) : std::numeric_limits<double>::quiet_NaN();
}

int run(const mixing::Options& c, const MPIEnvironment& mpi) {
  const auto comm = mpi.communicator(); const mixing::Problem problem(c.physical);
  const auto output = c.output / c.physical.transport / c.physical.direction;
  mixing::ReferencePair reference; std::ofstream history;
  mpiCollectiveTry(comm, "mixing setup and independent 1D reference", [&] {
    if (!mpi.isRoot()) return;
    std::filesystem::create_directories(output);
    history.open(output / "air_helium_mixing_3d_mpi_history.csv");
    if (!history) throw std::runtime_error("Cannot create mixing history CSV.");
    historyHeader(history);
    std::cout << "DGSEM 3D air-helium variable-property mixing-layer MPI verification\n"
              << "Model        : pressure-equilibrium seven-variable NS, no manufactured source\n"
              << "Theta        : independent advection, exactly zero viscous flux; no reset\n"
              << "Transport    : " << c.physical.transport << " (SI units)\n"
              << "Gas gamma/R  : (1.4, 5/3) / (287, 2077)\n"
              << "Domain       : [0, " << mixing::decimal(c.physical.length) << "]^3 m, periodic\n"
              << "Direction    : " << c.physical.direction << ", normal = " << c.physical.normal().transpose()
              << ", normal period = " << c.physical.normalPeriod() << " m\n"
              << "Initial p/T  : " << c.physical.pressure << " Pa / " << c.physical.temperature
              << " K, relative T amplitude = " << c.physical.temperatureAmplitude << '\n'
              << "Composition  : Y_low=" << c.physical.yLow << ", Y_high=" << c.physical.yHigh
              << ", periodic tanh(cos) double layer, relative width=" << c.physical.width << '\n'
              << "Velocity     : " << c.physical.velocity.transpose() << " m/s\n";
    if (c.physical.transport == "constant") std::cout << "Coefficients : mu=" << c.physical.mu << ", kappa=" << c.physical.kappa << ", D=" << c.physical.diffusivity << '\n';
    else std::cout << "Coefficients : Chapman-Enskog mu(T,Y), kappa(T,Y), D(T,p_theta); existing 2D air/He molecular data\n";
    std::cout << "Degree/ranks : " << c.degree << " / " << mpi.size() << "\nMeshes       : ";
    for (int k : c.meshes) std::cout << k << ' ';
    std::cout << "\nTime span    : [0, " << mixing::decimal(c.physical.end) << "] s\n"
              << "Method       : " << c.form << " DG / " << c.flux << " / BR1 / " << c.integrator << '\n'
              << "CFLs         : " << c.cfl << " / " << c.cflParabolic << '\n'
              << "Error target : numerical FD4/RK4 reference, volume-normalized Y_He RMS L2; individual RMS L2/Linf retained\n"
              << "Order output : observed order versus reference and theoretical N+1, no automatic pass/fail\n"
              << "Reference gap: fine/coarse numerical-reference difference, not a rigorous error bound\n"
              << "VTK output   : " << (c.vtk ? "final VTU pieces/PVTU for each mesh" : "disabled") << '\n';
    if (c.referenceFile.empty()) {
      std::cout << "Reference    : computing " << c.referencePoints << '/' << 2 * c.referencePoints
                << " points on rank 0; use the separate 1D executable to precompute for large MPI jobs\n" << std::flush;
      reference = mixing::computeReference(problem, c.referencePoints, c.referenceCfl, c.referenceCflParabolic, c.referenceMaxSteps);
    } else {
      std::cout << "Reference    : loading " << c.referenceFile << '\n' << std::flush;
      reference = mixing::readReference(c.referenceFile, problem);
    }
    mixing::writeReference(output / "reference_1d.csv", problem, reference);
    std::cout << "Reference ready: coarse/fine points = " << reference.coarse.cols() << '/' << reference.fine.cols()
              << ", steps = " << reference.coarseSteps << '/' << reference.fineSteps
              << ", rejected_attempts = " << reference.rejected << '\n' << std::flush;
  });
  broadcastReference(reference, mpi);
  const OrthonormalLegendre3D ref(c.degree);
  Eigen::VectorXd previousErrors = Eigen::VectorXd::Zero(10); int previousK = 0;
  for (int k : c.meshes) {
    if (mpi.isRoot()) std::cout << "Starting degree " << c.degree << ", MPI ranks = " << mpi.size()
        << ", Kx = " << k << ", Ky = " << k << ", Kz = " << k
        << ", dofs = " << 7LL * ref.numNodes() * k * k * k
        << ", mesh_size = " << c.physical.length / k << " m\n" << std::flush;
    const StaticElementPartition3D partition(k, k, k, mpi.rank(), mpi.size());
    const auto local = buildStaticLocalCartesianMesh3D(0, c.physical.length, 0, c.physical.length,
        0, c.physical.length, k, k, k, ref, partition, {true, true, true});
    const MPIInterfaceExchangeCache3D exchange(local, ref, comm);
    auto eq = std::make_shared<mixing::Equation>(problem.equation());
    std::shared_ptr<HyperbolicNumericalFlux3D> flux = std::make_shared<PressureEquilibriumHLLCFlux3D>();
    if (c.flux == "rusanov") flux = std::make_shared<PressureEquilibriumRusanovFlux3D>();
    std::shared_ptr<VolumeIntegral3D> high = std::make_shared<StandardVolumeIntegral3D>();
    if (c.form == "split") high = std::make_shared<FluxDifferencingVolumeIntegral3D>(std::make_shared<PressureEquilibriumSplitVolumeFlux3D>());
    auto volume = std::make_shared<PressureEquilibriumVolumeIntegral3D>(high, c.form == "split" ?
        PressureEquilibriumThetaVolumeForm3D::kFluxDifferencingSplit : PressureEquilibriumThetaVolumeForm3D::kStandardAdvective);
    DGSpatialOperator3D hyperbolic(ref, local.meshPtr(), eq, flux, std::make_shared<HyperbolicBoundaryRegistry3D>(), volume);
    auto parabolic = std::make_shared<BR1ParabolicOperator3D>(ref, local, problem.diffusion());
    DGHyperbolicParabolicOperator3D spatial(hyperbolic, parabolic);
    std::shared_ptr<HyperbolicParabolicTimeIntegrator3D> method = std::make_shared<RK4HyperbolicParabolicIntegrator3D>();
    if (c.integrator == "ssprk3") method = std::make_shared<SSPRK3HyperbolicParabolicIntegrator3D>();
    if (c.integrator == "ck2n54") method = std::make_shared<CarpenterKennedy2N54HyperbolicParabolicIntegrator3D>();
    auto hook = std::make_shared<PressureEquilibriumPositivityHook3D>();
    DGHyperbolicParabolicSolver3D solver(spatial, method, hook);
    Field3D u(7, ref.numNodes(), local.numLocalElements());
    mpiCollectiveTry(comm, "mixing initialization", [&] {
      for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
        const auto value = problem.initial(Eigen::Vector3d(local.mesh().x()(q, e), local.mesh().y()(q, e), local.mesh().z()(q, e)));
        for (int v = 0; v < 7; ++v) u.var(v)(q, e) = value(v);
      }
    });
    const auto start = std::chrono::steady_clock::now();
    double time = 0, dtH = 0, dtV = 0, dt = 0; int steps = 0; long long rejected = 0;
    auto gradient = parabolic->computeGradientWithMPIInterfaceFaces(u, time, local, exchange);
    const auto initial = analyze(problem, ref, local, u, gradient, nullptr, comm);
    const auto report = [&](const char* sample, const Statistics& d, bool final) {
      const auto limits = hook->globalCumulativeStatistics(comm);
      const double wall = mpiAllReduceMax(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), comm);
      const double order = final && previousK ? observedOrder(previousErrors(6), d.error(6), double(k) / previousK) : std::numeric_limits<double>::quiet_NaN();
      mpiCollectiveTry(comm, "mixing history output", [&] {
        if (!mpi.isRoot()) return;
        std::cout << sample << ": time = " << mixing::decimal(time) << ", steps = " << steps << std::scientific << std::setprecision(6);
        if (final) {
          std::cout << ", Y_He RMS L2 = " << d.error(6) << ", Y_He Linf = " << d.linf(6);
          if (std::isfinite(order)) std::cout << ", order = " << std::defaultfloat << std::setprecision(7) << order << std::scientific << std::setprecision(6);
          std::cout << ", expected = " << c.degree + 1 << ", reference_gap = " << d.referenceGap(6) << ", variable_l2 = [";
          for (int v = 0; v < 10; ++v) std::cout << (v ? ", " : "") << mixing::observableNames[v] << '=' << d.error(v);
          std::cout << ']';
          if (previousK) {
            std::cout << ", variable_orders = [";
            for (int v = 0; v < 10; ++v) std::cout << (v ? ", " : "") << mixing::observableNames[v]
                << '=' << observedOrder(previousErrors(v), d.error(v), double(k) / previousK);
            std::cout << ']';
          }
        }
        std::cout << ", rho_min = " << d.minimum(0) << ", pressure_min = " << d.minimum(1)
                  << ", temperature_min = " << d.minimum(2) << ", theta_min = " << d.minimum(3)
                  << ", Y_He_range = [" << d.minimum(4) << ", " << d.maximum(4) << ']'
                  << ", mixing_width = " << 0.5 * c.physical.normalPeriod() * d.mixingMeasure
                  << ", species_mass_relative_change = [" << (d.integral(4) - initial.integral(4)) / initial.integral(4)
                  << ", " << (d.integral(5) - initial.integral(5)) / initial.integral(5) << ']'
                  << ", energy_relative_change = " << (d.integral(3) - initial.integral(3)) / initial.integral(3)
                  << ", closure_relative_linf = " << d.closureRelative
                  << ", mu_range = [" << d.minimum(5) << ", " << d.maximum(5) << ']'
                  << ", kappa_range = [" << d.minimum(6) << ", " << d.maximum(6) << ']'
                  << ", D_range = [" << d.minimum(7) << ", " << d.maximum(7) << ']'
                  << ", J_He_rhs_linf = " << d.jHe << ", diffusion_enthalpy_rhs_linf = " << d.enthalpy
                  << ", species_flux_sum_linf = " << d.speciesFluxSum << ", theta_viscous_flux_linf = " << d.thetaFlux
                  << ", dt_hyperbolic = " << dtH << ", dt_parabolic = " << dtV
                  << ", rejected_attempts = " << rejected << ", positivity_limited = " << limits.limitedElements
                  << ", wall_time = " << std::fixed << std::setprecision(3) << wall << " s\n" << std::flush;
        history << sample << ',' << mixing::decimal(time) << ',' << c.degree << ',' << mpi.size() << ',' << k << ',' << k << ',' << k
                << ',' << 7LL * ref.numNodes() * k * k * k << ',' << std::setprecision(17) << c.physical.length / k
                << ',' << steps << ',' << d.error(6) << ',' << order << ',' << c.degree + 1 << ',' << d.referenceGap(6);
        for (int v = 0; v < 10; ++v) history << ',' << d.error(v) << ',' << d.linf(v) << ',' << d.referenceGap(v)
            << ',' << (final && previousK ? observedOrder(previousErrors(v), d.error(v), double(k) / previousK) : std::numeric_limits<double>::quiet_NaN());
        for (int v = 0; v < 8; ++v) history << ',' << d.minimum(v) << ',' << d.maximum(v);
        for (int v = 0; v < 6; ++v) history << ',' << d.integral(v) << ',' << d.integral(v) - initial.integral(v);
        history << ',' << (d.integral(4) - initial.integral(4)) / initial.integral(4)
                << ',' << (d.integral(5) - initial.integral(5)) / initial.integral(5)
                << ',' << (d.integral(3) - initial.integral(3)) / initial.integral(3)
                << ',' << d.mixingMeasure << ',' << 0.5 * c.physical.normalPeriod() * d.mixingMeasure
                << ',' << d.closure << ',' << d.closureRelative << ',' << d.speciesFluxSum << ',' << d.thetaFlux
                << ',' << d.jHe << ',' << d.heat << ',' << d.enthalpy << ',' << d.transverseDrift << ',' << d.maxDiffusivity
                << ',' << dtH << ',' << dtV << ',' << dt << ',' << rejected << ',' << limits.limitedElements << ',' << limits.failedElements
                << ',' << wall << ',' << c.physical.transport << ',' << c.physical.direction << '\n';
        history.flush(); if (!history) throw std::runtime_error("Mixing history write failed.");
      });
    };
    report("Initial", initial, false);
    writeProfile(output / ("mixing_k" + std::to_string(k) + "_initial_profile.csv"), problem, c, ref, local, u, gradient, k, reference, true, mpi);
    while (time < c.physical.end) {
      if (steps >= c.maxSteps) throw std::runtime_error("Maximum steps reached before mixing-layer final time.");
      dtH = solver.estimateGlobalHyperbolicDt(u, c.cfl, comm);
      dtV = solver.estimateGlobalParabolicDt(u, c.cflParabolic, comm);
      dt = std::min({dtH, dtV, c.physical.end - time});
      const auto step = solver.advanceOneStepWithMPIInterfaceFacesAndRetry(u, time, dt, local, exchange);
      dt = step.acceptedTimeStep; rejected += step.rejectedAttempts;
      time = dt >= c.physical.end - time ? c.physical.end : time + dt; ++steps;
      if (time < c.physical.end && c.logInterval > 0 && steps % c.logInterval == 0) {
        gradient = parabolic->computeGradientWithMPIInterfaceFaces(u, time, local, exchange);
        report("Progress", analyze(problem, ref, local, u, gradient, nullptr, comm), false);
      }
    }
    gradient = parabolic->computeGradientWithMPIInterfaceFaces(u, time, local, exchange);
    const auto final = analyze(problem, ref, local, u, gradient, &reference, comm);
    report("Final", final, true); previousErrors = final.error; previousK = k;
    writeProfile(output / ("mixing_k" + std::to_string(k) + "_final_profile.csv"), problem, c, ref, local, u, gradient, k, reference, false, mpi);
    if (c.vtk) {
      Field3D view(20, ref.numNodes(), local.numLocalElements());
      mpiCollectiveTry(comm, "mixing VTK fields", [&] {
        for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
          const auto value = plotValues(problem, stateAt(u, q, e), stateAt(gradient.dWdx(), q, e),
              stateAt(gradient.dWdy(), q, e), stateAt(gradient.dWdz(), q, e));
          for (int v = 0; v < 20; ++v) view.var(v)(q, e) = value(v);
        }
      });
      VtuOutputOptions3D options; options.format = VtuDataFormat3D::kAppendedRaw;
      writeMPIFieldSolutionVtu3D(output, "mixing_k" + std::to_string(k) + "_final", ref, local.mesh(), local,
          view, std::vector<std::string>(plotNames.begin(), plotNames.end()), time, options, comm);
    }
  }
  if (mpi.isRoot()) std::cout << "History CSV: " << output / "air_helium_mixing_3d_mpi_history.csv"
                              << "\nProfiles/reference: " << output << '\n';
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  const dgsem::MPIEnvironment mpi(argc, argv);
  try { return run(mixing::parse(argc, argv), mpi); }
  catch (const std::exception& e) { std::cerr << "Rank " << mpi.rank() << ": air-helium mixing error: " << e.what() << '\n'; return 1; }
}
