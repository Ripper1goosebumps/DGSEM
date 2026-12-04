#include "air_helium_mixing_options_3d.hpp"
#include "dgsem/utils/mpi_environment.hpp"
#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
  const dgsem::MPIEnvironment mpi(argc, argv);
  try {
    if (mpi.size() != 1) throw std::invalid_argument("The independent 1D reference executable needs one process.");
    const auto c = dgsem::examples::air_helium::parse(argc, argv);
    namespace mixing = dgsem::examples::air_helium;
    const mixing::Problem problem(c.physical);
    const auto start = std::chrono::steady_clock::now();
    std::cout << "Air-helium periodic mixing layer: independent FD4/RK4 numerical reference\n"
              << "Transport: " << c.physical.transport << ", direction: " << c.physical.direction
              << ", normal period [m]: " << c.physical.normalPeriod()
              << ", final time [s]: " << mixing::decimal(c.physical.end)
              << ", coarse/fine points: " << c.referencePoints << '/' << 2 * c.referencePoints << '\n' << std::flush;
    const auto pair = mixing::computeReference(problem, c.referencePoints, c.referenceCfl,
        c.referenceCflParabolic, c.referenceMaxSteps);
    const auto file = c.output / "reference_1d.csv";
    mixing::writeReference(file, problem, pair);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "Final: time = " << mixing::decimal(c.physical.end)
              << ", coarse_steps = " << pair.coarseSteps << ", fine_steps = " << pair.fineSteps
              << ", rejected_attempts = " << pair.rejected << ", wall_time = " << wall
              << " s\nReference CSV: " << file << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Air-helium reference error: " << e.what() << '\n'; return 1;
  }
}
