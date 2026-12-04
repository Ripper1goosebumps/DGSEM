#include "dgsem3d.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

constexpr double kPi = 3.14159265358979323846;

double initialCondition(double x, double y, double z) {
  return 1.0 + 0.2 * std::sin(kPi * (x + y + z));
}

double exactSolution(double x, double y, double z, double time,
                     const Eigen::Vector3d& velocity) {
  return initialCondition(x - velocity(0) * time,
                          y - velocity(1) * time,
                          z - velocity(2) * time);
}

double weightedIntegral(const dgsem::DGSpatialOperator3D& spatial,
                        const dgsem::Field3D& field, int variable) {
  double integral = 0.0;
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      integral += spatial.reference().weights()(node) *
                  spatial.mesh().jacobians()(node, element) *
                  field.var(variable)(node, element);
    }
  }
  return integral;
}

double maximumAbsoluteError(const dgsem::Field3D& numerical,
                            const dgsem::Field3D& exact) {
  numerical.assertCompatible(exact, "maximumAbsoluteError");
  return (numerical.var(0) - exact.var(0)).cwiseAbs().maxCoeff();
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::DGSpatialOperator3D& spatial,
                      const dgsem::Field3D& initial,
                      const dgsem::Field3D& numerical,
                      const dgsem::Field3D& exact, double time) {
  initial.assertCompatible(numerical, "writeSolutionCsv initial/numerical");
  numerical.assertCompatible(exact, "writeSolutionCsv numerical/exact");

  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV: " + path.string());
  }

  out << "time,element,node,x,y,z,u_initial,u_numerical,u_exact,error\n";
  out << std::setprecision(16);
  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const double numericalValue = numerical.var(0)(node, element);
      const double exactValue = exact.var(0)(node, element);
      out << time << ',' << element << ',' << node << ','
          << spatial.physicalNodesX()(node, element) << ','
          << spatial.physicalNodesY()(node, element) << ','
          << spatial.physicalNodesZ()(node, element) << ','
          << initial.var(0)(node, element) << ',' << numericalValue << ','
          << exactValue << ',' << numericalValue - exactValue << '\n';
    }
  }
}

void writeMetadataCsv(const std::filesystem::path& path, int degree,
                      int numElementsX, int numElementsY, int numElementsZ,
                      double cfl, double endTime,
                      const Eigen::Vector3d& velocity, double estimatedDt,
                      int numSteps, double initialMass, double finalMass,
                      double rmsL2Error, double maxError) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV: " + path.string());
  }

  out << "degree,num_elements_x,num_elements_y,num_elements_z,cfl,time_end,"
         "velocity_x,velocity_y,velocity_z,estimated_dt,num_steps,"
         "initial_mass,final_mass,mass_change,rms_l2_error,max_error\n";
  out << std::setprecision(16) << degree << ',' << numElementsX << ','
      << numElementsY << ',' << numElementsZ << ',' << cfl << ','
      << endTime << ',' << velocity(0) << ',' << velocity(1) << ','
      << velocity(2) << ',' << estimatedDt << ',' << numSteps << ','
      << initialMass << ',' << finalMass << ',' << finalMass - initialMass
      << ',' << rmsL2Error << ',' << maxError << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  constexpr int degree = 3;
  constexpr int numElementsX = 6;
  constexpr int numElementsY = 5;
  constexpr int numElementsZ = 4;
  constexpr double left = -1.0;
  constexpr double right = 1.0;
  constexpr double endTime = 0.5;
  constexpr double cfl = 0.2;
  const Eigen::Vector3d velocity(0.7, -0.4, 0.2);

  const dgsem::OrthonormalLegendre3D reference(degree);
  auto mesh = std::make_shared<dgsem::CartesianHexMesh3D>(
      left, right, left, right, left, right, numElementsX, numElementsY,
      numElementsZ, reference,
      dgsem::CartesianPeriodicFaces3D{true, true, true});
  auto equation =
      std::make_shared<dgsem::LinearAdvectionEquation3D>(velocity);
  auto flux = std::make_shared<dgsem::RusanovFlux3D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry3D>();
  dgsem::DGSpatialOperator3D spatial(reference, mesh, equation, flux,
                                     boundary);
  auto integrator =
      std::make_shared<dgsem::CarpenterKennedy2N54Integrator3D>();
  dgsem::DGSolver3D solver(spatial, integrator);

  const dgsem::Field3D initial = spatial.sampleScalar(initialCondition);
  const double estimatedDt = solver.estimateHyperbolicDt(initial, cfl);
  const int numSteps = static_cast<int>(std::ceil(endTime / estimatedDt));
  const dgsem::Field3D numerical =
      solver.solveHyperbolicWithCfl(initial, 0.0, endTime, cfl);
  const dgsem::Field3D exact = spatial.sampleScalar(
      [&](double x, double y, double z) {
        return exactSolution(x, y, z, endTime, velocity);
      });
  const dgsem::Field3D error = numerical - exact;

  const double initialMass = weightedIntegral(spatial, initial, 0);
  const double finalMass = weightedIntegral(spatial, numerical, 0);
  const double rmsL2Error = solver.variableL2Norm(error, 0);
  const double maxError = maximumAbsoluteError(numerical, exact);

  const std::filesystem::path outputDirectory =
      argc > 1
          ? std::filesystem::path(argv[1])
          : std::filesystem::path(
                "docs/results/3d/advection/linear_advection");
  std::filesystem::create_directories(outputDirectory);
  const std::filesystem::path solutionPath =
      outputDirectory / "dgsem3d_linear_advection_solution.csv";
  const std::filesystem::path metadataPath =
      outputDirectory / "dgsem3d_linear_advection_metadata.csv";
  writeSolutionCsv(solutionPath, spatial, initial, numerical, exact, endTime);
  writeMetadataCsv(metadataPath, degree, numElementsX, numElementsY,
                   numElementsZ, cfl, endTime, velocity, estimatedDt,
                   numSteps, initialMass, finalMass, rmsL2Error, maxError);

  std::cout << "DGSEM 3D periodic linear advection\n";
  std::cout << "Equation       : " << equation->name() << '\n';
  std::cout << "Numerical flux : " << flux->name() << '\n';
  std::cout << "Boundary       : fully periodic\n";
  std::cout << "Time integrator: " << integrator->name() << '\n';
  std::cout << "N = " << degree << ", elements = " << numElementsX << " x "
            << numElementsY << " x " << numElementsZ << '\n';
  std::cout << "Velocity       : (" << velocity(0) << ", " << velocity(1)
            << ", " << velocity(2) << ")\n";
  std::cout << "tEnd = " << endTime << ", CFL = " << cfl
            << ", steps = " << numSteps << '\n';
  std::cout << std::setprecision(12);
  std::cout << "RMS L2 error   : " << rmsL2Error << '\n';
  std::cout << "Max error      : " << maxError << '\n';
  std::cout << "Mass change    : " << finalMass - initialMass << '\n';
  std::cout << "Solution CSV   : " << solutionPath << '\n';
  std::cout << "Metadata CSV   : " << metadataPath << '\n';
  return 0;
}
