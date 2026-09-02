#include "dgsem2d.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGamma = 1.4;
constexpr double kPrandtl = 1.0;
constexpr double kDynamicViscosity = 0.01;
constexpr double kXLeft = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kDefaultEndTime = 1.0;
constexpr double kDefaultCfl = 1.0;
constexpr double kDefaultCflParabolic = 10.0;
constexpr int kDefaultDegree = 3;
const std::vector<int> kDefaultMeshSizes = {10, 20, 40, 80, 160, 320, 640, 1280};

constexpr double kDensityAmplitude = 0.25;
constexpr double kVelocityAmplitude = 0.25;
constexpr double kTemperatureAmplitude = 0.1;
constexpr double kOmega = 2.0 * kPi;
constexpr double kWaveNumberX = 2.0 * kPi;
constexpr double kWaveNumberY = 2.0 * kPi;

struct ScalarDerivatives {
  double value = 0.0;
  double t = 0.0;
  double x = 0.0;
  double y = 0.0;
  double xx = 0.0;
  double xy = 0.0;
  double yy = 0.0;
};

struct ManufacturedDerivatives {
  ScalarDerivatives density;
  ScalarDerivatives velocityX;
  ScalarDerivatives velocityY;
  ScalarDerivatives temperature;
  double pressure = 0.0;
  double pressureT = 0.0;
  double pressureX = 0.0;
  double pressureY = 0.0;
  double totalEnergy = 0.0;
  double totalEnergyT = 0.0;
  double totalEnergyX = 0.0;
  double totalEnergyY = 0.0;
};

struct ErrorSummary {
  double densityL2 = 0.0;
  double velocityXL2 = 0.0;
  double velocityYL2 = 0.0;
  double temperatureL2 = 0.0;
  double densityLinf = 0.0;
  double velocityXLinf = 0.0;
  double velocityYLinf = 0.0;
  double temperatureLinf = 0.0;
};

struct ConvergenceRow {
  int degree = 0;
  int numElementsX = 0;
  int numElementsY = 0;
  double meshSize = 0.0;
  ErrorSummary errors;
  ErrorSummary observedOrders;
  double expectedOrder = 0.0;
  int numSteps = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
};

enum class ParabolicScheme {
  kBR1,
  kBR2,
};

struct RunConfig {
  int degree = kDefaultDegree;
  double tEnd = kDefaultEndTime;
  double cfl = kDefaultCfl;
  double cflParabolic = kDefaultCflParabolic;
  std::vector<int> meshSizes = kDefaultMeshSizes;
  ParabolicScheme parabolicScheme = ParabolicScheme::kBR1;
};

bool startsWith(const std::string& value, const std::string& prefix) {
  return value.rfind(prefix, 0) == 0;
}

std::vector<int> parseMeshSizes(const std::string& value) {
  std::vector<int> meshSizes;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    if (token.empty()) {
      continue;
    }
    const int meshSize = std::stoi(token);
    if (meshSize <= 0) {
      throw std::invalid_argument("Mesh sizes must be positive.");
    }
    meshSizes.push_back(meshSize);
  }
  if (meshSizes.empty()) {
    throw std::invalid_argument("At least one mesh size is required.");
  }
  return meshSizes;
}

ParabolicScheme parseParabolicScheme(const std::string& value) {
  if (value == "br1" || value == "BR1") {
    return ParabolicScheme::kBR1;
  }
  if (value == "br2" || value == "BR2") {
    return ParabolicScheme::kBR2;
  }
  throw std::invalid_argument("Parabolic scheme must be br1 or br2.");
}

std::string parabolicSchemeName(ParabolicScheme scheme) {
  switch (scheme) {
    case ParabolicScheme::kBR1:
      return "BR1";
    case ParabolicScheme::kBR2:
      return "BR2";
  }
  throw std::logic_error("Unknown parabolic scheme.");
}

std::string parabolicSchemeTag(ParabolicScheme scheme) {
  switch (scheme) {
    case ParabolicScheme::kBR1:
      return "br1";
    case ParabolicScheme::kBR2:
      return "br2";
  }
  throw std::logic_error("Unknown parabolic scheme.");
}

RunConfig parseRunConfig(int argc, char** argv) {
  RunConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (startsWith(argument, "--degree=")) {
      config.degree = std::stoi(argument.substr(std::string("--degree=").size()));
    } else if (startsWith(argument, "--t-end=")) {
      config.tEnd = std::stod(argument.substr(std::string("--t-end=").size()));
    } else if (startsWith(argument, "--cfl=")) {
      config.cfl = std::stod(argument.substr(std::string("--cfl=").size()));
    } else if (startsWith(argument, "--cfl-parabolic=")) {
      config.cflParabolic =
          std::stod(argument.substr(std::string("--cfl-parabolic=").size()));
    } else if (startsWith(argument, "--meshes=")) {
      config.meshSizes =
          parseMeshSizes(argument.substr(std::string("--meshes=").size()));
    } else if (startsWith(argument, "--parabolic=")) {
      config.parabolicScheme = parseParabolicScheme(
          argument.substr(std::string("--parabolic=").size()));
    } else {
      throw std::invalid_argument("Unknown argument: " + argument);
    }
  }

  if (config.degree < 0) {
    throw std::invalid_argument("Degree must be non-negative.");
  }
  if (config.tEnd < 0.0) {
    throw std::invalid_argument("Final time must be non-negative.");
  }
  if (config.cfl <= 0.0 || config.cflParabolic <= 0.0) {
    throw std::invalid_argument("CFL values must be positive.");
  }
  return config;
}

ScalarDerivatives sinWaveDerivatives(double amplitude, double phase) {
  const double sinPhase = std::sin(phase);
  const double cosPhase = std::cos(phase);

  ScalarDerivatives derivatives;
  derivatives.value = 1.0 + amplitude * sinPhase;
  derivatives.t = amplitude * kOmega * cosPhase;
  derivatives.x = -amplitude * kWaveNumberX * cosPhase;
  derivatives.y = -amplitude * kWaveNumberY * cosPhase;
  derivatives.xx = -amplitude * kWaveNumberX * kWaveNumberX * sinPhase;
  derivatives.xy = -amplitude * kWaveNumberX * kWaveNumberY * sinPhase;
  derivatives.yy = -amplitude * kWaveNumberY * kWaveNumberY * sinPhase;
  return derivatives;
}

ScalarDerivatives cosWaveDerivatives(double amplitude, double phase) {
  const double sinPhase = std::sin(phase);
  const double cosPhase = std::cos(phase);

  ScalarDerivatives derivatives;
  derivatives.value = 1.0 + amplitude * cosPhase;
  derivatives.t = -amplitude * kOmega * sinPhase;
  derivatives.x = amplitude * kWaveNumberX * sinPhase;
  derivatives.y = amplitude * kWaveNumberY * sinPhase;
  derivatives.xx = -amplitude * kWaveNumberX * kWaveNumberX * cosPhase;
  derivatives.xy = -amplitude * kWaveNumberX * kWaveNumberY * cosPhase;
  derivatives.yy = -amplitude * kWaveNumberY * kWaveNumberY * cosPhase;
  return derivatives;
}

ManufacturedDerivatives manufacturedDerivatives(double x, double y,
                                                double timeValue) {
  const double phase = kOmega * timeValue - kWaveNumberX * x - kWaveNumberY * y;

  ManufacturedDerivatives exact;
  exact.density = sinWaveDerivatives(kDensityAmplitude, phase);
  exact.velocityX = cosWaveDerivatives(kVelocityAmplitude, phase);
  exact.velocityY = cosWaveDerivatives(kVelocityAmplitude, phase);
  exact.temperature = sinWaveDerivatives(kTemperatureAmplitude, phase);

  const double rho = exact.density.value;
  const double u = exact.velocityX.value;
  const double v = exact.velocityY.value;
  const double temperature = exact.temperature.value;
  const double velocitySquared = u * u + v * v;

  exact.pressure = rho * temperature;
  exact.pressureT = exact.density.t * temperature + rho * exact.temperature.t;
  exact.pressureX = exact.density.x * temperature + rho * exact.temperature.x;
  exact.pressureY = exact.density.y * temperature + rho * exact.temperature.y;

  const double inverseGammaMinusOne = 1.0 / (kGamma - 1.0);
  exact.totalEnergy =
      exact.pressure * inverseGammaMinusOne + 0.5 * rho * velocitySquared;
  exact.totalEnergyT =
      exact.pressureT * inverseGammaMinusOne +
      0.5 * (exact.density.t * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.t + v * exact.velocityY.t));
  exact.totalEnergyX =
      exact.pressureX * inverseGammaMinusOne +
      0.5 * (exact.density.x * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.x + v * exact.velocityY.x));
  exact.totalEnergyY =
      exact.pressureY * inverseGammaMinusOne +
      0.5 * (exact.density.y * velocitySquared +
             rho * 2.0 *
                 (u * exact.velocityX.y + v * exact.velocityY.y));

  return exact;
}

Eigen::Vector4d exactConservative(const dgsem::EulerEquation2D& equation,
                                  double x, double y, double timeValue) {
  const ManufacturedDerivatives exact =
      manufacturedDerivatives(x, y, timeValue);
  return equation.primitiveToConservative(exact.density.value,
                                          exact.velocityX.value,
                                          exact.velocityY.value,
                                          exact.pressure);
}

Eigen::Vector4d manufacturedSource(
    const dgsem::CompressibleNavierStokesDiffusion2D& diffusion, double x,
    double y, double timeValue) {
  const ManufacturedDerivatives exact =
      manufacturedDerivatives(x, y, timeValue);

  const double rho = exact.density.value;
  const double u = exact.velocityX.value;
  const double v = exact.velocityY.value;
  const double totalEnergy = exact.totalEnergy;
  const double pressure = exact.pressure;
  const double totalEnthalpyTimesDensity = totalEnergy + pressure;

  Eigen::Vector4d timeDerivative = Eigen::Vector4d::Zero();
  timeDerivative(dgsem::EulerEquation2D::kDensityIndex) = exact.density.t;
  timeDerivative(dgsem::EulerEquation2D::kMomentumXIndex) =
      exact.density.t * u + rho * exact.velocityX.t;
  timeDerivative(dgsem::EulerEquation2D::kMomentumYIndex) =
      exact.density.t * v + rho * exact.velocityY.t;
  timeDerivative(dgsem::EulerEquation2D::kEnergyIndex) = exact.totalEnergyT;

  Eigen::Vector4d inviscidDivergence = Eigen::Vector4d::Zero();
  inviscidDivergence(dgsem::EulerEquation2D::kDensityIndex) =
      exact.density.x * u + rho * exact.velocityX.x +
      exact.density.y * v + rho * exact.velocityY.y;
  inviscidDivergence(dgsem::EulerEquation2D::kMomentumXIndex) =
      exact.density.x * u * u + 2.0 * rho * u * exact.velocityX.x +
      exact.pressureX + exact.density.y * u * v +
      rho * exact.velocityX.y * v + rho * u * exact.velocityY.y;
  inviscidDivergence(dgsem::EulerEquation2D::kMomentumYIndex) =
      exact.density.x * u * v + rho * exact.velocityX.x * v +
      rho * u * exact.velocityY.x + exact.density.y * v * v +
      2.0 * rho * v * exact.velocityY.y + exact.pressureY;
  inviscidDivergence(dgsem::EulerEquation2D::kEnergyIndex) =
      (exact.totalEnergyX + exact.pressureX) * u +
      totalEnthalpyTimesDensity * exact.velocityX.x +
      (exact.totalEnergyY + exact.pressureY) * v +
      totalEnthalpyTimesDensity * exact.velocityY.y;

  const double mu = diffusion.dynamicViscosity();
  const double kappa = diffusion.thermalConductivity();
  const double tau11 =
      mu * (4.0 * exact.velocityX.x - 2.0 * exact.velocityY.y) / 3.0;
  const double tau22 =
      mu * (4.0 * exact.velocityY.y - 2.0 * exact.velocityX.x) / 3.0;
  const double tau12 = mu * (exact.velocityX.y + exact.velocityY.x);
  const double tau11X =
      mu * (4.0 * exact.velocityX.xx - 2.0 * exact.velocityY.xy) / 3.0;
  const double tau12X = mu * (exact.velocityX.xy + exact.velocityY.xx);
  const double tau12Y = mu * (exact.velocityX.yy + exact.velocityY.xy);
  const double tau22Y =
      mu * (4.0 * exact.velocityY.yy - 2.0 * exact.velocityX.xy) / 3.0;

  Eigen::Vector4d viscousDivergence = Eigen::Vector4d::Zero();
  viscousDivergence(dgsem::EulerEquation2D::kMomentumXIndex) =
      tau11X + tau12Y;
  viscousDivergence(dgsem::EulerEquation2D::kMomentumYIndex) =
      tau12X + tau22Y;
  viscousDivergence(dgsem::EulerEquation2D::kEnergyIndex) =
      exact.velocityX.x * tau11 + u * tau11X +
      exact.velocityY.x * tau12 + v * tau12X +
      kappa * exact.temperature.xx + exact.velocityX.y * tau12 +
      u * tau12Y + exact.velocityY.y * tau22 + v * tau22Y +
      kappa * exact.temperature.yy;

  return timeDerivative + inviscidDivergence - viscousDivergence;
}

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

void addSourceField(const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                    dgsem::Field2D& rhs, double timeValue) {
  const auto& diffusion =
      dynamic_cast<const dgsem::CompressibleNavierStokesDiffusion2D&>(
          spatial.diffusion());

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d nodalSource =
          manufacturedSource(diffusion, spatial.physicalNodesX()(node, element),
                             spatial.physicalNodesY()(node, element),
                             timeValue);
      for (int variable = 0; variable < spatial.numVariables(); ++variable) {
        rhs.var(variable)(node, element) += nodalSource(variable);
      }
    }
  }
}

dgsem::Field2D computeRhsWithSource(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state, double timeValue) {
  dgsem::Field2D rhs = spatial.computeRHS(state, timeValue);
  addSourceField(spatial, rhs, timeValue);
  return rhs;
}

void rk4StepWithSource(const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                       dgsem::Field2D& state, double timeValue, double dt) {
  const dgsem::Field2D k1 = computeRhsWithSource(spatial, state, timeValue);
  const dgsem::Field2D k2 = computeRhsWithSource(
      spatial, state + 0.5 * dt * k1, timeValue + 0.5 * dt);
  const dgsem::Field2D k3 = computeRhsWithSource(
      spatial, state + 0.5 * dt * k2, timeValue + 0.5 * dt);
  const dgsem::Field2D k4 =
      computeRhsWithSource(spatial, state + dt * k3, timeValue + dt);

  state += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

dgsem::Field2D solveWithSource(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& initialState, double t0, double tEnd, double cfl,
    double cflParabolic, ConvergenceRow& row) {
  dgsem::Field2D state = initialState;
  double timeValue = t0;

  while (timeValue < tEnd) {
    const double dtEstimate =
        spatial.estimateHyperbolicParabolicDt(state, cfl, cflParabolic);
    const double dt = std::min(dtEstimate, tEnd - timeValue);
    rk4StepWithSource(spatial, state, timeValue, dt);
    timeValue += dt;
    row.numSteps += 1;
    row.minDt = std::min(row.minDt, dt);
    row.maxDt = std::max(row.maxDt, dt);
  }

  return state;
}

ErrorSummary computeErrors(const dgsem::EulerEquation2D& equation,
                           const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                           const dgsem::Field2D& numerical,
                           double timeValue) {
  ErrorSummary errors;
  double densityL2Squared = 0.0;
  double velocityXL2Squared = 0.0;
  double velocityYL2Squared = 0.0;
  double temperatureL2Squared = 0.0;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(numerical, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double numericalDensity = primitive(0);
      const double numericalVelocityX = primitive(1);
      const double numericalVelocityY = primitive(2);
      const double numericalTemperature = primitive(3) / primitive(0);
      const ManufacturedDerivatives exact = manufacturedDerivatives(
          spatial.physicalNodesX()(node, element),
          spatial.physicalNodesY()(node, element), timeValue);

      const double densityError = numericalDensity - exact.density.value;
      const double velocityXError =
          numericalVelocityX - exact.velocityX.value;
      const double velocityYError =
          numericalVelocityY - exact.velocityY.value;
      const double temperatureError =
          numericalTemperature - exact.temperature.value;
      const double weight = spatial.reference().weights()(node) *
                            spatial.mesh().jacobians()(node, element);

      densityL2Squared += weight * densityError * densityError;
      velocityXL2Squared += weight * velocityXError * velocityXError;
      velocityYL2Squared += weight * velocityYError * velocityYError;
      temperatureL2Squared += weight * temperatureError * temperatureError;
      errors.densityLinf =
          std::max(errors.densityLinf, std::abs(densityError));
      errors.velocityXLinf =
          std::max(errors.velocityXLinf, std::abs(velocityXError));
      errors.velocityYLinf =
          std::max(errors.velocityYLinf, std::abs(velocityYError));
      errors.temperatureLinf =
          std::max(errors.temperatureLinf, std::abs(temperatureError));
    }
  }

  errors.densityL2 = std::sqrt(densityL2Squared);
  errors.velocityXL2 = std::sqrt(velocityXL2Squared);
  errors.velocityYL2 = std::sqrt(velocityYL2Squared);
  errors.temperatureL2 = std::sqrt(temperatureL2Squared);
  return errors;
}

double observedOrder(double coarseError, double fineError, double ratio) {
  return std::log(coarseError / fineError) / std::log(ratio);
}

ErrorSummary observedOrders(const ErrorSummary& coarse,
                            const ErrorSummary& fine, double ratio) {
  ErrorSummary orders;
  orders.densityL2 = observedOrder(coarse.densityL2, fine.densityL2, ratio);
  orders.velocityXL2 =
      observedOrder(coarse.velocityXL2, fine.velocityXL2, ratio);
  orders.velocityYL2 =
      observedOrder(coarse.velocityYL2, fine.velocityYL2, ratio);
  orders.temperatureL2 =
      observedOrder(coarse.temperatureL2, fine.temperatureL2, ratio);
  orders.densityLinf =
      observedOrder(coarse.densityLinf, fine.densityLinf, ratio);
  orders.velocityXLinf =
      observedOrder(coarse.velocityXLinf, fine.velocityXLinf, ratio);
  orders.velocityYLinf =
      observedOrder(coarse.velocityYLinf, fine.velocityYLinf, ratio);
  orders.temperatureLinf =
      observedOrder(coarse.temperatureLinf, fine.temperatureLinf, ratio);
  return orders;
}

ErrorSummary runCase(const RunConfig& config, int numElementsPerDirection,
                     ConvergenceRow& row) {
  const dgsem::OrthonormalLegendre2D reference(config.degree);
  auto mesh = std::make_shared<dgsem::CartesianQuadMesh2D>(
      kXLeft, kXRight, kYBottom, kYTop, numElementsPerDirection,
      numElementsPerDirection, reference,
      dgsem::CartesianPeriodicFaces2D{true, true});
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto boundary = std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  auto volumeIntegral = std::make_shared<dgsem::StandardVolumeIntegral2D>();
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);

  dgsem::DGSpatialOperator2D hyperbolic(reference, mesh, equation, surfaceFlux,
                                        boundary, volumeIntegral);
  std::shared_ptr<dgsem::ParabolicOperator2D> parabolic;
  switch (config.parabolicScheme) {
    case ParabolicScheme::kBR1:
      parabolic =
          std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, mesh,
                                                          diffusion);
      break;
    case ParabolicScheme::kBR2:
      parabolic =
          std::make_shared<dgsem::BR2ParabolicOperator2D>(reference, mesh,
                                                          diffusion);
      break;
  }
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return exactConservative(*equation, x, y, 0.0);
  });
  const dgsem::Field2D numerical =
      solveWithSource(spatial, initialState, 0.0, config.tEnd, config.cfl,
                      config.cflParabolic, row);

  return computeErrors(*equation, spatial, numerical, config.tEnd);
}

void writeCsv(const std::filesystem::path& path,
              const std::vector<ConvergenceRow>& rows) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open Navier-Stokes MMS convergence CSV: " +
                             path.string());
  }

  out << "degree,num_elements_x,num_elements_y,mesh_size,num_steps,min_dt,max_dt,"
         "density_l2_error,velocity_x_l2_error,velocity_y_l2_error,"
         "temperature_l2_error,density_linf_error,velocity_x_linf_error,"
         "velocity_y_linf_error,temperature_linf_error,density_l2_order,"
         "velocity_x_l2_order,velocity_y_l2_order,temperature_l2_order,"
         "density_linf_order,velocity_x_linf_order,velocity_y_linf_order,"
         "temperature_linf_order,expected_order\n";
  out << std::setprecision(16);

  const auto writeMaybeNan = [&](double value) {
    if (std::isnan(value)) {
      out << "nan";
    } else {
      out << value;
    }
  };

  for (const auto& row : rows) {
    out << row.degree << ',' << row.numElementsX << ',' << row.numElementsY
        << ',' << row.meshSize << ',' << row.numSteps << ',' << row.minDt
        << ',' << row.maxDt << ',' << row.errors.densityL2 << ','
        << row.errors.velocityXL2 << ',' << row.errors.velocityYL2 << ','
        << row.errors.temperatureL2 << ',' << row.errors.densityLinf << ','
        << row.errors.velocityXLinf << ',' << row.errors.velocityYLinf << ','
        << row.errors.temperatureLinf << ',';
    writeMaybeNan(row.observedOrders.densityL2);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityXL2);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityYL2);
    out << ',';
    writeMaybeNan(row.observedOrders.temperatureL2);
    out << ',';
    writeMaybeNan(row.observedOrders.densityLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityXLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.velocityYLinf);
    out << ',';
    writeMaybeNan(row.observedOrders.temperatureLinf);
    out << ',' << row.expectedOrder << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  const RunConfig config = parseRunConfig(argc, argv);
  std::vector<ConvergenceRow> rows;
  ErrorSummary previousErrors;
  int previousMeshSize = 0;

  std::cout << "DGSEM 2D Navier-Stokes MMS convergence study\n";
  std::cout << "Manufactured primitive variables:\n";
  std::cout << "  rho = 1 + 0.25 sin(w t - kx x - ky y)\n";
  std::cout << "  u   = 1 + 0.25 cos(w t - kx x - ky y)\n";
  std::cout << "  v   = 1 + 0.25 cos(w t - kx x - ky y)\n";
  std::cout << "  T   = 1 + 0.10 sin(w t - kx x - ky y)\n";
  std::cout << "w = kx = ky = 2 pi, p = rho T\n";
  std::cout << "mu = " << kDynamicViscosity << ", Pr = " << kPrandtl
            << ", gamma = " << kGamma << "\n";
  std::cout << "N = " << config.degree << ", tEnd = " << config.tEnd
            << ", CFL = " << config.cfl
            << ", CFL_parabolic = " << config.cflParabolic << "\n";
  std::cout << "Parabolic: " << parabolicSchemeName(config.parabolicScheme)
            << "\n";
  std::cout << "Boundary: periodic in x and y\n";
  std::cout << "Expected smooth order: " << (config.degree + 1) << std::endl;

  for (int meshSize : config.meshSizes) {
    ConvergenceRow row;
    row.degree = config.degree;
    row.numElementsX = meshSize;
    row.numElementsY = meshSize;
    row.meshSize = (kXRight - kXLeft) / static_cast<double>(meshSize);
    row.expectedOrder = static_cast<double>(config.degree + 1);

    row.errors = runCase(config, meshSize, row);
    if (previousMeshSize > 0) {
      const double refinementRatio =
          static_cast<double>(meshSize) / static_cast<double>(previousMeshSize);
      row.observedOrders =
          observedOrders(previousErrors, row.errors, refinementRatio);
    } else {
      row.observedOrders.densityL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityXL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityYL2 = std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.temperatureL2 =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.densityLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityXLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.velocityYLinf =
          std::numeric_limits<double>::quiet_NaN();
      row.observedOrders.temperatureLinf =
          std::numeric_limits<double>::quiet_NaN();
    }

    std::cout << "Kx = " << meshSize << ", Ky = " << meshSize
              << ", steps = " << row.numSteps << ", dt[min,max] = ["
              << row.minDt << ", " << row.maxDt << "]\n";
    std::cout << "  L2: rho = " << row.errors.densityL2
              << ", u = " << row.errors.velocityXL2
              << ", v = " << row.errors.velocityYL2
              << ", T = " << row.errors.temperatureL2;
    if (!std::isnan(row.observedOrders.densityL2)) {
      std::cout << "\n  order(L2): rho = " << row.observedOrders.densityL2
                << ", u = " << row.observedOrders.velocityXL2
                << ", v = " << row.observedOrders.velocityYL2
                << ", T = " << row.observedOrders.temperatureL2;
    }
    std::cout << std::endl;

    previousErrors = row.errors;
    previousMeshSize = meshSize;
    rows.push_back(row);
  }

  const std::filesystem::path outputDir =
      "docs/results/2d/navier_stokes/mms_convergence";
  std::filesystem::create_directories(outputDir);
  std::string csvName = "dgsem2d_navier_stokes_mms_convergence_N" +
                        std::to_string(config.degree) + ".csv";
  if (config.parabolicScheme == ParabolicScheme::kBR2) {
    csvName = "dgsem2d_navier_stokes_mms_convergence_" +
              parabolicSchemeTag(config.parabolicScheme) + "_N" +
              std::to_string(config.degree) + ".csv";
  }
  const std::filesystem::path csvPath = outputDir / csvName;
  writeCsv(csvPath, rows);

  std::ofstream readme(outputDir / "README.md");
  readme << "# 2D Navier-Stokes MMS convergence\n\n"
         << "Manufactured primitive variables follow the attached reference: "
            "`rho = 1 + 0.25 sin(phi)`, `u = 1 + 0.25 cos(phi)`, "
            "`v = 1 + 0.25 cos(phi)`, `T = 1 + 0.10 sin(phi)`, where "
            "`phi = 2 pi t - 2 pi x - 2 pi y`. The equation of state is "
            "`p = rho T`, with `mu = 0.01` and `Pr = 1`. The parabolic "
            "scheme is selected with `--parabolic=br1|br2`.\n\n"
         << "- `dgsem2d_navier_stokes_mms_convergence_N*.csv`: BR1 results.\n"
         << "- `dgsem2d_navier_stokes_mms_convergence_br2_N*.csv`: BR2 results.\n"
         << "Both CSV families contain "
            "primitive-variable L2/Linf errors and observed orders for the "
            "requested mesh sequence.\n";

  std::cout << "CSV: " << csvPath << std::endl;
  return 0;
}
