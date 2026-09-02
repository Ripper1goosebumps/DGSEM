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
#include <utility>
#include <vector>

namespace {

constexpr double kGamma = 1.4;
constexpr double kPrandtl = 0.72;
constexpr double kXLeft = -1.25;
constexpr double kLeadingEdgeX = 0.0;
constexpr double kXRight = 1.0;
constexpr double kYBottom = 0.0;
constexpr double kYTop = 1.0;
constexpr double kReferenceLength = kXRight - kLeadingEdgeX;
constexpr double kDensityInf = 1.0;
constexpr double kMachInf = 0.1;
constexpr double kSoundSpeedInf = 1.0;
constexpr double kVelocityInf = kMachInf * kSoundSpeedInf;
constexpr double kTemperatureInf = kSoundSpeedInf * kSoundSpeedInf / kGamma;
constexpr double kPressureInf = kDensityInf * kTemperatureInf;
constexpr double kWallTemperature = kTemperatureInf;
constexpr double kReynoldsLength = 1.0e5;
constexpr double kDynamicViscosity =
    kDensityInf * kVelocityInf * kReferenceLength / kReynoldsLength;
constexpr double kLeadingEdgeRegularization = 0.01;
constexpr double kEndTime = 1.0;
constexpr double kCfl = 0.5;
constexpr double kCflParabolic = 5.0;
constexpr int kDegree = 3;
constexpr int kNumElementsX = 96;
constexpr int kNumElementsPrePlate = 32;
constexpr int kNumElementsPostPlate =
    kNumElementsX - kNumElementsPrePlate;
constexpr int kNumElementsY = 48;
constexpr double kXStretchPrePlatePower = 1.4;
constexpr double kXStretchPostPlateStrength = 2.0;
constexpr double kYStretchStrength = 5.5;
constexpr double kBlasiusEtaMax = 12.0;
constexpr double kBlasiusEtaStep = 0.0025;
constexpr double kBlasiusWallSecondDerivative = 0.3320573362151963;

struct PrimitiveState {
  double density = 0.0;
  double velocityX = 0.0;
  double velocityY = 0.0;
  double pressure = 0.0;
};

struct BlasiusValue {
  double eta = 0.0;
  double f = 0.0;
  double fp = 0.0;
  double fpp = 0.0;
};

struct Diagnostics {
  double mass = 0.0;
  double totalEnergy = 0.0;
  double kineticEnergy = 0.0;
  double minDensity = std::numeric_limits<double>::infinity();
  double maxDensity = 0.0;
  double minPressure = std::numeric_limits<double>::infinity();
  double maxPressure = 0.0;
  double minTemperature = std::numeric_limits<double>::infinity();
  double maxTemperature = 0.0;
  double maxMach = 0.0;
};

struct SolveSummary {
  dgsem::Field2D state;
  int numSteps = 0;
  double minDt = std::numeric_limits<double>::infinity();
  double maxDt = 0.0;
};

Eigen::Vector4d nodalState(const dgsem::Field2D& field, int node,
                           int element) {
  Eigen::Vector4d state = Eigen::Vector4d::Zero();
  for (int variable = 0; variable < 4; ++variable) {
    state(variable) = field.var(variable)(node, element);
  }
  return state;
}

int gridNodeIndex(int i, int j, int numNodesX) {
  return j * numNodesX + i;
}

std::vector<double> buildXCoordinates() {
  std::vector<double> x;
  x.reserve(kNumElementsX + 1);

  const double preLength = kLeadingEdgeX - kXLeft;
  for (int i = 0; i <= kNumElementsPrePlate; ++i) {
    const double t =
        static_cast<double>(i) / static_cast<double>(kNumElementsPrePlate);
    x.push_back(kLeadingEdgeX -
                preLength * std::pow(1.0 - t, kXStretchPrePlatePower));
  }

  const double postLength = kXRight - kLeadingEdgeX;
  const double denominator = std::sinh(kXStretchPostPlateStrength);
  for (int i = 1; i <= kNumElementsPostPlate; ++i) {
    const double t =
        static_cast<double>(i) / static_cast<double>(kNumElementsPostPlate);
    x.push_back(kLeadingEdgeX +
                postLength * std::sinh(kXStretchPostPlateStrength * t) /
                    denominator);
  }

  if (static_cast<int>(x.size()) != kNumElementsX + 1) {
    throw std::logic_error("buildXCoordinates generated an unexpected size.");
  }
  return x;
}

std::vector<double> buildYCoordinates() {
  std::vector<double> y;
  y.reserve(kNumElementsY + 1);

  const double height = kYTop - kYBottom;
  const double denominator = std::sinh(kYStretchStrength);
  for (int j = 0; j <= kNumElementsY; ++j) {
    const double t =
        static_cast<double>(j) / static_cast<double>(kNumElementsY);
    y.push_back(kYBottom +
                height * std::sinh(kYStretchStrength * t) / denominator);
  }
  return y;
}

std::shared_ptr<dgsem::UnstructuredQuadMesh2D> buildFlatPlateMesh(
    const dgsem::OrthonormalLegendre2D& reference) {
  const std::vector<double> x = buildXCoordinates();
  const std::vector<double> y = buildYCoordinates();
  const int numNodesX = static_cast<int>(x.size());
  const int numNodesY = static_cast<int>(y.size());

  std::vector<dgsem::MeshPoint2D> points;
  points.reserve(numNodesX * numNodesY);
  for (int j = 0; j < numNodesY; ++j) {
    for (int i = 0; i < numNodesX; ++i) {
      points.push_back({x[i], y[j]});
    }
  }

  std::vector<dgsem::QuadElementNodes2D> elements;
  elements.reserve(kNumElementsX * kNumElementsY);
  for (int j = 0; j < kNumElementsY; ++j) {
    for (int i = 0; i < kNumElementsX; ++i) {
      elements.push_back(
          {gridNodeIndex(i, j, numNodesX),
           gridNodeIndex(i + 1, j, numNodesX),
           gridNodeIndex(i + 1, j + 1, numNodesX),
           gridNodeIndex(i, j + 1, numNodesX)});
    }
  }

  std::vector<dgsem::QuadBoundaryEdge2D> boundaryEdges;
  boundaryEdges.reserve(2 * kNumElementsX + 2 * kNumElementsY);
  for (int j = 0; j < kNumElementsY; ++j) {
    boundaryEdges.push_back(
        {gridNodeIndex(0, j, numNodesX), gridNodeIndex(0, j + 1, numNodesX),
         "inlet"});
    boundaryEdges.push_back(
        {gridNodeIndex(kNumElementsX, j, numNodesX),
         gridNodeIndex(kNumElementsX, j + 1, numNodesX), "outlet"});
  }
  for (int i = 0; i < kNumElementsX; ++i) {
    const std::string bottomName =
        x[i + 1] <= kLeadingEdgeX + 1.0e-14 ? "symmetry" : "wall";
    boundaryEdges.push_back(
        {gridNodeIndex(i, 0, numNodesX), gridNodeIndex(i + 1, 0, numNodesX),
         bottomName});
    boundaryEdges.push_back(
        {gridNodeIndex(i, kNumElementsY, numNodesX),
         gridNodeIndex(i + 1, kNumElementsY, numNodesX), "farfield"});
  }

  return std::make_shared<dgsem::UnstructuredQuadMesh2D>(
      points, elements, boundaryEdges, reference);
}

class BlasiusProfile {
 public:
  BlasiusProfile() { buildTable(); }

  BlasiusValue evaluate(double eta) const {
    if (eta <= table_.front().eta) {
      return table_.front();
    }
    if (eta >= table_.back().eta) {
      return table_.back();
    }

    const double scaled = eta / kBlasiusEtaStep;
    const int left = static_cast<int>(std::floor(scaled));
    const int right = std::min(left + 1, static_cast<int>(table_.size()) - 1);
    const double t = (eta - table_[left].eta) /
                     (table_[right].eta - table_[left].eta);
    BlasiusValue value;
    value.eta = eta;
    value.f = (1.0 - t) * table_[left].f + t * table_[right].f;
    value.fp = (1.0 - t) * table_[left].fp + t * table_[right].fp;
    value.fpp = (1.0 - t) * table_[left].fpp + t * table_[right].fpp;
    return value;
  }

 private:
  static BlasiusValue derivative(const BlasiusValue& state) {
    BlasiusValue rhs;
    rhs.eta = 1.0;
    rhs.f = state.fp;
    rhs.fp = state.fpp;
    rhs.fpp = -0.5 * state.f * state.fpp;
    return rhs;
  }

  static BlasiusValue addScaled(const BlasiusValue& state,
                                const BlasiusValue& increment,
                                double scale) {
    BlasiusValue result = state;
    result.eta += scale * increment.eta;
    result.f += scale * increment.f;
    result.fp += scale * increment.fp;
    result.fpp += scale * increment.fpp;
    return result;
  }

  void buildTable() {
    table_.clear();
    const int numSteps =
        static_cast<int>(std::ceil(kBlasiusEtaMax / kBlasiusEtaStep));
    table_.reserve(numSteps + 1);

    BlasiusValue state;
    state.eta = 0.0;
    state.f = 0.0;
    state.fp = 0.0;
    state.fpp = kBlasiusWallSecondDerivative;
    table_.push_back(state);

    for (int step = 0; step < numSteps; ++step) {
      const BlasiusValue k1 = derivative(state);
      const BlasiusValue k2 =
          derivative(addScaled(state, k1, 0.5 * kBlasiusEtaStep));
      const BlasiusValue k3 =
          derivative(addScaled(state, k2, 0.5 * kBlasiusEtaStep));
      const BlasiusValue k4 =
          derivative(addScaled(state, k3, kBlasiusEtaStep));

      state.eta += kBlasiusEtaStep;
      state.f += (kBlasiusEtaStep / 6.0) *
                 (k1.f + 2.0 * k2.f + 2.0 * k3.f + k4.f);
      state.fp += (kBlasiusEtaStep / 6.0) *
                  (k1.fp + 2.0 * k2.fp + 2.0 * k3.fp + k4.fp);
      state.fpp += (kBlasiusEtaStep / 6.0) *
                   (k1.fpp + 2.0 * k2.fpp + 2.0 * k3.fpp + k4.fpp);
      table_.push_back(state);
    }
  }

  std::vector<BlasiusValue> table_;
};

double effectivePlateDistance(double x) {
  return std::max(x - kLeadingEdgeX, kLeadingEdgeRegularization);
}

double kinematicViscosityInf() { return kDynamicViscosity / kDensityInf; }

double blasiusEta(double x, double y) {
  const double xEff = effectivePlateDistance(x);
  return (y - kYBottom) *
         std::sqrt(kVelocityInf / (kinematicViscosityInf() * xEff));
}

double requestedBlasiusEta(double x, double y) {
  const double xEff = effectivePlateDistance(x);
  return (y - kYBottom) *
         std::sqrt(kDensityInf * kVelocityInf / (2.0 * kDynamicViscosity * xEff));
}

PrimitiveState blasiusPrimitiveState(const BlasiusProfile& blasius, double x,
                                     double y) {
  const double xEff = effectivePlateDistance(x);
  const double eta = blasiusEta(x, y);
  const BlasiusValue value = blasius.evaluate(eta);

  PrimitiveState primitive;
  primitive.density = kDensityInf;
  primitive.velocityX = kVelocityInf * value.fp;
  primitive.velocityY =
      0.5 * std::sqrt(kinematicViscosityInf() * kVelocityInf / xEff) *
      (value.eta * value.fp - value.f);
  primitive.pressure = kPressureInf;
  return primitive;
}

Eigen::Vector4d conservativeFromPrimitive(const dgsem::EulerEquation2D& equation,
                                          const PrimitiveState& primitive) {
  return equation.primitiveToConservative(
      primitive.density, primitive.velocityX, primitive.velocityY,
      primitive.pressure);
}

class PrimitiveFunctionEulerBoundary2D final
    : public dgsem::HyperbolicBoundaryCondition2D {
 public:
  PrimitiveFunctionEulerBoundary2D(const BlasiusProfile& blasius,
                                   bool useBlasiusProfile)
      : blasius_(blasius), useBlasiusProfile_(useBlasiusProfile) {}

  std::string name() const override { return "PrimitiveFunctionEulerBoundary2D"; }

  void validateForEquation(
      const dgsem::HyperbolicEquation2D& equation) const override {
    if (dynamic_cast<const dgsem::EulerEquation2D*>(&equation) == nullptr) {
      throw std::invalid_argument(
          "PrimitiveFunctionEulerBoundary2D requires EulerEquation2D.");
    }
  }

  Eigen::VectorXd exteriorState(
      const dgsem::HyperbolicEquation2D& equation,
      const dgsem::HyperbolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorState, double time) const override {
    (void)interiorState;
    (void)time;
    const auto& eulerEquation =
        dynamic_cast<const dgsem::EulerEquation2D&>(equation);
    PrimitiveState primitive;
    if (useBlasiusProfile_) {
      primitive = blasiusPrimitiveState(blasius_, faceGeometry.coordinate(0),
                                        faceGeometry.coordinate(1));
    } else {
      primitive = {kDensityInf, kVelocityInf, 0.0, kPressureInf};
    }
    return conservativeFromPrimitive(eulerEquation, primitive);
  }

 private:
  const BlasiusProfile& blasius_;
  bool useBlasiusProfile_ = false;
};

class PrimitiveFunctionParabolicBoundary2D final
    : public dgsem::ParabolicBoundaryCondition2D {
 public:
  PrimitiveFunctionParabolicBoundary2D(const BlasiusProfile& blasius,
                                       bool useBlasiusProfile)
      : blasius_(blasius), useBlasiusProfile_(useBlasiusProfile) {}

  std::string name() const override {
    return "PrimitiveFunctionParabolicBoundary2D";
  }

  void validateForDiffusion(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion)
      const override {
    (void)diffusion;
  }

  Eigen::VectorXd boundaryGradientVariables(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion,
      const dgsem::ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override {
    (void)diffusion;
    (void)interiorGradientVariables;
    (void)time;
    PrimitiveState primitive;
    if (useBlasiusProfile_) {
      primitive = blasiusPrimitiveState(blasius_, faceGeometry.coordinate(0),
                                        faceGeometry.coordinate(1));
    } else {
      primitive = {kDensityInf, kVelocityInf, 0.0, kPressureInf};
    }

    Eigen::Vector4d values = Eigen::Vector4d::Zero();
    values(dgsem::CompressibleNavierStokesDiffusion2D::kDensityIndex) =
        primitive.density;
    values(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex) =
        primitive.velocityX;
    values(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) =
        primitive.velocityY;
    values(dgsem::CompressibleNavierStokesDiffusion2D::kTemperatureIndex) =
        primitive.pressure / primitive.density;
    return values;
  }

  Eigen::VectorXd normalViscousFlux(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion,
      const dgsem::ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override {
    const Eigen::VectorXd boundaryVariables =
        boundaryGradientVariables(diffusion, faceGeometry,
                                  interiorGradientVariables, time);
    return diffusion.normalViscousFlux(boundaryVariables,
                                       interiorGradientVariablesX,
                                       interiorGradientVariablesY,
                                       faceGeometry.outwardNormal);
  }

 private:
  const BlasiusProfile& blasius_;
  bool useBlasiusProfile_ = false;
};

class SymmetryParabolicBoundary2D final
    : public dgsem::ParabolicBoundaryCondition2D {
 public:
  std::string name() const override { return "SymmetryParabolicBoundary2D"; }

  void validateForDiffusion(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion)
      const override {
    (void)diffusion;
  }

  Eigen::VectorXd boundaryGradientVariables(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion,
      const dgsem::ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      double time) const override {
    (void)diffusion;
    (void)faceGeometry;
    (void)time;
    Eigen::Vector4d values = interiorGradientVariables;
    values(dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex) = 0.0;
    return values;
  }

  Eigen::VectorXd normalViscousFlux(
      const dgsem::CompressibleViscousDiffusionModel2D& diffusion,
      const dgsem::ParabolicFaceGeometry2D& faceGeometry,
      const Eigen::VectorXd& interiorGradientVariables,
      const Eigen::VectorXd& interiorGradientVariablesX,
      const Eigen::VectorXd& interiorGradientVariablesY,
      double time) const override {
    (void)diffusion;
    (void)faceGeometry;
    (void)interiorGradientVariables;
    (void)interiorGradientVariablesX;
    (void)interiorGradientVariablesY;
    (void)time;
    return Eigen::Vector4d::Zero();
  }
};

PrimitiveState freestreamPrimitiveState() {
  return {kDensityInf, kVelocityInf, 0.0, kPressureInf};
}

PrimitiveState referencePrimitiveState(const BlasiusProfile& blasius, double x,
                                       double y) {
  if (x < kLeadingEdgeX) {
    return freestreamPrimitiveState();
  }
  return blasiusPrimitiveState(blasius, x, y);
}

Diagnostics computeDiagnostics(
    const dgsem::EulerEquation2D& equation,
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::Field2D& state) {
  Diagnostics diagnostics;

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double density = primitive(0);
      const double velocityX = primitive(1);
      const double velocityY = primitive(2);
      const double pressure = primitive(3);
      const double temperature = pressure / density;
      const double velocitySquared =
          velocityX * velocityX + velocityY * velocityY;
      const double weight =
          spatial.reference().weights()(node) *
          spatial.mesh().jacobians()(node, element);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      diagnostics.mass += weight * density;
      diagnostics.totalEnergy +=
          weight * conservative(dgsem::EulerEquation2D::kEnergyIndex);
      diagnostics.kineticEnergy += weight * 0.5 * density * velocitySquared;
      diagnostics.minDensity = std::min(diagnostics.minDensity, density);
      diagnostics.maxDensity = std::max(diagnostics.maxDensity, density);
      diagnostics.minPressure = std::min(diagnostics.minPressure, pressure);
      diagnostics.maxPressure = std::max(diagnostics.maxPressure, pressure);
      diagnostics.minTemperature =
          std::min(diagnostics.minTemperature, temperature);
      diagnostics.maxTemperature =
          std::max(diagnostics.maxTemperature, temperature);
      diagnostics.maxMach = std::max(diagnostics.maxMach, mach);
    }
  }

  return diagnostics;
}

SolveSummary solveWithCfl(
    const dgsem::DGHyperbolicParabolicOperator2D& spatial,
    const dgsem::HyperbolicParabolicTimeIntegrator2D& integrator,
    const dgsem::Field2D& initialState, double t0, double tEnd, double cfl,
    double cflParabolic) {
  SolveSummary summary;
  summary.state = initialState;

  double time = t0;
  while (time < tEnd) {
    const double dtEstimate =
        spatial.estimateHyperbolicParabolicDt(summary.state, cfl,
                                              cflParabolic);
    const double dt = std::min(dtEstimate, tEnd - time);
    integrator.step(spatial, summary.state, time, dt);
    summary.minDt = std::min(summary.minDt, dt);
    summary.maxDt = std::max(summary.maxDt, dt);
    time += dt;
    ++summary.numSteps;
  }
  if (summary.numSteps == 0) {
    summary.minDt = 0.0;
  }
  return summary;
}

void writeSolutionCsv(const std::filesystem::path& path,
                      const dgsem::EulerEquation2D& equation,
                      const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                      const BlasiusProfile& blasius,
                      const dgsem::Field2D& state, double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open solution CSV output file: " +
                             path.string());
  }

  out << "time,element,node,x,y,eta,rho,u,u_blasius,u_error,v,v_blasius,"
         "v_error,T,p,mach,total_energy\n";
  out << std::setprecision(16);

  for (int element = 0; element < spatial.numElements(); ++element) {
    for (int node = 0; node < spatial.numNodesPerElement(); ++node) {
      const Eigen::Vector4d conservative = nodalState(state, node, element);
      const Eigen::Vector4d primitive =
          equation.conservativeToPrimitive(conservative);
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const PrimitiveState reference = referencePrimitiveState(blasius, x, y);
      const double eta = requestedBlasiusEta(x, y);
      const double temperature = primitive(3) / primitive(0);
      const double velocitySquared =
          primitive(1) * primitive(1) + primitive(2) * primitive(2);
      const double mach =
          std::sqrt(velocitySquared) / equation.soundSpeed(conservative);

      out << timeValue << ',' << element << ',' << node << ',' << x << ','
          << y << ',' << eta << ',' << primitive(0) << ',' << primitive(1)
          << ',' << reference.velocityX << ','
          << (primitive(1) - reference.velocityX) << ',' << primitive(2)
          << ',' << reference.velocityY << ','
          << (primitive(2) - reference.velocityY) << ',' << temperature << ','
          << primitive(3) << ',' << mach << ','
          << conservative(dgsem::EulerEquation2D::kEnergyIndex) << '\n';
    }
  }
}

void writeWallCsv(const std::filesystem::path& path,
                  const dgsem::DGHyperbolicParabolicOperator2D& spatial,
                  const dgsem::Field2D& state, double timeValue) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open wall CSV output file: " +
                             path.string());
  }

  const dgsem::ParabolicGradient2D gradient = spatial.computeGradient(state);
  const auto& faceNodeIndices = spatial.reference().faceNodeIndices();
  const double dynamicPressure = 0.5 * kDensityInf * kVelocityInf * kVelocityInf;

  out << "time,element,node,x,y,re_x,tau_wall,cf,cf_blasius\n";
  out << std::setprecision(16);
  for (const auto& boundaryFace : spatial.parabolicOperator().meshCache().boundaryFaces) {
    if (boundaryFace.boundaryName != "wall") {
      continue;
    }
    const int element = boundaryFace.element;
    const int localFace = boundaryFace.localFace;
    for (int localNode = 0; localNode < spatial.numFaceNodes(); ++localNode) {
      const int node = faceNodeIndices(localFace, localNode);
      const double x = spatial.physicalNodesX()(node, element);
      const double y = spatial.physicalNodesY()(node, element);
      const double velocityXy =
          gradient.dWdy().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityXIndex)(
              node, element);
      const double velocityYx =
          gradient.dWdx().var(
              dgsem::CompressibleNavierStokesDiffusion2D::kVelocityYIndex)(
              node, element);
      const double tauWall =
          kDynamicViscosity * (velocityXy + velocityYx);
      const double cf = tauWall / dynamicPressure;
      const double reX =
          kDensityInf * kVelocityInf * effectivePlateDistance(x) /
          kDynamicViscosity;
      const double cfBlasius = 0.664 / std::sqrt(reX);

      out << timeValue << ',' << element << ',' << node << ',' << x << ','
          << y << ',' << reX << ',' << tauWall << ',' << cf << ','
          << cfBlasius << '\n';
    }
  }
}

void writeDiagnosticsCsv(const std::filesystem::path& path,
                         const Diagnostics& initial,
                         const Diagnostics& final,
                         const SolveSummary& solveSummary) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open diagnostics CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "stage,mass,total_energy,kinetic_energy,min_density,max_density,"
         "min_pressure,max_pressure,min_temperature,max_temperature,max_mach,"
         "num_steps,min_dt,max_dt\n";
  const auto writeRow = [&](const char* stage, const Diagnostics& diagnostics,
                            bool includeSolveSummary) {
    out << stage << ',' << diagnostics.mass << ',' << diagnostics.totalEnergy
        << ',' << diagnostics.kineticEnergy << ',' << diagnostics.minDensity
        << ',' << diagnostics.maxDensity << ',' << diagnostics.minPressure
        << ',' << diagnostics.maxPressure << ',' << diagnostics.minTemperature
        << ',' << diagnostics.maxTemperature << ',' << diagnostics.maxMach
        << ',';
    if (includeSolveSummary) {
      out << solveSummary.numSteps << ',' << solveSummary.minDt << ','
          << solveSummary.maxDt;
    } else {
      out << ",,";
    }
    out << '\n';
  };
  writeRow("initial", initial, false);
  writeRow("final", final, true);
}

void writeMetadataCsv(const std::filesystem::path& path,
                      const dgsem::OrthonormalLegendre2D& reference,
                      const dgsem::CompressibleNavierStokesDiffusion2D& diffusion,
                      const Diagnostics& initial, const Diagnostics& final,
                      const SolveSummary& solveSummary) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV output file: " +
                             path.string());
  }

  out << std::setprecision(16);
  out << "degree,num_elements_x,num_elements_y,x_left,x_right,y_bottom,y_top,"
         "gamma,prandtl,mach_inf,density_inf,velocity_inf,pressure_inf,"
         "temperature_inf,wall_temperature,reynolds_length,dynamic_viscosity,"
         "thermal_conductivity,leading_edge_x,leading_edge_regularization,"
         "cfl,cfl_parabolic,time_end,"
         "cond_v,num_steps,min_dt,max_dt,initial_mass,final_mass,"
         "initial_total_energy,final_total_energy,initial_kinetic_energy,"
         "final_kinetic_energy,final_min_density,final_max_density,"
         "final_min_pressure,final_max_pressure,final_min_temperature,"
         "final_max_temperature,final_max_mach\n";
  out << kDegree << ',' << kNumElementsX << ',' << kNumElementsY << ','
      << kXLeft << ',' << kXRight << ',' << kYBottom << ',' << kYTop << ','
      << kGamma << ',' << kPrandtl << ',' << kMachInf << ','
      << kDensityInf << ',' << kVelocityInf << ',' << kPressureInf << ','
      << kTemperatureInf << ',' << kWallTemperature << ','
      << kReynoldsLength << ','
      << kDynamicViscosity << ',' << diffusion.thermalConductivity() << ','
      << kLeadingEdgeX << ',' << kLeadingEdgeRegularization << ','
      << kCfl << ',' << kCflParabolic << ','
      << kEndTime << ',' << reference.vandermondeConditionNumber() << ','
      << solveSummary.numSteps << ',' << solveSummary.minDt << ','
      << solveSummary.maxDt << ',' << initial.mass << ',' << final.mass << ','
      << initial.totalEnergy << ',' << final.totalEnergy << ','
      << initial.kineticEnergy << ',' << final.kineticEnergy << ','
      << final.minDensity << ',' << final.maxDensity << ','
      << final.minPressure << ',' << final.maxPressure << ','
      << final.minTemperature << ',' << final.maxTemperature << ','
      << final.maxMach << '\n';
}

}  // namespace

int main() {
  const BlasiusProfile blasius;
  const dgsem::OrthonormalLegendre2D reference(kDegree);
  auto mesh = buildFlatPlateMesh(reference);
  auto equation = std::make_shared<dgsem::EulerEquation2D>(kGamma);
  auto surfaceFlux = std::make_shared<dgsem::RusanovFlux2D>();
  auto hyperbolicBoundary =
      std::make_shared<dgsem::HyperbolicBoundaryRegistry2D>();
  dgsem::EulerPrimitiveState2D freestreamState;
  freestreamState.density = kDensityInf;
  freestreamState.velocityX = kVelocityInf;
  freestreamState.velocityY = 0.0;
  freestreamState.pressure = kPressureInf;
  hyperbolicBoundary
      ->registerBoundary(
          "inlet",
          std::make_shared<dgsem::SubsonicInflowEulerBoundary2D>(
              freestreamState))
      .registerBoundary(
          "farfield",
          std::make_shared<dgsem::SubsonicInflowEulerBoundary2D>(
              freestreamState))
      .registerBoundary("outlet",
                        std::make_shared<dgsem::SubsonicOutflowEulerBoundary2D>(
                            kPressureInf))
      .registerBoundary("symmetry",
                        std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      .registerBoundary("wall",
                        std::make_shared<dgsem::SlipWallEulerBoundary2D>())
      ;

  auto volumeFlux = std::make_shared<dgsem::EulerRanochaFlux2D>();
  auto volumeIntegral =
      std::make_shared<dgsem::FluxDifferencingVolumeIntegral2D>(volumeFlux);
  auto diffusion =
      std::make_shared<dgsem::CompressibleNavierStokesDiffusion2D>(
          *equation, kDynamicViscosity, kPrandtl);
  auto parabolicBoundary =
      std::make_shared<dgsem::ParabolicBoundaryRegistry2D>();
  parabolicBoundary
      ->registerBoundary(
          "inlet",
          std::make_shared<PrimitiveFunctionParabolicBoundary2D>(blasius, false))
      .registerBoundary(
          "farfield",
          std::make_shared<PrimitiveFunctionParabolicBoundary2D>(blasius, false))
      .registerBoundary("outlet",
                        std::make_shared<dgsem::ExtrapolateParabolicBoundary2D>())
      .registerBoundary("symmetry",
                        std::make_shared<SymmetryParabolicBoundary2D>())
      .registerBoundary(
          "wall",
          std::make_shared<dgsem::NoSlipIsothermalWallNavierStokesBoundary2D>(
              Eigen::Vector2d(0.0, 0.0), kWallTemperature));

  dgsem::DGSpatialOperator2D hyperbolic(reference, mesh, equation, surfaceFlux,
                                        hyperbolicBoundary, volumeIntegral);
  auto parabolic = std::make_shared<dgsem::BR1ParabolicOperator2D>(reference, mesh, diffusion,
                                          parabolicBoundary);
  dgsem::DGHyperbolicParabolicOperator2D spatial(hyperbolic, parabolic);
  dgsem::RK4HyperbolicParabolicIntegrator2D integrator;

  const dgsem::Field2D initialState = spatial.sample([&](double x, double y) {
    return conservativeFromPrimitive(*equation,
                                     referencePrimitiveState(blasius, x, y));
  });
  const Diagnostics initialDiagnostics =
      computeDiagnostics(*equation, spatial, initialState);

  const SolveSummary solveSummary = solveWithCfl(
      spatial, integrator, initialState, 0.0, kEndTime, kCfl, kCflParabolic);
  const Diagnostics finalDiagnostics =
      computeDiagnostics(*equation, spatial, solveSummary.state);

  const std::filesystem::path outputDir =
      "docs/results/2d/navier_stokes/flat_plate_boundary_layer";
  std::filesystem::create_directories(outputDir);
  const std::filesystem::path solutionCsvPath =
      outputDir / "dgsem2d_navier_stokes_flat_plate_boundary_layer_solution.csv";
  const std::filesystem::path wallCsvPath =
      outputDir / "dgsem2d_navier_stokes_flat_plate_boundary_layer_wall.csv";
  const std::filesystem::path diagnosticsCsvPath =
      outputDir / "dgsem2d_navier_stokes_flat_plate_boundary_layer_diagnostics.csv";
  const std::filesystem::path metadataCsvPath =
      outputDir / "dgsem2d_navier_stokes_flat_plate_boundary_layer_metadata.csv";

  writeSolutionCsv(solutionCsvPath, *equation, spatial, blasius,
                   solveSummary.state, kEndTime);
  writeWallCsv(wallCsvPath, spatial, solveSummary.state, kEndTime);
  writeDiagnosticsCsv(diagnosticsCsvPath, initialDiagnostics, finalDiagnostics,
                      solveSummary);
  writeMetadataCsv(metadataCsvPath, reference, *diffusion, initialDiagnostics,
                   finalDiagnostics, solveSummary);

  std::cout << "DGSEM 2D Navier-Stokes flat-plate boundary-layer example\n";
  std::cout << "Equation       : " << equation->name() << "\n";
  std::cout << "Diffusion      : " << diffusion->name() << "\n";
  std::cout << "Surface flux   : " << surfaceFlux->name() << "\n";
  std::cout << "Volume integral: " << volumeIntegral->name() << "\n";
  std::cout << "Hyperbolic BC  : " << hyperbolicBoundary->name() << "\n";
  std::cout << "Parabolic BC   : " << parabolicBoundary->name() << "\n";
  std::cout << "Integrator     : RK4HyperbolicParabolic\n";
  std::cout << "N = " << kDegree << ", Nx = " << kNumElementsX
            << ", Ny = " << kNumElementsY << ", tEnd = " << kEndTime
            << ", CFL = " << kCfl
            << ", CFL_parabolic = " << kCflParabolic << "\n";
  std::cout << "M_inf = " << kMachInf << ", Re_L = " << kReynoldsLength
            << ", mu = " << diffusion->dynamicViscosity()
            << ", Pr = " << diffusion->prandtlNumber()
            << ", kappa = " << diffusion->thermalConductivity() << "\n";
  std::cout << "Steps/minDt/maxDt          = " << solveSummary.numSteps
            << " / " << solveSummary.minDt << " / " << solveSummary.maxDt
            << "\n";
  std::cout << "Mass initial/final         = " << initialDiagnostics.mass
            << " / " << finalDiagnostics.mass << "\n";
  std::cout << "Final rho min/max          = " << finalDiagnostics.minDensity
            << " / " << finalDiagnostics.maxDensity << "\n";
  std::cout << "Final p min/max            = " << finalDiagnostics.minPressure
            << " / " << finalDiagnostics.maxPressure << "\n";
  std::cout << "Final T min/max            = " << finalDiagnostics.minTemperature
            << " / " << finalDiagnostics.maxTemperature << "\n";
  std::cout << "Final max Mach             = " << finalDiagnostics.maxMach
            << "\n";
  std::cout << "Solution CSV               : " << solutionCsvPath << "\n";
  std::cout << "Wall CSV                   : " << wallCsvPath << "\n";
  std::cout << "Diagnostics CSV            : " << diagnosticsCsvPath << "\n";
  std::cout << "Metadata CSV               : " << metadataCsvPath << "\n";

  return 0;
}
