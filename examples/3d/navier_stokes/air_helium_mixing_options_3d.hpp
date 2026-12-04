#pragma once

#include "air_helium_mixing_layer_3d.hpp"

namespace dgsem::examples::air_helium {

struct Options {
  Parameters physical;
  int degree = 3, logInterval = 500, maxSteps = 1000000;
  int referencePoints = 512, referenceMaxSteps = 1000000, profilePoints = 512;
  std::vector<int> meshes{10, 20, 40};
  double cfl = 0.15, cflParabolic = 0.15, referenceCfl = 0.25, referenceCflParabolic = 0.12;
  std::string integrator = "rk4", form = "split", flux = "hllc";
  std::filesystem::path output = "docs/results/3d/navier_stokes/air_helium_mixing_layer_mpi";
  std::filesystem::path referenceFile;
  bool vtk = false;
};

inline double finiteNumber(const std::string& text) {
  std::size_t count = 0; const double value = std::stod(text, &count);
  if (count != text.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid finite number: " + text);
  return value;
}
inline int integer(const std::string& text) {
  std::size_t count = 0; const int value = std::stoi(text, &count);
  if (count != text.size()) throw std::invalid_argument("Invalid integer: " + text);
  return value;
}
inline Options parse(int argc, char** argv) {
  Options c;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]); const auto separator = argument.find('=');
    if (separator == std::string::npos) throw std::invalid_argument("Expected --key=value.");
    const auto key = argument.substr(0, separator), value = argument.substr(separator + 1);
    if (key == "--degree") c.degree = integer(value);
    else if (key == "--meshes") {
      c.meshes.clear();
      if (value.empty() || value.back() == ',') throw std::invalid_argument("Empty mesh list.");
      std::stringstream list(value); std::string token;
      while (std::getline(list, token, ',')) c.meshes.push_back(integer(token));
    } else if (key == "--length") c.physical.length = finiteNumber(value);
    else if (key == "--t-end") c.physical.end = finiteNumber(value);
    else if (key == "--pressure") c.physical.pressure = finiteNumber(value);
    else if (key == "--temperature") c.physical.temperature = finiteNumber(value);
    else if (key == "--temperature-amplitude") c.physical.temperatureAmplitude = finiteNumber(value);
    else if (key == "--y-low") c.physical.yLow = finiteNumber(value);
    else if (key == "--y-high") c.physical.yHigh = finiteNumber(value);
    else if (key == "--layer-width") c.physical.width = finiteNumber(value);
    else if (key == "--mu") c.physical.mu = finiteNumber(value);
    else if (key == "--kappa") c.physical.kappa = finiteNumber(value);
    else if (key == "--diffusivity") c.physical.diffusivity = finiteNumber(value);
    else if (key == "--velocity") {
      std::stringstream input(value); std::string token;
      for (int d = 0; d < 3; ++d) {
        if (!std::getline(input, token, ',')) throw std::invalid_argument("Velocity requires three components.");
        c.physical.velocity(d) = finiteNumber(token);
      }
      if (std::getline(input, token, ',') || value.back() == ',') throw std::invalid_argument("Velocity requires exactly three components.");
    } else if (key == "--transport") c.physical.transport = value;
    else if (key == "--direction") c.physical.direction = value;
    else if (key == "--cfl") c.cfl = finiteNumber(value);
    else if (key == "--cfl-parabolic") c.cflParabolic = finiteNumber(value);
    else if (key == "--reference-cfl") c.referenceCfl = finiteNumber(value);
    else if (key == "--reference-cfl-parabolic") c.referenceCflParabolic = finiteNumber(value);
    else if (key == "--reference-points") c.referencePoints = integer(value);
    else if (key == "--reference-max-steps") c.referenceMaxSteps = integer(value);
    else if (key == "--reference-file") { if (value.empty()) throw std::invalid_argument("Empty reference file."); c.referenceFile = value; }
    else if (key == "--profile-points") c.profilePoints = integer(value);
    else if (key == "--max-steps") c.maxSteps = integer(value);
    else if (key == "--log-interval") c.logInterval = integer(value);
    else if (key == "--integrator") c.integrator = value;
    else if (key == "--volume-form") c.form = value;
    else if (key == "--flux") c.flux = value;
    else if (key == "--output-dir") c.output = value;
    else if (key == "--vtk") {
      if (value != "true" && value != "false") throw std::invalid_argument("VTK: true or false.");
      c.vtk = value == "true";
    } else throw std::invalid_argument("Unknown mixing-layer option: " + key);
  }
  c.physical.validate();
  if (c.degree < 1 || c.degree > 64 || c.meshes.empty() || c.logInterval < 0 || c.maxSteps < 1 ||
      c.referenceMaxSteps < 1 || c.referencePoints < 16 || c.referencePoints > 524288 ||
      c.profilePoints < 16 || c.profilePoints > 1048576 || c.output.empty() ||
      c.cfl <= 0 || c.cflParabolic <= 0 || c.referenceCfl <= 0 || c.referenceCfl > 0.5 ||
      c.referenceCflParabolic <= 0 || c.referenceCflParabolic > 0.2)
    throw std::invalid_argument("Invalid mixing-layer degree/grid/output/step/CFL settings.");
  int last = 0;
  for (int k : c.meshes) {
    if (k <= last || k > std::numeric_limits<int>::max() / k / k)
      throw std::invalid_argument("Meshes must be positive, increasing, and fit integer element indices.");
    last = k;
  }
  if (c.integrator != "rk4" && c.integrator != "ssprk3" && c.integrator != "ck2n54")
    throw std::invalid_argument("Integrator: rk4, ssprk3 or ck2n54.");
  if (c.form != "split" && c.form != "standard") throw std::invalid_argument("Volume form: split or standard.");
  if (c.flux != "hllc" && c.flux != "rusanov") throw std::invalid_argument("Flux: hllc or rusanov.");
  return c;
}

}  // namespace dgsem::examples::air_helium
