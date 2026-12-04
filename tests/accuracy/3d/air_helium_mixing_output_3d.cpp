#include "tests/common/test_utils_3d.hpp"
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <iostream>

namespace {
using dgsem::test::require;
using Row = std::map<std::string, std::string>;
std::vector<std::string> split(const std::string& line) {
  std::stringstream input(line); std::string value; std::vector<std::string> result;
  while (std::getline(input, value, ',')) result.push_back(value);
  return result;
}
std::vector<Row> read(const std::filesystem::path& path) {
  std::ifstream input(path); std::string line;
  require(bool(input) && bool(std::getline(input, line)), ("Missing output CSV: " + path.string()).c_str());
  const auto header = split(line); std::vector<Row> rows;
  while (std::getline(input, line)) {
    const auto values = split(line); require(values.size() == header.size(), "CSV column count mismatch.");
    Row row; for (std::size_t i = 0; i < header.size(); ++i) row[header[i]] = values[i]; rows.push_back(std::move(row));
  }
  return rows;
}
double number(const Row& row, const std::string& key) {
  const double value = std::stod(row.at(key)); require(std::isfinite(value), ("Nonfinite output field: " + key).c_str()); return value;
}
void validate(const std::filesystem::path& directory, int ranks) {
  const auto rows = read(directory / "air_helium_mixing_3d_mpi_history.csv");
  int finals = 0;
  for (const auto& row : rows) {
    require(row.at("time").find_first_of("eE") == std::string::npos, "Physical time must be decimal.");
    require(number(row, "mpi_ranks") == ranks && number(row, "degree") == 3, "Wrong mixing output metadata.");
    for (const auto* key : {"rho_min", "pressure_min", "temperature_min", "theta_min"}) require(number(row, key) > 0, "Nonpositive mixing state.");
    require(number(row, "Y_He_min") >= 0 && number(row, "Y_He_max") <= 1, "Invalid mass fraction.");
    require(number(row, "species_flux_sum_linf") == 0 && number(row, "theta_viscous_flux_linf") == 0,
        "Total species/theta viscous flux must be zero.");
    for (const auto* key : {"mass_air_relative_change", "mass_helium_relative_change", "energy_relative_change"})
      require(std::abs(number(row, key)) < 2e-10, "Source-free periodic conservation drift.");
    require(number(row, "positivity_failed") == 0, "Mixing positivity failed.");
    if (row.at("sample") == "Final") {
      ++finals;
      require(number(row, "time") == 5e-9 && number(row, "steps") > 0, "Incorrect final physical time.");
      require(number(row, "Y_He_rms_l2_error") > 0 && number(row, "Y_He_reference_gap_rms_l2") > 0 &&
          number(row, "expected_order") == 4, "Missing reference error/uncertainty/order output.");
      require(number(row, "diffusion_enthalpy_rhs_linf") > 1 && number(row, "J_He_rhs_linf") > 1e-5,
          "Different-cp diffusion enthalpy/species flux was not exercised.");
    }
  }
  require(finals == 2, "One final history row per mesh is required.");
  for (int k : {3, 6}) for (auto sample : {"initial", "final"}) {
    const auto profile = read(directory / ("mixing_k" + std::to_string(k) + "_" + sample + "_profile.csv"));
    require(profile.size() == 32, "Wrong profile sample count.");
    for (std::size_t i = 0; i < profile.size(); ++i) {
      require(std::abs(number(profile[i], "phase") - double(i) / 32) < 1e-15, "Missing/duplicate profile owner.");
      for (const auto* key : {"density", "pressure_theta", "temperature", "theta"}) require(number(profile[i], key) > 0, "Invalid profile state.");
      for (const auto& entry : profile[i]) number(profile[i], entry.first);
    }
  }
}
void compare(const std::filesystem::path& a, const std::filesystem::path& b) {
  const auto rowsA = read(a / "air_helium_mixing_3d_mpi_history.csv");
  const auto rowsB = read(b / "air_helium_mixing_3d_mpi_history.csv");
  std::vector<Row> finalsA, finalsB;
  for (const auto& row : rowsA) if (row.at("sample") == "Final") finalsA.push_back(row);
  for (const auto& row : rowsB) if (row.at("sample") == "Final") finalsB.push_back(row);
  require(finalsA.size() == finalsB.size(), "MPI histories differ in mesh count.");
  for (std::size_t i = 0; i < finalsA.size(); ++i)
    require(std::abs(number(finalsA[i], "Y_He_rms_l2_error") - number(finalsB[i], "Y_He_rms_l2_error")) < 2e-13,
        "MPI rank count changed the reference error.");
  for (int k : {3, 6}) {
    const auto name = "mixing_k" + std::to_string(k) + "_final_profile.csv";
    const auto x = read(a / name), y = read(b / name);
    require(x.size() == y.size(), "MPI profiles differ in sample count.");
    for (std::size_t i = 0; i < x.size(); ++i) for (const auto& entry : x[i]) {
      const double vx = number(x[i], entry.first), vy = number(y[i], entry.first);
      require(std::abs(vx - vy) < 5e-11 * (1 + std::abs(vx)), ("MPI profile changed field " + entry.first).c_str());
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 4, "Expected output directory, rank count, and serial comparison directory.");
    validate(argv[1], std::stoi(argv[2])); compare(argv[1], argv[3]);
    std::cout << "Mixing MPI profiles, finite states, source-free conservation and reference diagnostics verified.\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
