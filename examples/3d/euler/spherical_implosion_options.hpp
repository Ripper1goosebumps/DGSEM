#pragma once

#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace dgsem::examples::spherical_implosion {

inline std::map<std::string, std::string> options(int argc, char** argv) {
  std::map<std::string, std::string> result;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument == "--help") { result["help"] = "true"; continue; }
    if (argument.rfind("--", 0) != 0) throw std::invalid_argument("Expected --option=value.");
    const auto equal = argument.find('=');
    const auto key = argument.substr(2, equal == std::string::npos ? equal : equal - 2);
    std::string value;
    if (equal != std::string::npos) value = argument.substr(equal + 1);
    else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) value = argv[++i];
    if (key.empty() || value.empty() || !result.emplace(key, value).second)
      throw std::invalid_argument("Missing value or duplicate option: " + argument);
  }
  return result;
}
inline double real(const std::string& text) {
  std::size_t used = 0;
  const double result = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(result)) throw std::invalid_argument("Expected a finite number: " + text);
  return result;
}
inline int integer(const std::string& text) {
  std::size_t used = 0;
  const int result = std::stoi(text, &used);
  if (used != text.size()) throw std::invalid_argument("Expected an integer: " + text);
  return result;
}
inline bool boolean(const std::string& text) {
  if (text == "true" || text == "1") return true;
  if (text == "false" || text == "0") return false;
  throw std::invalid_argument("Expected true or false.");
}
inline std::vector<int> meshList(const std::string& text) {
  std::vector<int> values;
  std::size_t start = 0;
  while (start <= text.size()) {
    const auto end = text.find(',', start);
    values.push_back(integer(text.substr(start, end == std::string::npos ? end : end - start)));
    if (end == std::string::npos) break;
    start = end + 1;
  }
  return values;
}
} // namespace dgsem::examples::spherical_implosion
