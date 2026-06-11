#include "dgsem/utils/mpi_environment.hpp"
#include "dgsem/utils/mpi_logger.hpp"

#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void requireEqual(const std::string& actual, const std::string& expected,
                  const char* message) {
  if (actual != expected) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main(int argc, char** argv) {
  dgsem::MPIEnvironment mpi(argc, argv);

  std::ostringstream output;
  std::ostringstream error;
  dgsem::RankAwareLogger logger(mpi, output, error);

  logger.root() << "root output";
  logger.rootError() << "root error";
  if (mpi.isRoot()) {
    requireEqual(output.str(), "root output",
                 "RankAwareLogger root output mismatch.");
    requireEqual(error.str(), "root error",
                 "RankAwareLogger root error mismatch.");
  } else {
    require(output.str().empty(),
            "RankAwareLogger should suppress non-root output.");
    require(error.str().empty(),
            "RankAwareLogger should suppress non-root error output.");
  }

  output.str("");
  output.clear();
  error.str("");
  error.clear();
  logger.all() << logger.rankPrefix() << "all output";
  logger.allError() << logger.rankPrefix() << "all error";
  const std::string expectedPrefix =
      "[rank " + std::to_string(mpi.rank()) + "/" +
      std::to_string(mpi.size()) + "] ";
  requireEqual(output.str(), expectedPrefix + "all output",
               "RankAwareLogger all-rank output mismatch.");
  requireEqual(error.str(), expectedPrefix + "all error",
               "RankAwareLogger all-rank error output mismatch.");

  output.str("");
  output.clear();
  error.str("");
  error.clear();
  const int lastRank = mpi.size() - 1;
  dgsem::RankAwareLogger lastRankLogger(mpi.rank(), mpi.size(), output, error,
                                        lastRank);
  lastRankLogger.root() << "last rank root";
  if (mpi.rank() == lastRank) {
    requireEqual(output.str(), "last rank root",
                 "RankAwareLogger custom root output mismatch.");
  } else {
    require(output.str().empty(),
            "RankAwareLogger custom root should suppress other ranks.");
  }

  bool caught = false;
  try {
    dgsem::RankAwareLogger invalid(-1, mpi.size(), output, error);
    (void)invalid;
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  require(caught, "RankAwareLogger should reject invalid ranks.");

  return 0;
}
