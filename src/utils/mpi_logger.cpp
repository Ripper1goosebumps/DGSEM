#include "dgsem/utils/mpi_logger.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace dgsem {
namespace {

void validateLoggerConfig(int rank, int size, int root) {
  if (size <= 0) {
    throw std::invalid_argument("RankAwareLogger requires size > 0.");
  }
  if (rank < 0 || rank >= size) {
    throw std::invalid_argument("RankAwareLogger requires 0 <= rank < size.");
  }
  if (root < 0 || root >= size) {
    throw std::invalid_argument("RankAwareLogger requires 0 <= root < size.");
  }
}

}  // namespace

RankAwareLogger::RankAwareLogger(const MPIEnvironment& environment, int root)
    : RankAwareLogger(environment.rank(), environment.size(), std::cout,
                      std::cerr, root) {}

RankAwareLogger::RankAwareLogger(const MPIEnvironment& environment,
                                 std::ostream& output, std::ostream& error,
                                 int root)
    : RankAwareLogger(environment.rank(), environment.size(), output, error,
                      root) {}

RankAwareLogger::RankAwareLogger(int rank, int size, int root)
    : RankAwareLogger(rank, size, std::cout, std::cerr, root) {}

RankAwareLogger::RankAwareLogger(int rank, int size, std::ostream& output,
                                 std::ostream& error, int root)
    : rank_(rank),
      size_(size),
      root_(root),
      output_(&output),
      error_(&error),
      nullStream_(&nullBuffer_) {
  validateLoggerConfig(rank_, size_, root_);
}

std::ostream& RankAwareLogger::root() {
  return isRoot() ? *output_ : nullStream_;
}

std::ostream& RankAwareLogger::rootError() {
  return isRoot() ? *error_ : nullStream_;
}

std::ostream& RankAwareLogger::all() {
  return *output_;
}

std::ostream& RankAwareLogger::allError() {
  return *error_;
}

std::string RankAwareLogger::rankPrefix() const {
  return "[rank " + std::to_string(rank_) + "/" + std::to_string(size_) + "] ";
}

int RankAwareLogger::NullBuffer::overflow(int value) {
  return traits_type::not_eof(value);
}

std::streamsize RankAwareLogger::NullBuffer::xsputn(const char*,
                                                    std::streamsize count) {
  return count;
}

}  // namespace dgsem
