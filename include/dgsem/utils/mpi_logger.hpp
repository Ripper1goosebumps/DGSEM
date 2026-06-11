#pragma once

#include "dgsem/utils/mpi_environment.hpp"

#include <ostream>
#include <streambuf>
#include <string>

namespace dgsem {

class RankAwareLogger final {
 public:
  explicit RankAwareLogger(const MPIEnvironment& environment, int root = 0);
  RankAwareLogger(const MPIEnvironment& environment, std::ostream& output,
                  std::ostream& error, int root = 0);
  RankAwareLogger(int rank, int size, int root = 0);
  RankAwareLogger(int rank, int size, std::ostream& output,
                  std::ostream& error, int root = 0);

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  int rootRank() const noexcept { return root_; }
  bool isRoot() const noexcept { return rank_ == root_; }

  std::ostream& root();
  std::ostream& rootError();
  std::ostream& all();
  std::ostream& allError();
  std::string rankPrefix() const;

 private:
  class NullBuffer final : public std::streambuf {
   protected:
    int overflow(int value) override;
    std::streamsize xsputn(const char* text, std::streamsize count) override;
  };

  int rank_ = 0;
  int size_ = 1;
  int root_ = 0;
  std::ostream* output_ = nullptr;
  std::ostream* error_ = nullptr;
  NullBuffer nullBuffer_;
  std::ostream nullStream_;
};

}  // namespace dgsem
