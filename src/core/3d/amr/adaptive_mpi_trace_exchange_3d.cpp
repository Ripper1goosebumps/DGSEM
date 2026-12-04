#include "dgsem/core/3d/amr/adaptive_mpi_trace_exchange_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include <set>

namespace dgsem {
namespace {
namespace mpi = amr_mpi3d;
}
AdaptiveMPITraceExchange3D::AdaptiveMPITraceExchange3D(
    OrthonormalLegendre3D ref, const DistributedLocalLeafForest3D& forest,
    const OctForestConnectivity3D& connectivity, int variables, MPI_Comm comm,
    std::size_t chunk)
    : reference_(std::move(ref)), owned_(forest.ownedLayout()),
      variables_(variables), comm_(comm), chunk_(chunk), send_(forest.size()),
      receive_(forest.size()) {
  std::vector<std::set<AdaptiveFace3D>> requests(forest.size());
  std::vector<std::vector<std::uint64_t>> outgoing(forest.size());
  mpiCollectiveTry(comm_, "AMR3D trace request setup", [&] {
    if (forest.rank() != mpi::rank(comm_) ||
        forest.size() != mpi::size(comm_) || variables < 1 || chunk == 0)
      throw std::invalid_argument(
          "AMR3D trace communicator/configuration mismatch.");
    auto request = [&](const AdaptiveFace3D& face) {
      if (!forest.owns(face.cell))
        requests[forest.ownerOf(face.cell)].insert(face);
    };
    for (const auto& f : connectivity.interfaces) {
      if (forest.owns(f.primary.cell))
        request(f.secondary);
      if (forest.owns(f.secondary.cell))
        request(f.primary);
    }
    for (const auto& m : connectivity.mortars) {
      if (forest.owns(m.coarse.cell)) {
        for (const auto& f : m.fineFaces)
          request(f);
      } else
        for (const auto& f : m.fineFaces)
          if (forest.owns(f.cell))
            request(m.coarse);
    }
    for (int p = 0; p < forest.size(); ++p)
      for (const auto& f : requests[p]) {
        receive_[p].push_back(f);
        auto& out = outgoing[p];
        out.insert(out.end(), {f.cell.rootId(), f.cell.mortonPath(),
                               static_cast<std::uint64_t>(f.cell.level()),
                               static_cast<std::uint64_t>(f.localFace)});
      }
  });
  if (mpiAllReduceMin(chunk_, comm_) != mpiAllReduceMax(chunk_, comm_))
    throw std::invalid_argument("AMR3D trace chunk sizes differ across ranks");
  const auto incoming = mpi::exchange(outgoing, comm_, 410, chunk_);
  mpiCollectiveTry(comm_, "AMR3D trace request validation", [&] {
    for (int p = 0; p < forest.size(); ++p) {
      if (incoming[p].size() % 4)
        throw std::invalid_argument("Truncated AMR3D trace request");
      std::set<AdaptiveFace3D> unique;
      for (std::size_t i = 0; i < incoming[p].size(); i += 4) {
        const auto& q = incoming[p];
        if (q[i] >= CellId3D::kInvalidRootId ||
            q[i + 2] > CellId3D::kMaxLevel || q[i + 3] >= 6)
          throw std::invalid_argument("Invalid AMR3D trace wire ID");
        AdaptiveFace3D f{{static_cast<CellId3D::RootId>(q[i]), q[i + 1],
                          static_cast<int>(q[i + 2])},
                         static_cast<int>(q[i + 3])};
        if (!forest.owns(f.cell) || !unique.insert(f).second)
          throw std::invalid_argument(
              "Requested AMR3D trace is not uniquely owned");
        send_[p].push_back(f);
      }
    }
  });
}
std::size_t AdaptiveMPITraceExchange3D::numReceiveFaces() const noexcept {
  std::size_t n = 0;
  for (const auto& v : receive_)
    n += v.size();
  return n;
}
std::vector<AdaptiveRemoteStateTrace3D>
AdaptiveMPITraceExchange3D::exchangeState(const AdaptiveField3D& state,
                                          const Eigen::MatrixXd& jac,
                                          const Eigen::VectorXd& alpha) const {
  const auto width =
      static_cast<std::size_t>(variables_) * (reference_.numFaceNodes() + 1) +
      1;
  std::vector<std::vector<double>> out(send_.size());
  std::vector<std::uint64_t> sizes(send_.size());
  mpiCollectiveTry(comm_, "AMR3D state trace packing", [&] {
    if (state.layout() != owned_ || state.numVars() != variables_ ||
        state.numNodesPerElement() != reference_.numNodes() ||
        jac.rows() != reference_.numNodes() ||
        jac.cols() != state.numElements() ||
        alpha.size() != state.numElements())
      throw std::invalid_argument("AMR3D state trace shape/layout mismatch");
    for (std::size_t p = 0; p < send_.size(); ++p) {
      sizes[p] = receive_[p].size() * width;
      out[p].reserve(send_[p].size() * width);
      for (const auto& f : send_[p]) {
        const int e = state.elementIndex(f.cell);
        for (int v = 0; v < variables_; ++v)
          for (int a = 0; a < reference_.numFaceNodes(); ++a)
            out[p].push_back(
                state.var(v)(reference_.faceNodeIndices()(f.localFace, a), e));
        const Eigen::ArrayXd weights =
            reference_.weights().array() * jac.col(e).array();
        for (int v = 0; v < variables_; ++v)
          out[p].push_back((weights * state.var(v).col(e).array()).sum() /
                           weights.sum());
        out[p].push_back(alpha(e));
      }
    }
  });
  const auto in = mpi::exchangeKnown(out, sizes, comm_, 411, chunk_);
  std::vector<AdaptiveRemoteStateTrace3D> result;
  mpiCollectiveTry(comm_, "AMR3D state trace decode", [&] {
    result.reserve(numReceiveFaces());
    for (std::size_t p = 0; p < in.size(); ++p)
      for (std::size_t i = 0; i < receive_[p].size(); ++i) {
        const double* start = in[p].data() + i * width;
        AdaptiveRemoteStateTrace3D t{
            receive_[p][i],
            Eigen::Map<const Eigen::MatrixXd>(start, reference_.numFaceNodes(),
                                              variables_),
            Eigen::Map<const Eigen::VectorXd>(
                start + variables_ * reference_.numFaceNodes(), variables_),
            start[width - 1]};
        if (!t.values.allFinite() || !t.mean.allFinite() ||
            !std::isfinite(t.rawAlpha))
          throw std::invalid_argument("Nonfinite remote AMR3D state trace");
        result.push_back(std::move(t));
      }
  });
  return result;
}
std::vector<AdaptiveRemoteViscousTrace3D>
AdaptiveMPITraceExchange3D::exchangeViscousFlux(
    const ViscousFluxField3D& flux, const AdaptiveLeafLayout3D& layout) const {
  const auto plane = static_cast<std::size_t>(variables_) *
                     reference_.numFaceNodes(),
             width = 3 * plane;
  std::vector<std::vector<double>> out(send_.size());
  std::vector<std::uint64_t> sizes(send_.size());
  mpiCollectiveTry(comm_, "AMR3D viscous trace packing", [&] {
    for (const auto* f : {&flux.fluxX, &flux.fluxY, &flux.fluxZ})
      if (f->numVars() != variables_ ||
          f->numNodesPerElement() != reference_.numNodes() ||
          f->numElements() != layout.numElements())
        throw std::invalid_argument("AMR3D viscous trace shape mismatch");
    for (std::size_t p = 0; p < send_.size(); ++p) {
      sizes[p] = receive_[p].size() * width;
      out[p].reserve(send_[p].size() * width);
      for (const auto& face : send_[p]) {
        int e = layout.elementIndex(face.cell);
        for (const auto* f : {&flux.fluxX, &flux.fluxY, &flux.fluxZ})
          for (int v = 0; v < variables_; ++v)
            for (int a = 0; a < reference_.numFaceNodes(); ++a)
              out[p].push_back(f->var(v)(
                  reference_.faceNodeIndices()(face.localFace, a), e));
      }
    }
  });
  const auto in = mpi::exchangeKnown(out, sizes, comm_, 412, chunk_);
  std::vector<AdaptiveRemoteViscousTrace3D> result;
  mpiCollectiveTry(comm_, "AMR3D viscous trace decode", [&] {
    result.reserve(numReceiveFaces());
    for (std::size_t p = 0; p < in.size(); ++p)
      for (std::size_t i = 0; i < receive_[p].size(); ++i) {
        AdaptiveRemoteViscousTrace3D t;
        t.face = receive_[p][i];
        for (int d = 0; d < 3; ++d) {
          t.flux[d] = Eigen::Map<const Eigen::MatrixXd>(
              in[p].data() + i * width + d * plane, reference_.numFaceNodes(),
              variables_);
          if (!t.flux[d].allFinite())
            throw std::invalid_argument("Nonfinite remote AMR3D viscous flux");
        }
        result.push_back(std::move(t));
      }
  });
  return result;
}
} // namespace dgsem
