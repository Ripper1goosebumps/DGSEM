#include "dgsem/io/3d/distributed_adaptive_vtu_output_3d.hpp"
#include "dgsem/io/3d/adaptive_mesh_vtu_output_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_collective_guard_3d.hpp"
#include "dgsem/core/3d/amr/adaptive_mpi_communication_3d.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace dgsem {
namespace {
std::string piece(const std::filesystem::path& path, int rank) {
  std::ostringstream s;
  s << path.stem().string() << "_rank" << std::setw(6) << std::setfill('0')
    << rank << ".vtu";
  return s.str();
}
std::string xml(const std::string& in) {
  std::string out;
  for (char c : in) {
    if (c == '&')
      out += "&amp;";
    else if (c == '<')
      out += "&lt;";
    else if (c == '>')
      out += "&gt;";
    else if (c == '\"')
      out += "&quot;";
    else
      out += c;
  }
  return out;
}
} // namespace
void writeDistributedAdaptiveVtu3D(
    const std::filesystem::path& path,
    const DistributedAdaptiveDGSpatialOperator3D& h,
    const AdaptiveField3D& state, double time, std::uint64_t revision,
    const std::map<std::string, Eigen::VectorXd>& cellFields) {
  const auto comm = h.communicator();
  const int rank = amr_mpi3d::rank(comm), size = amr_mpi3d::size(comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D VTK directory", [&] {
    if (path.extension() != ".pvtu" || state.layout() != h.layout() ||
        state.numVars() != h.numVariables())
      throw std::invalid_argument(
          "AMR3D output requires a .pvtu path and owned state");
    if (rank == 0 && !path.parent_path().empty())
      std::filesystem::create_directories(path.parent_path());
  });
  // Only tiny schema metadata is replicated, never cell values.
  std::vector<std::uint64_t> schema{cellFields.size()};
  for (const auto& [name, values] : cellFields) {
    schema.push_back(name.size());
    for (unsigned char c : name)
      schema.push_back(c);
  }
  const auto schemas = amr_mpi3d::gatherWords(schema, comm);
  adaptiveMPICollectiveTry3D(comm, "AMR3D VTK diagnostic schema", [&] {
    if (schemas.size() != schema.size() * size)
      throw std::invalid_argument(
          "Adaptive VTU diagnostic schemas differ across ranks");
    for (int p = 0; p < size; ++p)
      if (!std::equal(schema.begin(), schema.end(),
                      schemas.begin() + p * schema.size()))
        throw std::invalid_argument(
            "Adaptive VTU diagnostic names differ across ranks");
  });
  adaptiveMPICollectiveTry3D(comm, "AMR3D owned VTU pieces", [&] {
    writeOwnedAdaptiveMeshVtu3D(path.parent_path() / piece(path, rank),
                                h.localGeometry(), h.reference(), state, rank,
                                revision, time, cellFields);
  });
  adaptiveMPICollectiveTry3D(comm, "AMR3D PVTU publication", [&] {
    if (rank != 0)
      return;
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << "<?xml version=\"1.0\"?>\n<VTKFile type=\"PUnstructuredGrid\" "
           "version=\"0.1\" byte_order=\"LittleEndian\">\n<PUnstructuredGrid "
           "GhostLevel=\"0\">\n<PCellData Scalars=\"level\">\n";
    auto field = [&](const char* type, const std::string& name) {
      out << "<PDataArray type=\"" << type << "\" Name=\"" << name << "\"/>\n";
    };
    field("Int32", "level");
    field("UInt32", "root_id");
    field("UInt64", "morton_path");
    field("Int32", "owner_rank");
    field("Float64", "mesh_size");
    for (int v = 0; v < h.numVariables(); ++v)
      field("Float64", "q" + std::to_string(v) + "_average");
    for (const auto& [name, values] : cellFields)
      field("Float64", name);
    out << "</PCellData>\n<PPoints><PDataArray type=\"Float64\" "
           "NumberOfComponents=\"3\"/></PPoints>\n";
    for (int p = 0; p < size; ++p)
      out << "<Piece Source=\"" << xml(piece(path, p)) << "\"/>\n";
    out << "</PUnstructuredGrid></VTKFile>\n";
    out.close();
  });
}
} // namespace dgsem
