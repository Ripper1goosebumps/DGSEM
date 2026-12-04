#include "dgsem/io/3d/adaptive_mesh_vtu_output_3d.hpp"
#include "dgsem/core/3d/reference_element_3d.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace dgsem {
namespace {
void writeImpl(const std::filesystem::path& path,
               const AdaptiveLeafGeometry3D& geometry,
               const OrthonormalLegendre3D& ref, const AdaptiveField3D* field,
               int ownerRank, std::uint64_t revision, double physicalTime,
               bool subset,
               const std::map<std::string, Eigen::VectorXd>& cellFields = {}) {
  if (subset && !field)
    throw std::invalid_argument("Owned VTU output requires a field");
  const auto& layout = subset ? field->layout() : geometry.layout();
  const auto& g = geometry.elements();
  if (!std::isfinite(physicalTime) || ownerRank < 0 ||
      g.x.rows() != ref.numNodes() ||
      (field && ((!subset && field->layout() != geometry.layout()) ||
                 field->layout().numRoots() != geometry.layout().numRoots() ||
                 field->numNodesPerElement() != ref.numNodes())))
    throw std::invalid_argument("Adaptive mesh VTU layout/reference mismatch.");
  std::vector<int> indices;
  for (const auto& id : layout.leafCells())
    indices.push_back(geometry.layout().elementIndex(id));
  const int ne = layout.numElements(), end = ref.numNodes1D() - 1;
  for (const auto& [name, values] : cellFields) {
    if (name.empty() || values.size() != ne || !values.allFinite() ||
        name == "level" || name == "root_id" || name == "morton_path" ||
        name == "owner_rank" || name == "mesh_size")
      throw std::invalid_argument("Invalid/reserved adaptive VTU cell field");
    for (char c : name)
      if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_'))
        throw std::invalid_argument(
            "VTU diagnostic names require letters/digits/underscore");
    if (field)
      for (int v = 0; v < field->numVars(); ++v)
        if (name == "q" + std::to_string(v) + "_average")
          throw std::invalid_argument("Duplicate adaptive VTU state field");
  }
  const int corners[8] = {
      ref.volumeNodeIndex(0, 0, 0),       ref.volumeNodeIndex(end, 0, 0),
      ref.volumeNodeIndex(end, end, 0),   ref.volumeNodeIndex(0, end, 0),
      ref.volumeNodeIndex(0, 0, end),     ref.volumeNodeIndex(end, 0, end),
      ref.volumeNodeIndex(end, end, end), ref.volumeNodeIndex(0, end, end)};
  if (!path.parent_path().empty())
    std::filesystem::create_directories(path.parent_path());
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" "
         "version=\"0.1\" byte_order=\"LittleEndian\">\n<UnstructuredGrid>\n"
      << "<FieldData><DataArray type=\"UInt64\" Name=\"mesh_revision\" "
         "NumberOfTuples=\"1\" format=\"ascii\">"
      << revision
      << "</DataArray><DataArray type=\"Float64\" Name=\"TimeValue\" "
         "NumberOfTuples=\"1\" format=\"ascii\">"
      << physicalTime << "</DataArray></FieldData>\n"
      << "<Piece NumberOfPoints=\"" << 8ULL * ne << "\" NumberOfCells=\"" << ne
      << "\">\n<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" "
         "format=\"ascii\">\n";
  for (int e = 0; e < ne; ++e)
    for (int q : corners)
      out << g.x(q, indices[e]) << ' ' << g.y(q, indices[e]) << ' '
          << g.z(q, indices[e]) << '\n';
  out << "</DataArray></Points>\n<Cells>\n<DataArray type=\"Int64\" "
         "Name=\"connectivity\" format=\"ascii\">\n";
  for (int e = 0; e < ne; ++e) {
    for (int c = 0; c < 8; ++c)
      out << 8ULL * e + c << ' ';
    out << '\n';
  }
  out << "</DataArray>\n<DataArray type=\"Int64\" Name=\"offsets\" "
         "format=\"ascii\">\n";
  for (int e = 0; e < ne; ++e)
    out << 8ULL * (e + 1) << ' ';
  out << "\n</DataArray>\n<DataArray type=\"UInt8\" Name=\"types\" "
         "format=\"ascii\">\n";
  for (int e = 0; e < ne; ++e)
    out << "12 ";
  out << "\n</DataArray></Cells>\n<CellData Scalars=\"level\">\n";
  auto array = [&](const char* type, const std::string& name,
                   const auto& value) {
    out << "<DataArray type=\"" << type << "\" Name=\"" << name
        << "\" format=\"ascii\">\n";
    for (int e = 0; e < ne; ++e)
      out << value(e) << ' ';
    out << "\n</DataArray>\n";
  };
  array("Int32", "level", [&](int e) { return layout.cell(e).level(); });
  array("UInt32", "root_id", [&](int e) { return layout.cell(e).rootId(); });
  array("UInt64", "morton_path",
        [&](int e) { return layout.cell(e).mortonPath(); });
  array("Int32", "owner_rank", [&](int) { return ownerRank; });
  array("Float64", "mesh_size", [&](int e) {
    const Eigen::Vector3d p(g.x(corners[0], indices[e]),
                            g.y(corners[0], indices[e]),
                            g.z(corners[0], indices[e]));
    double h = 0;
    for (int c : {1, 3, 4})
      h = std::max(h, (Eigen::Vector3d(g.x(corners[c], indices[e]),
                                       g.y(corners[c], indices[e]),
                                       g.z(corners[c], indices[e])) -
                       p)
                          .norm());
    return h;
  });
  if (field)
    for (int v = 0; v < field->numVars(); ++v)
      array("Float64", "q" + std::to_string(v) + "_average", [&](int e) {
        const Eigen::ArrayXd weights =
            ref.weights().array() * g.jacobian.col(indices[e]).array();
        return (weights * field->var(v).col(e).array()).sum() / weights.sum();
      });
  for (const auto& entry : cellFields)
    array("Float64", entry.first, [&](int e) { return entry.second(e); });
  out << "</CellData>\n</Piece></UnstructuredGrid></VTKFile>\n";
  out.close();
}
} // namespace
void writeAdaptiveMeshVtu3D(const std::filesystem::path& path,
                            const AdaptiveLeafGeometry3D& geometry,
                            const OrthonormalLegendre3D& ref,
                            const AdaptiveField3D* field, int rank,
                            std::uint64_t revision, double time) {
  writeImpl(path, geometry, ref, field, rank, revision, time, false);
}
void writeOwnedAdaptiveMeshVtu3D(
    const std::filesystem::path& path, const AdaptiveLeafGeometry3D& geometry,
    const OrthonormalLegendre3D& ref, const AdaptiveField3D& field, int rank,
    std::uint64_t revision, double time,
    const std::map<std::string, Eigen::VectorXd>& cellFields) {
  writeImpl(path, geometry, ref, &field, rank, revision, time, true,
            cellFields);
}
} // namespace dgsem
