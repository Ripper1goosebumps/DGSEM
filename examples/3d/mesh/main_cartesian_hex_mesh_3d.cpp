#include "dgsem3d.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::array<std::array<int, 2>, 12> kHexEdges = {{
    {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6},
    {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
}};

constexpr std::array<std::array<int, 4>, 6> kHexFaces = {{
    {0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4},
    {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7},
}};

struct ProjectedPoint {
  double x = 0.0;
  double y = 0.0;
  double depth = 0.0;
};

struct Projection {
  double rawMinX = 0.0;
  double rawMaxY = 0.0;
  double scale = 1.0;
  double offsetX = 0.0;
  double offsetY = 0.0;

  ProjectedPoint operator()(double x, double y, double z) const {
    const double rawX = x - 0.72 * y;
    const double rawY = 0.34 * x + 0.28 * y - z;
    return {offsetX + scale * (rawX - rawMinX),
            offsetY + scale * (rawMaxY - rawY), x + y + 0.8 * z};
  }
};

struct DrawableEdge {
  int nodeA = -1;
  int nodeB = -1;
  double depth = 0.0;
};

Projection makeProjection(const dgsem::CartesianHexMesh3D& mesh, int width,
                          int height) {
  double rawMinX = std::numeric_limits<double>::infinity();
  double rawMaxX = -std::numeric_limits<double>::infinity();
  double rawMinY = std::numeric_limits<double>::infinity();
  double rawMaxY = -std::numeric_limits<double>::infinity();
  for (int node = 0; node < mesh.numGlobalNodes(); ++node) {
    const double rawX = mesh.nodeX()(node) - 0.72 * mesh.nodeY()(node);
    const double rawY = 0.34 * mesh.nodeX()(node) +
                        0.28 * mesh.nodeY()(node) - mesh.nodeZ()(node);
    rawMinX = std::min(rawMinX, rawX);
    rawMaxX = std::max(rawMaxX, rawX);
    rawMinY = std::min(rawMinY, rawY);
    rawMaxY = std::max(rawMaxY, rawY);
  }

  constexpr double left = 100.0;
  constexpr double right = 80.0;
  constexpr double top = 115.0;
  constexpr double bottom = 125.0;
  const double availableWidth = static_cast<double>(width) - left - right;
  const double availableHeight = static_cast<double>(height) - top - bottom;
  const double scale = std::min(availableWidth / (rawMaxX - rawMinX),
                                availableHeight / (rawMaxY - rawMinY));
  const double usedWidth = scale * (rawMaxX - rawMinX);
  const double usedHeight = scale * (rawMaxY - rawMinY);
  return {rawMinX, rawMaxY, scale,
          left + 0.5 * (availableWidth - usedWidth),
          top + 0.5 * (availableHeight - usedHeight)};
}

std::pair<int, int> orderedEdge(int nodeA, int nodeB) {
  return nodeA < nodeB ? std::make_pair(nodeA, nodeB)
                       : std::make_pair(nodeB, nodeA);
}

void writeLegacyVtk(const std::filesystem::path& outputPath,
                    const dgsem::CartesianHexMesh3D& mesh) {
  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open VTK output: " + outputPath.string());
  }

  out << "# vtk DataFile Version 3.0\n";
  out << "DGSEM Cartesian hexahedral mesh\n";
  out << "ASCII\n";
  out << "DATASET UNSTRUCTURED_GRID\n";
  out << "POINTS " << mesh.numGlobalNodes() << " double\n";
  out << std::setprecision(17);
  for (int node = 0; node < mesh.numGlobalNodes(); ++node) {
    out << mesh.nodeX()(node) << ' ' << mesh.nodeY()(node) << ' '
        << mesh.nodeZ()(node) << '\n';
  }

  out << "CELLS " << mesh.numElements() << ' ' << 9 * mesh.numElements()
      << "\n";
  for (int element = 0; element < mesh.numElements(); ++element) {
    out << 8;
    for (int corner = 0; corner < 8; ++corner) {
      out << ' ' << mesh.elementToNode()(corner, element);
    }
    out << '\n';
  }

  out << "CELL_TYPES " << mesh.numElements() << "\n";
  for (int element = 0; element < mesh.numElements(); ++element) {
    out << "12\n";  // VTK_HEXAHEDRON
  }
  out << "CELL_DATA " << mesh.numElements() << "\n";
  out << "SCALARS element_id int 1\n";
  out << "LOOKUP_TABLE default\n";
  for (int element = 0; element < mesh.numElements(); ++element) {
    out << element << '\n';
  }
  out << "SCALARS mean_jacobian double 1\n";
  out << "LOOKUP_TABLE default\n";
  for (int element = 0; element < mesh.numElements(); ++element) {
    out << mesh.jacobians().col(element).mean() << '\n';
  }
}

void writeMeshSvg(const std::filesystem::path& outputPath,
                  const dgsem::CartesianHexMesh3D& mesh,
                  int highlightedElement) {
  constexpr int width = 1180;
  constexpr int height = 850;
  const Projection project = makeProjection(mesh, width, height);

  std::set<std::pair<int, int>> allEdgeIds;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (const auto& localEdge : kHexEdges) {
      allEdgeIds.insert(orderedEdge(
          mesh.elementToNode()(localEdge[0], element),
          mesh.elementToNode()(localEdge[1], element)));
    }
  }

  std::set<std::pair<int, int>> boundaryEdgeIds;
  for (int face = 0; face < mesh.numFaces(); ++face) {
    if (mesh.faceBoundaryNames()[face].empty()) {
      continue;
    }
    for (int corner = 0; corner < 4; ++corner) {
      boundaryEdgeIds.insert(orderedEdge(
          mesh.faceToNode()(corner, face),
          mesh.faceToNode()((corner + 1) % 4, face)));
    }
  }

  std::vector<DrawableEdge> edges;
  edges.reserve(allEdgeIds.size());
  for (const auto& [nodeA, nodeB] : allEdgeIds) {
    const ProjectedPoint a =
        project(mesh.nodeX()(nodeA), mesh.nodeY()(nodeA), mesh.nodeZ()(nodeA));
    const ProjectedPoint b =
        project(mesh.nodeX()(nodeB), mesh.nodeY()(nodeB), mesh.nodeZ()(nodeB));
    edges.push_back({nodeA, nodeB, 0.5 * (a.depth + b.depth)});
  }
  std::sort(edges.begin(), edges.end(),
            [](const DrawableEdge& lhs, const DrawableEdge& rhs) {
              return lhs.depth < rhs.depth;
            });

  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open SVG output: " + outputPath.string());
  }
  out << std::fixed << std::setprecision(3);
  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
      << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << ' '
      << height << "\">\n";
  out << "  <rect width=\"100%\" height=\"100%\" fill=\"#f7f9fc\"/>\n";
  out << "  <text x=\"590\" y=\"49\" text-anchor=\"middle\" "
         "font-family=\"Arial, sans-serif\" font-size=\"29\" "
         "font-weight=\"700\" fill=\"#172033\">3D Cartesian DGSEM Mesh"
         "</text>\n";
  out << "  <text x=\"590\" y=\"78\" text-anchor=\"middle\" "
         "font-family=\"Arial, sans-serif\" font-size=\"16\" "
         "fill=\"#536176\">4 × 3 × 2 hexahedra · polynomial degree N = 3"
         "</text>\n";

  std::vector<std::pair<double, std::array<int, 4>>> highlightedFaces;
  for (const auto& localFace : kHexFaces) {
    std::array<int, 4> nodes{};
    double depth = 0.0;
    for (int corner = 0; corner < 4; ++corner) {
      nodes[corner] =
          mesh.elementToNode()(localFace[corner], highlightedElement);
      const int node = nodes[corner];
      depth += project(mesh.nodeX()(node), mesh.nodeY()(node),
                       mesh.nodeZ()(node)).depth;
    }
    highlightedFaces.push_back({0.25 * depth, nodes});
  }
  std::sort(highlightedFaces.begin(), highlightedFaces.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
  for (const auto& [depth, nodes] : highlightedFaces) {
    (void)depth;
    out << "  <polygon points=\"";
    for (int node : nodes) {
      const ProjectedPoint point =
          project(mesh.nodeX()(node), mesh.nodeY()(node), mesh.nodeZ()(node));
      out << point.x << ',' << point.y << ' ';
    }
    out << "\" fill=\"#4f8fe8\" fill-opacity=\"0.13\" stroke=\"none\"/>\n";
  }

  for (const DrawableEdge& edge : edges) {
    const ProjectedPoint a = project(mesh.nodeX()(edge.nodeA),
                                     mesh.nodeY()(edge.nodeA),
                                     mesh.nodeZ()(edge.nodeA));
    const ProjectedPoint b = project(mesh.nodeX()(edge.nodeB),
                                     mesh.nodeY()(edge.nodeB),
                                     mesh.nodeZ()(edge.nodeB));
    const bool boundary =
        boundaryEdgeIds.count(orderedEdge(edge.nodeA, edge.nodeB)) > 0;
    out << "  <line x1=\"" << a.x << "\" y1=\"" << a.y << "\" x2=\""
        << b.x << "\" y2=\"" << b.y << "\" stroke=\""
        << (boundary ? "#33435d" : "#8090a8") << "\" stroke-width=\""
        << (boundary ? 1.85 : 1.05) << "\" stroke-opacity=\""
        << (boundary ? 0.94 : 0.72) << "\"/>\n";
  }

  for (const auto& localEdge : kHexEdges) {
    const int nodeA = mesh.elementToNode()(localEdge[0], highlightedElement);
    const int nodeB = mesh.elementToNode()(localEdge[1], highlightedElement);
    const ProjectedPoint a =
        project(mesh.nodeX()(nodeA), mesh.nodeY()(nodeA), mesh.nodeZ()(nodeA));
    const ProjectedPoint b =
        project(mesh.nodeX()(nodeB), mesh.nodeY()(nodeB), mesh.nodeZ()(nodeB));
    out << "  <line x1=\"" << a.x << "\" y1=\"" << a.y << "\" x2=\""
        << b.x << "\" y2=\"" << b.y
        << "\" stroke=\"#1665c1\" stroke-width=\"3.0\"/>\n";
  }

  for (int node = 0; node < mesh.numNodesPerElement(); ++node) {
    const ProjectedPoint point =
        project(mesh.x()(node, highlightedElement),
                mesh.y()(node, highlightedElement),
                mesh.z()(node, highlightedElement));
    out << "  <circle cx=\"" << point.x << "\" cy=\"" << point.y
        << "\" r=\"2.7\" fill=\"#ed7d31\" fill-opacity=\"0.92\" "
           "stroke=\"#ffffff\" stroke-width=\"0.55\"/>\n";
  }

  out << "  <rect x=\"70\" y=\"750\" width=\"1040\" height=\"67\" rx=\"12\" "
         "fill=\"#ffffff\" stroke=\"#d8dfeb\"/>\n";
  out << "  <line x1=\"105\" y1=\"774\" x2=\"157\" y2=\"774\" "
         "stroke=\"#33435d\" stroke-width=\"2\"/>\n";
  out << "  <text x=\"170\" y=\"780\" font-family=\"Arial, sans-serif\" "
         "font-size=\"15\" fill=\"#33435d\">Hexahedral element edges</text>\n";
  out << "  <line x1=\"420\" y1=\"774\" x2=\"472\" y2=\"774\" "
         "stroke=\"#1665c1\" stroke-width=\"3\"/>\n";
  out << "  <text x=\"485\" y=\"780\" font-family=\"Arial, sans-serif\" "
         "font-size=\"15\" fill=\"#33435d\">Highlighted element</text>\n";
  out << "  <circle cx=\"760\" cy=\"774\" r=\"4\" fill=\"#ed7d31\"/>\n";
  out << "  <text x=\"775\" y=\"780\" font-family=\"Arial, sans-serif\" "
         "font-size=\"15\" fill=\"#33435d\">LGL solution nodes (4³)</text>\n";
  out << "  <text x=\"590\" y=\"807\" text-anchor=\"middle\" "
         "font-family=\"Arial, sans-serif\" font-size=\"13\" "
         "fill=\"#748197\">"
      << mesh.numElements() << " elements · " << mesh.numGlobalNodes()
      << " vertices · " << mesh.numFaces() << " faces</text>\n";
  out << "</svg>\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path outputDir =
        argc > 1 ? std::filesystem::path(argv[1])
                 : std::filesystem::path("docs/results/3d/mesh/cartesian_hex");
    std::filesystem::create_directories(outputDir);

    const dgsem::OrthonormalLegendre3D reference(3);
    const dgsem::CartesianHexMesh3D mesh(
        0.0, 2.0, 0.0, 1.5, 0.0, 1.0, 4, 3, 2, reference);
    const int highlightedElement = 2 + 4 * (1 + 3);

    const std::filesystem::path svgPath =
        outputDir / "mesh3d_cartesian_hex.svg";
    const std::filesystem::path vtkPath =
        outputDir / "mesh3d_cartesian_hex.vtk";
    writeMeshSvg(svgPath, mesh, highlightedElement);
    writeLegacyVtk(vtkPath, mesh);

    std::cout << "Generated: " << svgPath << '\n';
    std::cout << "Generated: " << vtkPath << '\n';
    std::cout << "Elements: " << mesh.numElements()
              << ", Faces: " << mesh.numFaces()
              << ", Global nodes: " << mesh.numGlobalNodes()
              << ", DG nodes per element: " << mesh.numNodesPerElement() << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "3D mesh visualization failed: " << error.what() << '\n';
    return 1;
  }
}
