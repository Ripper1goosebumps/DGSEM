#include "dgsem2d.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

struct PlotStyle {
  int width = 920;
  int height = 920;
  double leftMargin = 120.0;
  double rightMargin = 80.0;
  double topMargin = 92.0;
  double bottomMargin = 150.0;
};

std::string localFaceName(int localFace) {
  switch (localFace) {
    case dgsem::OrthonormalLegendre2D::kLeftFace:
      return "left";
    case dgsem::OrthonormalLegendre2D::kRightFace:
      return "right";
    case dgsem::OrthonormalLegendre2D::kBottomFace:
      return "bottom";
    case dgsem::OrthonormalLegendre2D::kTopFace:
      return "top";
    default:
      return "unknown";
  }
}

std::string boundaryName(const dgsem::CurvilinearQuadMesh2D& mesh, int element,
                         int localFace) {
  const int face = mesh.elementToFace()(localFace, element);
  const std::string& name = mesh.faceBoundaryNames()[face];
  return name.empty() ? "---" : name;
}

std::array<double, 4> meshBounds(const dgsem::CurvilinearQuadMesh2D& mesh) {
  double xMin = mesh.x().minCoeff();
  double xMax = mesh.x().maxCoeff();
  double yMin = mesh.y().minCoeff();
  double yMax = mesh.y().maxCoeff();

  const double xSpan = std::max(1.0e-12, xMax - xMin);
  const double ySpan = std::max(1.0e-12, yMax - yMin);
  const double padding = 0.08 * std::max(xSpan, ySpan);
  return {xMin - padding, xMax + padding, yMin - padding, yMax + padding};
}

void writeMeshEdgesCsv(const std::filesystem::path& outputPath,
                       const dgsem::CurvilinearQuadMesh2D& mesh) {
  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open mesh edge CSV: " + outputPath.string());
  }

  out << "element,local_face,local_face_name,local_node,x,y,nx,ny,sJ,boundary_name\n";
  out << std::setprecision(16);
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int localFace = 0; localFace < dgsem::OrthonormalLegendre2D::kNumFaces;
         ++localFace) {
      const dgsem::FaceGeometry2D faceGeometry =
          mesh.faceGeometry(element, localFace);
      const std::string name = boundaryName(mesh, element, localFace);
      for (int localNode = 0; localNode < mesh.numFaceNodes(); ++localNode) {
        out << element << ',' << localFace << ',' << localFaceName(localFace) << ','
            << localNode << ',' << faceGeometry.x(localNode) << ','
            << faceGeometry.y(localNode) << ',' << faceGeometry.nx(localNode) << ','
            << faceGeometry.ny(localNode) << ',' << faceGeometry.sJ(localNode) << ','
            << name << '\n';
      }
    }
  }
}

void writeImportedHohqMeshSvg(const std::filesystem::path& outputPath,
                              const dgsem::CurvilinearQuadMesh2D& mesh,
                              const PlotStyle& style) {
  const auto bounds = meshBounds(mesh);
  const double xMin = bounds[0];
  const double xMax = bounds[1];
  const double yMin = bounds[2];
  const double yMax = bounds[3];

  const double plotWidth =
      static_cast<double>(style.width) - style.leftMargin - style.rightMargin;
  const double plotHeight =
      static_cast<double>(style.height) - style.topMargin - style.bottomMargin;

  auto mapX = [&](double x) {
    return style.leftMargin + (x - xMin) / (xMax - xMin) * plotWidth;
  };
  auto mapY = [&](double y) {
    return style.topMargin + (yMax - y) / (yMax - yMin) * plotHeight;
  };

  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open output SVG: " + outputPath.string());
  }

  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << style.width
      << "\" height=\"" << style.height << "\" viewBox=\"0 0 " << style.width
      << " " << style.height << "\">\n";
  out << "  <rect x=\"0\" y=\"0\" width=\"" << style.width << "\" height=\""
      << style.height << "\" fill=\"#ffffff\"/>\n";
  out << "  <text x=\"" << (style.width * 0.5)
      << "\" y=\"48\" text-anchor=\"middle\" font-size=\"28\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
      << "Imported HOHQMesh Curvilinear Quad" << "</text>\n";

  out << std::fixed << std::setprecision(6);
  std::set<std::string> labeledBoundaries;
  for (int element = 0; element < mesh.numElements(); ++element) {
    for (int localFace = 0; localFace < dgsem::OrthonormalLegendre2D::kNumFaces;
         ++localFace) {
      const dgsem::FaceGeometry2D faceGeometry =
          mesh.faceGeometry(element, localFace);
      const std::string name = boundaryName(mesh, element, localFace);
      const bool isBoundary = name != "---";
      const char* stroke = isBoundary ? "#111827" : "#6b7280";
      const double strokeWidth = isBoundary ? 2.4 : 1.2;

      out << "  <polyline points=\"";
      for (int localNode = 0; localNode < mesh.numFaceNodes(); ++localNode) {
        if (localNode > 0) {
          out << ' ';
        }
        out << mapX(faceGeometry.x(localNode)) << ','
            << mapY(faceGeometry.y(localNode));
      }
      out << "\" fill=\"none\" stroke=\"" << stroke << "\" stroke-width=\""
          << strokeWidth << "\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n";

      if (isBoundary && labeledBoundaries.insert(name).second) {
        const int mid = mesh.numFaceNodes() / 2;
        out << "  <text x=\"" << mapX(faceGeometry.x(mid)) << "\" y=\""
            << (mapY(faceGeometry.y(mid)) - 10.0)
            << "\" text-anchor=\"middle\" font-size=\"15\" "
               "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#374151\">"
            << name << "</text>\n";
      }
    }
  }

  out << "  <text x=\"" << (style.width * 0.5) << "\" y=\""
      << (style.height - 48.0)
      << "\" text-anchor=\"middle\" font-size=\"20\" "
         "font-family=\"Times New Roman, Georgia, serif\" fill=\"#111827\">"
      << "Curved faces are drawn with DG face nodes" << "</text>\n";
  out << "</svg>\n";
}

void writeMetadataCsv(const std::filesystem::path& outputPath,
                      const std::filesystem::path& meshPath, int degree,
                      const dgsem::CurvilinearQuadMeshData2D& data,
                      const dgsem::CurvilinearQuadMesh2D& mesh) {
  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open metadata CSV: " + outputPath.string());
  }

  out << "mesh_file,degree,geometry_degree,num_elements,num_faces,num_global_nodes,"
         "num_curved_faces,min_jacobian\n";
  out << std::setprecision(16);
  out << meshPath.string() << ',' << degree << ',' << data.geometryDegree << ','
      << mesh.numElements() << ',' << mesh.numFaces() << ','
      << mesh.numGlobalNodes() << ',' << data.curvedFaces.size() << ','
      << mesh.jacobians().minCoeff() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path meshPath =
        (argc > 1) ? std::filesystem::path(argv[1])
                   : std::filesystem::path(
                         "examples/2d/mesh/data/hohq_cylinder_quad.mesh");
    const std::filesystem::path outputDir =
        (argc > 2) ? std::filesystem::path(argv[2])
                   : std::filesystem::path(
                         "docs/results/2d/mesh/imported_hohq_quad");

    const dgsem::CurvilinearQuadMeshData2D data =
        dgsem::readHohqMesh2D(meshPath);
    const int degree =
        (argc > 3) ? std::stoi(argv[3]) : std::max(1, data.geometryDegree);
    const dgsem::OrthonormalLegendre2D reference(degree);
    const dgsem::CurvilinearQuadMesh2D mesh(data, reference);

    std::filesystem::create_directories(outputDir);
    const std::filesystem::path svgPath =
        outputDir / "mesh2d_imported_hohq_quad.svg";
    const std::filesystem::path edgesPath = outputDir / "mesh_edges.csv";
    const std::filesystem::path metadataPath = outputDir / "metadata.csv";

    writeImportedHohqMeshSvg(svgPath, mesh, PlotStyle{});
    writeMeshEdgesCsv(edgesPath, mesh);
    writeMetadataCsv(metadataPath, meshPath, degree, data, mesh);

    std::cout << "Imported HOHQMesh curvilinear quad mesh\n";
    std::cout << "Mesh file      : " << meshPath << '\n';
    std::cout << "Degree         : " << degree << '\n';
    std::cout << "Geometry degree: " << data.geometryDegree << '\n';
    std::cout << "Elements       : " << mesh.numElements() << '\n';
    std::cout << "Faces          : " << mesh.numFaces() << '\n';
    std::cout << "Curved faces   : " << data.curvedFaces.size() << '\n';
    std::cout << "Min Jacobian   : " << mesh.jacobians().minCoeff() << '\n';
    std::cout << "SVG            : " << svgPath << '\n';
    std::cout << "Mesh edges CSV : " << edgesPath << '\n';
    std::cout << "Metadata CSV   : " << metadataPath << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "HOHQMesh import example failed: " << e.what() << '\n';
    return 1;
  }
}
