#include "dgsem2d.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct PlotStyle {
  int width = 900;
  int height = 980;
  double leftMargin = 130.0;
  double rightMargin = 90.0;
  double topMargin = 90.0;
  double bottomMargin = 220.0;
};

void writeStructuredMeshSvg(const std::filesystem::path& outputPath,
                            const dgsem::CartesianQuadMesh2D& mesh,
                            const PlotStyle& style) {
  const auto& nodeX = mesh.nodeX();
  const auto& nodeY = mesh.nodeY();
  const auto& faceToNode = mesh.faceToNode();
  const auto& faceBoundaryTags = mesh.faceBoundaryTags();

  const double xMin = mesh.xMin();
  const double xMax = mesh.xMax();
  const double yMin = mesh.yMin();
  const double yMax = mesh.yMax();

  const double plotWidth = static_cast<double>(style.width) - style.leftMargin - style.rightMargin;
  const double plotHeight = static_cast<double>(style.height) - style.topMargin - style.bottomMargin;

  auto mapX = [&](double x) {
    return style.leftMargin + (x - xMin) / (xMax - xMin) * plotWidth;
  };

  auto mapY = [&](double y) {
    return style.topMargin + (yMax - y) / (yMax - yMin) * plotHeight;
  };

  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open output SVG file: " + outputPath.string());
  }

  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << style.width
      << "\" height=\"" << style.height << "\" viewBox=\"0 0 " << style.width << " "
      << style.height << "\">\n";
  out << "  <rect x=\"0\" y=\"0\" width=\"" << style.width << "\" height=\""
      << style.height << "\" fill=\"#ffffff\"/>\n";

  out << "  <text x=\"" << (style.width * 0.5)
      << "\" y=\"48\" text-anchor=\"middle\" font-size=\"30\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
      << "Structured Quadrilateral Mesh" << "</text>\n";

  const double plotLeft = style.leftMargin;
  const double plotRight = style.leftMargin + plotWidth;
  const double plotTop = style.topMargin;
  const double plotBottom = style.topMargin + plotHeight;

  out << "  <rect x=\"" << plotLeft << "\" y=\"" << plotTop << "\" width=\""
      << plotWidth << "\" height=\"" << plotHeight
      << "\" fill=\"none\" stroke=\"#111827\" stroke-width=\"2.6\"/>\n";

  out << std::fixed << std::setprecision(6);
  for (int face = 0; face < mesh.numFaces(); ++face) {
    const int nodeA = faceToNode(0, face);
    const int nodeB = faceToNode(1, face);
    const double x1 = mapX(nodeX(nodeA));
    const double y1 = mapY(nodeY(nodeA));
    const double x2 = mapX(nodeX(nodeB));
    const double y2 = mapY(nodeY(nodeB));

    const bool isBoundary = (faceBoundaryTags(face) != dgsem::Mesh2D::kInteriorBoundary);
    const double strokeWidth = isBoundary ? 1.8 : 1.05;
    out << "  <line x1=\"" << x1 << "\" y1=\"" << y1 << "\" x2=\"" << x2
        << "\" y2=\"" << y2 << "\" stroke=\"#111827\" stroke-width=\""
        << strokeWidth << "\"/>\n";
  }

  for (int tick = 0; tick <= 10; ++tick) {
    const double value = 0.1 * static_cast<double>(tick);
    const double px = mapX(value);
    const double py = mapY(value);

    const bool isMajor = (tick % 2 == 0);
    const double xTickLength = isMajor ? 10.0 : 6.0;
    const double yTickLength = isMajor ? 10.0 : 6.0;

    out << "  <line x1=\"" << px << "\" y1=\"" << plotBottom << "\" x2=\"" << px
        << "\" y2=\"" << (plotBottom - xTickLength)
        << "\" stroke=\"#111827\" stroke-width=\"1.0\"/>\n";
    out << "  <line x1=\"" << plotLeft << "\" y1=\"" << py << "\" x2=\""
        << (plotLeft + yTickLength) << "\" y2=\"" << py
        << "\" stroke=\"#111827\" stroke-width=\"1.0\"/>\n";

    if (isMajor) {
      out << "  <text x=\"" << px << "\" y=\"" << (plotBottom + 32.0)
          << "\" text-anchor=\"middle\" font-size=\"20\" "
             "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
          << std::setprecision(1) << value << "</text>\n";
      out << std::setprecision(6);

      out << "  <text x=\"" << (plotLeft - 20.0) << "\" y=\"" << (py + 7.0)
          << "\" text-anchor=\"end\" font-size=\"20\" "
             "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">"
          << std::setprecision(1) << value << "</text>\n";
      out << std::setprecision(6);
    }
  }

  out << "  <text x=\"" << (style.width * 0.5) << "\" y=\"" << (style.height - 118.0)
      << "\" text-anchor=\"middle\" font-size=\"34\" font-weight=\"700\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">X</text>\n";
  out << "  <g transform=\"translate(48," << (style.topMargin + 0.5 * plotHeight)
      << ") rotate(-90)\">\n";
  out << "    <text text-anchor=\"middle\" font-size=\"34\" font-weight=\"700\" "
         "font-family=\"Arial, Helvetica, sans-serif\" fill=\"#111827\">Y</text>\n";
  out << "  </g>\n";

  out << "  <text x=\"" << (style.width * 0.5) << "\" y=\"" << (style.height - 42.0)
      << "\" text-anchor=\"middle\" font-size=\"24\" "
         "font-family=\"Times New Roman, Georgia, serif\" fill=\"#111827\">"
      << "(c) Structured quadrilateral mesh" << "</text>\n";

  out << "</svg>\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path outputDir =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("docs/results/2d/mesh/structured_quad");
    std::filesystem::create_directories(outputDir);

    const dgsem::OrthonormalLegendre2D reference(3);
    const dgsem::CartesianQuadMesh2D mesh(0.0, 1.0, 0.0, 1.0, 10, 10, reference);

    const std::filesystem::path outputSvg = outputDir / "mesh2d_structured_quad.svg";
    writeStructuredMeshSvg(outputSvg, mesh, PlotStyle{});

    std::cout << "Generated: " << outputSvg << "\n";
    std::cout << "Elements: " << mesh.numElements() << ", Faces: " << mesh.numFaces()
              << ", Global nodes: " << mesh.numGlobalNodes() << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Structured mesh visualization failed: " << e.what() << "\n";
    return 1;
  }
}
