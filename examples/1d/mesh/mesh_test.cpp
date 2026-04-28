#include "dgsem1d.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool isStrictlyIncreasing(const Eigen::VectorXd& values) {
  for (int i = 0; i + 1 < values.size(); ++i) {
    if (values(i + 1) <= values(i)) {
      return false;
    }
  }
  return true;
}

void validateMesh(const dgsem::Mesh1D& mesh, const dgsem::OrthonormalLegendre1D& ref,
                  double tol = 1e-12) {
  if (mesh.numElements() < 1) {
    throw std::runtime_error("Mesh must contain at least one element.");
  }
  if (!isStrictlyIncreasing(mesh.edges())) {
    throw std::runtime_error("Mesh edges are not strictly increasing.");
  }
  if ((mesh.elementSizes().array() <= 0.0).any()) {
    throw std::runtime_error("Mesh has non-positive element size.");
  }

  const Eigen::MatrixXd X = mesh.physicalNodes(ref.nodes());
  const Eigen::VectorXd& edges = mesh.edges();

  for (int e = 0; e < mesh.numElements(); ++e) {
    if (std::abs(X(0, e) - edges(e)) > tol) {
      throw std::runtime_error("Left mapped node does not match element left edge.");
    }
    if (std::abs(X(X.rows() - 1, e) - edges(e + 1)) > tol) {
      throw std::runtime_error("Right mapped node does not match element right edge.");
    }
    for (int i = 0; i + 1 < X.rows(); ++i) {
      if (X(i + 1, e) <= X(i, e)) {
        throw std::runtime_error("Physical nodes are not strictly increasing in an element.");
      }
    }
  }
}

void writeMeshSvg(const std::filesystem::path& outputPath, const dgsem::Mesh1D& mesh,
                  const dgsem::OrthonormalLegendre1D& ref,
                  const std::string& title) {
  const Eigen::VectorXd& edges = mesh.edges();
  const Eigen::MatrixXd X = mesh.physicalNodes(ref.nodes());

  const double xMin = edges(0);
  const double xMax = edges(edges.size() - 1);

  const int width = 1500;
  const int height = 260;
  const double margin = 70.0;
  const double axisY = 140.0;

  auto mapX = [&](double x) {
    return margin + (x - xMin) / (xMax - xMin) * (static_cast<double>(width) - 2.0 * margin);
  };

  std::ofstream out(outputPath);
  if (!out) {
    throw std::runtime_error("Cannot open output SVG file: " + outputPath.string());
  }

  out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width
      << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height
      << "\">\n";
  out << "  <rect x=\"0\" y=\"0\" width=\"" << width << "\" height=\"" << height
      << "\" fill=\"#ffffff\"/>\n";

  out << "  <text x=\"" << margin
      << "\" y=\"40\" font-size=\"26\" font-family=\"Arial\" fill=\"#111827\">"
      << title << "</text>\n";

  out << "  <line x1=\"" << margin << "\" y1=\"" << axisY << "\" x2=\""
      << (width - margin) << "\" y2=\"" << axisY
      << "\" stroke=\"#111827\" stroke-width=\"3\"/>\n";

  for (int i = 0; i < edges.size(); ++i) {
    const double px = mapX(edges(i));
    out << "  <line x1=\"" << px << "\" y1=\"" << (axisY - 35.0)
        << "\" x2=\"" << px << "\" y2=\"" << (axisY + 35.0)
        << "\" stroke=\"#ef4444\" stroke-width=\"2\"/>\n";

    out << std::fixed << std::setprecision(3);
    out << "  <text x=\"" << px << "\" y=\"" << (axisY + 55.0)
        << "\" text-anchor=\"middle\" font-size=\"12\" font-family=\"Arial\" fill=\"#374151\">"
        << edges(i) << "</text>\n";
  }

  for (int e = 0; e < X.cols(); ++e) {
    for (int i = 0; i < X.rows(); ++i) {
      const double px = mapX(X(i, e));
      out << "  <circle cx=\"" << px << "\" cy=\"" << axisY
          << "\" r=\"4\" fill=\"#2563eb\"/>\n";
    }
  }

  out << "  <text x=\"" << margin
      << "\" y=\"200\" font-size=\"14\" font-family=\"Arial\" fill=\"#1f2937\">"
      << "Red ticks: element edges; Blue dots: DG interpolation nodes (GLL-mapped)."
      << "</text>\n";

  out << "</svg>\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::filesystem::path outputDir =
        (argc > 1) ? std::filesystem::path(argv[1]) : std::filesystem::path("docs/results/1d/mesh/generation_test");
    std::filesystem::create_directories(outputDir);

    const dgsem::OrthonormalLegendre1D reference(5);

    const dgsem::SegmentMesh1D uniformMesh(0.0, 1.0, 12);

    Eigen::VectorXd nonuniformEdges(13);
    for (int i = 0; i < nonuniformEdges.size(); ++i) {
      const double s = static_cast<double>(i) / static_cast<double>(nonuniformEdges.size() - 1);
      nonuniformEdges(i) = (std::exp(2.5 * s) - 1.0) / (std::exp(2.5) - 1.0);
    }
    const dgsem::SegmentMesh1D nonuniformMesh(nonuniformEdges);

    validateMesh(uniformMesh, reference);
    validateMesh(nonuniformMesh, reference);

    const std::filesystem::path uniformSvg = outputDir / "mesh_uniform.svg";
    const std::filesystem::path nonuniformSvg = outputDir / "mesh_nonuniform.svg";

    writeMeshSvg(uniformSvg, uniformMesh, reference,
                 "Uniform Mesh Test (12 elements, N=5 reference nodes)");
    writeMeshSvg(nonuniformSvg, nonuniformMesh, reference,
                 "Nonuniform Mesh Test (exp stretching, 12 elements, N=5)");

    std::cout << "Mesh checks passed.\n";
    std::cout << "Generated: " << uniformSvg << "\n";
    std::cout << "Generated: " << nonuniformSvg << "\n";

    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Mesh test failed: " << e.what() << "\n";
    return 1;
  }
}

