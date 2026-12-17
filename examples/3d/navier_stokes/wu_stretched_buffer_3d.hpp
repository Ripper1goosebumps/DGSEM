#pragma once
#include "wu_air_sf6_implosion_3d.hpp"
#include "dgsem/core/3d/hexa/unstructured_hex_mesh_3d.hpp"
#include <fstream>
#include <filesystem>
#include <iomanip>

namespace dgsem::examples::wu_sf6 {
struct BufferRootMesh3D {
  std::unique_ptr<Mesh3D> mesh;
  std::array<std::vector<double>,3> axes;
  std::array<double,3> growth{{1,1,1}},maximumGrowth{{1,1,1}},largestSpacing{{0,0,0}};
};
inline std::vector<double> bufferAxis(double length,int mainElements,int bufferElements,
    double bufferLength,const std::string& distribution) {
  if(distribution=="geometric")return geometricBufferAxis3D(0,length,mainElements,bufferElements,bufferLength);
  if(distribution=="linear")return linearWidthBufferAxis3D(0,length,mainElements,bufferElements,bufferLength);
  throw std::invalid_argument("buffer-distribution: geometric/linear (linear interval widths)");
}
inline BufferRootMesh3D rootMesh(const OrthonormalLegendre3D& ref,double length,
    const std::array<int,3>& base,int bufferElements=0,double bufferLength=0,const std::string& distribution="geometric") {
  BufferRootMesh3D result;
  for(int d=0;d<3;++d) {
    result.axes[d]=bufferAxis(length,base[d],bufferElements,bufferLength,distribution);
    const auto& a=result.axes[d];
    for(std::size_t i=1;i<a.size();++i)result.largestSpacing[d]=std::max(result.largestSpacing[d],a[i]-a[i-1]);
    if(bufferElements>1)result.growth[d]=(a[base[d]+2]-a[base[d]+1])/(a[base[d]+1]-a[base[d]]);
    for(int j=base[d]+2;j<int(a.size());++j)
      result.maximumGrowth[d]=std::max(result.maximumGrowth[d],(a[j]-a[j-1])/(a[j-1]-a[j-2]));
  }
  if(bufferElements)
    result.mesh=std::make_unique<UnstructuredHexMesh3D>(CartesianHexMeshGenerator3D::buildTopology(
        result.axes[0],result.axes[1],result.axes[2],ref.numFaceNodes()),ref);
  else
    result.mesh=std::make_unique<CartesianHexMesh3D>(0,length,0,length,0,length,base[0],base[1],base[2],ref);
  return result;
}
inline void writeBufferAxes(const std::filesystem::path& path,
    const BufferRootMesh3D& roots,const std::array<int,3>& base) {
  std::ofstream out(path);out<<"axis,edge,coordinate,preceding_width,in_buffer\n"<<std::setprecision(17);
  for(int d=0;d<3;++d)for(std::size_t i=0;i<roots.axes[d].size();++i)
    out<<d<<','<<i<<','<<roots.axes[d][i]<<','<<(i?roots.axes[d][i]-roots.axes[d][i-1]:0.)<<','<<(i>std::size_t(base[d]))<<'\n';
  if(!out)throw std::runtime_error("Cannot write stretched root axis audit");
}
} // namespace dgsem::examples::wu_sf6
