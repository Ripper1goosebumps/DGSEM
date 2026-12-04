#pragma once

#include "dgsem/equations/multicomponent_transport.hpp"

namespace dgsem {
using MulticomponentTransportProperties2D=MulticomponentTransportProperties;
using MulticomponentTransportClosure2D=MulticomponentTransportClosure;
using ChapmanEnskogSpeciesTransportData2D=ChapmanEnskogSpeciesTransportData;

// Legacy public names; constitutive coefficients are independent of dimension.
class ConstantMuPrNoSpeciesDiffusion2D final:public ConstantMuPrNoSpeciesDiffusion {
 public:
  ConstantMuPrNoSpeciesDiffusion2D(int components,double mu,double prandtl);
  std::string name() const override { return "ConstantMuPrNoSpeciesDiffusion2D"; }
};
class BinaryChapmanEnskogTransport2D final:public BinaryChapmanEnskogTransport {
 public:
  explicit BinaryChapmanEnskogTransport2D(std::array<ChapmanEnskogSpeciesTransportData2D,2> species);
  std::string name() const override { return "BinaryChapmanEnskogTransport2D"; }
};
}  // namespace dgsem
