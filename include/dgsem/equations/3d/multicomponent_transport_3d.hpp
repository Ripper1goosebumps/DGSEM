#pragma once

#include "dgsem/equations/multicomponent_transport.hpp"

namespace dgsem {
using MulticomponentTransportProperties3D=MulticomponentTransportProperties;
using MulticomponentTransportClosure3D=MulticomponentTransportClosure;
using ChapmanEnskogSpeciesTransportData3D=ChapmanEnskogSpeciesTransportData;
using ConstantMulticomponentTransport3D=ConstantMulticomponentTransport;
class ConstantMuPrNoSpeciesDiffusion3D final:public ConstantMuPrNoSpeciesDiffusion {
 public:
  using ConstantMuPrNoSpeciesDiffusion::ConstantMuPrNoSpeciesDiffusion;
  std::string name() const override {return "ConstantMuPrNoSpeciesDiffusion3D";}
};
class BinaryChapmanEnskogTransport3D final:public BinaryChapmanEnskogTransport {
 public:
  using BinaryChapmanEnskogTransport::BinaryChapmanEnskogTransport;
  std::string name() const override {return "BinaryChapmanEnskogTransport3D";}
};
}  // namespace dgsem
