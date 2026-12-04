#include "dgsem/equations/2d/multicomponent_transport_2d.hpp"
#include <utility>

namespace dgsem {
ConstantMuPrNoSpeciesDiffusion2D::ConstantMuPrNoSpeciesDiffusion2D(int n,double mu,double pr)
    :ConstantMuPrNoSpeciesDiffusion(n,mu,pr) {}
BinaryChapmanEnskogTransport2D::BinaryChapmanEnskogTransport2D(
    std::array<ChapmanEnskogSpeciesTransportData2D,2> species)
    :BinaryChapmanEnskogTransport(std::move(species)) {}
}  // namespace dgsem
