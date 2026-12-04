#pragma once

#include "dgsem3d.hpp"

#include <cmath>
#include <stdexcept>

namespace dgsem::examples::ns3d {

// Fixed physical [0,1]^3 with matching periodic faces. This changes geometry,
// not the physical manufactured solution or its analytic conservative source.
inline CurvilinearHexMapping3D periodicMmsMapping3D(double amplitude = .04) {
  if (!std::isfinite(amplitude) || amplitude<0 || amplitude>.06)
    throw std::invalid_argument("NS MMS warp amplitude must be in [0,0.06].");
  return [amplitude](double r,double s,double t) {
    constexpr double pi=3.141592653589793238462643383279502884;
    const double wave=std::sin(pi*r)*std::sin(pi*s)*std::sin(pi*t);
    return Eigen::Vector3d(.5*(r+1)+amplitude*wave,
        .5*(s+1)-.75*amplitude*wave,.5*(t+1)+.625*amplitude*wave);
  };
}

}  // namespace dgsem::examples::ns3d
