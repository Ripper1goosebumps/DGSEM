#pragma once

#include "spherical_implosion_3d.hpp"
#include "concentric_bubble_profile.hpp"

namespace dgsem::examples::spherical_implosion {

inline void writePerturbationGeometry(const std::filesystem::path& directory,const Problem& problem) {
  const auto& shape=problem.perturbation();
  std::ofstream out(directory/"interface_perturbation_initial_surface.csv");
  out<<"dx,dy,dz,spherical_mean_weight,radius,displacement_from_mean,x,y,z,normalized_harmonic_field\n"<<std::setprecision(17);
  for(const auto& q:shape.angularQuadrature()) {
    const double r=shape.radius(q.direction);
    out<<q.direction.x()<<','<<q.direction.y()<<','<<q.direction.z()<<','<<q.weight<<','<<r<<','<<r-shape.meanRadius();
    for(int d=0;d<3;++d)out<<','<<r*q.direction(d);
    out<<','<<shape.field(q.direction)<<'\n';
  }
  out.close();if(!out)throw std::runtime_error("Could not write perturbation geometry.");
  std::ofstream coefficients(directory/"interface_perturbation_coefficients.csv");
  coefficients<<"degree,m,real_basis,coefficient\n"<<std::setprecision(17);
  const auto& c=shape.coefficients();
  for(std::size_t i=0;i<c.size();++i)
    coefficients<<shape.options().degree<<','<<(i?int((i+1)/2):0)<<','<<(i==0?"zonal":i%2?"cosine":"sine")<<','<<c[i]<<'\n';
  coefficients.close();if(!coefficients)throw std::runtime_error("Could not write perturbation coefficients.");
}

inline void writeRays(const std::filesystem::path& path, const Problem& problem, const Rays& rays, double time,
    const MPIEnvironment& mpi) {
  mpiCollectiveTry(mpi.communicator(), "write spherical rays", [&] {
    if (!mpi.isRoot()) return;
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Could not create ray CSV.");
    out << "time,direction,dx,dy,dz,r,density,radial_velocity,pressure,temperature,reference_density,reference_radial_velocity,reference_pressure,shock_radius,reference_shock_radius,Y_He,theta,reference_temperature,reference_Y_He,reference_theta,X_He,reference_X_He,closure_relative,initial_interface_radius,interface_perturbation\n" << std::setprecision(17);
    std::vector<double> initialRadii;
    for(const auto& direction:directions())initialRadii.push_back(problem.parameters().problem=="concentric-bubble"?problem.perturbation().radius(direction):0.);
    for (std::size_t d = 0; d < directions().size(); ++d) for (std::size_t i = 0; i < rays.radii.size(); ++i) {
      const auto& q = rays.profiles[d * rays.radii.size() + i];
      const auto exact=problem.reference().evaluateMixture(rays.radii[i],time);
      const auto& mixture=rays.mixtureProfiles[d*rays.radii.size()+i];
      out << decimal(time) << ',' << d;
      for (int v = 0; v < 3; ++v) out << ',' << directions()[d](v);
      out << ',' << rays.radii[i] << ',' << q(0) << ',' << q(1) << ',' << q(2)
          << ',' << mixture(3);
      for (int v = 0; v < 3; ++v) out << ',' << exact(v);
      out << ',' << rays.shockRadii[d] << ',' << problem.reference().shockRadiusAt(time)<<','<<mixture(4)<<','<<mixture(5)
          <<','<<mixtureTemperature(problem.parameters(),exact)<<','<<exact(3)<<','<<exact(4)
          <<','<<heliumMoleFraction(problem.parameters(),mixture(4))<<','<<heliumMoleFraction(problem.parameters(),exact(3))
          <<','<<mixture(5)/problem.parameters().mixtureTheta(mixture(4))-1
          <<','<<initialRadii[d]<<','<<problem.perturbed()<<'\n';
    }
    out.flush(); if (!out) throw std::runtime_error("Could not write ray CSV.");
  });
}

// Physical J-weighted shells. Standard deviations include radial variation
// across the finite-width bin as well as angular/grid variation.
inline void writeShells(const std::filesystem::path& path, const Problem& problem, const Field3D& u,
    const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local, int bins, double time, const MPIEnvironment& mpi) {
  Eigen::MatrixXd moments, total;
  mpiCollectiveTry(mpi.communicator(), "spherical shell moments", [&] {
    moments = Eigen::MatrixXd::Zero(14, bins); total.resize(14, bins);
    const auto& mesh = local.mesh();
    for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
      const Eigen::Vector3d x(mesh.x()(q,e), mesh.y()(q,e), mesh.z()(q,e));
      const double r = x.norm(); if (r > problem.halfWidth()) continue;
      const int bin = std::min(bins - 1, static_cast<int>(r / problem.halfWidth() * bins));
      const double w = ref.weights()(q) * mesh.jacobians()(q,e);
      const auto state = stateAt(u,q,e); const auto v = problem.radial(state,x);
      moments(0,bin) += w;
      moments.col(bin).segment<3>(1) += w * v;
      moments.col(bin).segment<3>(4) += w * v.array().square().matrix();
      moments(7,bin)+=w*problem.tangential(state,x);
      const Eigen::Vector3d extra(problem.equation().temperature(state),state(5)/v(0),problem.equation().theta(state));
      moments.col(bin).segment<3>(8)+=w*extra;moments.col(bin).segment<3>(11)+=w*extra.array().square().matrix();
    }
  });
#if DGSEM_USE_MPI
  if (MPI_Reduce(moments.data(), mpi.isRoot() ? total.data() : nullptr, static_cast<int>(moments.size()),
      MPI_DOUBLE, MPI_SUM, 0, mpi.communicator()) != MPI_SUCCESS) throw std::runtime_error("Shell reduction failed.");
#else
  total = std::move(moments);
#endif
  mpiCollectiveTry(mpi.communicator(), "write spherical shells", [&] {
    if (!mpi.isRoot()) return;
    std::ofstream out(path); if (!out) throw std::runtime_error("Could not create shell CSV.");
    out << "time,r_min,r_max,r_center,quadrature_volume,density_mean,radial_velocity_mean,pressure_mean,density_std,radial_velocity_std,pressure_std,tangential_speed_mean,reference_density,reference_radial_velocity,reference_pressure,temperature_mean,Y_He_mean,theta_mean,temperature_std,Y_He_std,theta_std,reference_temperature,reference_Y_He,reference_theta\n" << std::setprecision(17);
    for (int b = 0; b < bins; ++b) {
      // Empty shells are omitted rather than reporting a fictitious zero state.
      if (total(0,b) == 0) continue;
      const double r = problem.halfWidth() * (b + .5) / bins;
      const RadialState mean = total.col(b).segment<3>(1) / total(0,b);
      const RadialState variance = (total.col(b).segment<3>(4) / total(0,b) - mean.array().square().matrix()).cwiseMax(0);
      out << decimal(time) << ',' << problem.halfWidth() * b / bins << ',' << problem.halfWidth() * (b+1) / bins << ',' << r << ',' << total(0,b);
      for (int v = 0; v < 3; ++v) out << ',' << mean(v);
      for (int v = 0; v < 3; ++v) out << ',' << std::sqrt(variance(v));
      out << ',' << total(7,b) / total(0,b);
      const auto exact=problem.reference().evaluateMixture(r,time);
      for (int v = 0; v < 3; ++v) out << ',' << exact(v);
      const Eigen::Vector3d extra=total.col(b).segment<3>(8)/total(0,b);
      const Eigen::Vector3d extraVar=(total.col(b).segment<3>(11)/total(0,b)-extra.array().square().matrix()).cwiseMax(0);
      for(int v=0;v<3;++v)out<<','<<extra(v);
      for(int v=0;v<3;++v)out<<','<<std::sqrt(extraVar(v));
      out<<','<<mixtureTemperature(problem.parameters(),exact)<<','<<exact(3)<<','<<exact(4)<<'\n';
    }
    out.flush(); if (!out) throw std::runtime_error("Could not write shell CSV.");
  });
}

inline void writeVtk(const std::filesystem::path& directory, const std::string& stem, const Problem& problem,
    const Field3D& u, const Eigen::VectorXd& alpha, const OrthonormalLegendre3D& ref, const StaticLocalMesh3D& local,
    double time, const MPIEnvironment& mpi) {
  Field3D field;
  mpiCollectiveTry(mpi.communicator(), "spherical VTK fields", [&] {
    field = Field3D(problem.perturbed()?17:14, ref.numNodes(), u.numElements());
    const auto& mesh = local.mesh(); const auto& eq = problem.equation();
    for (int e = 0; e < u.numElements(); ++e) for (int q = 0; q < ref.numNodes(); ++q) {
      const Eigen::Vector3d x(mesh.x()(q,e), mesh.y()(q,e), mesh.z()(q,e));
      const auto state = stateAt(u,q,e); const auto v = problem.radial(state,x);
      field.var(0)(q,e) = v(0); field.var(1)(q,e) = v(1); field.var(2)(q,e) = v(2);
      field.var(3)(q,e) = eq.temperature(state); field.var(4)(q,e) = problem.tangential(state,x);
      field.var(5)(q,e) = x.norm(); field.var(6)(q,e) = alpha(e); field.var(7)(q,e) = eq.theta(state);
      field.var(8)(q,e)=v(2)-problem.reference().evaluate(x.norm(),time)(2);
      field.var(9)(q,e)=state(5)/v(0);field.var(10)(q,e)=state(4);field.var(11)(q,e)=state(5);
      field.var(12)(q,e)=heliumMoleFraction(problem.parameters(),state(5)/v(0));
      field.var(13)(q,e)=eq.pressureClosureMismatch(state)/v(2);
      if(problem.perturbed()) {
        field.var(14)(q,e)=problem.perturbation().radius(x);
        field.var(15)(q,e)=x.norm()-field.var(14)(q,e);
        field.var(16)(q,e)=problem.perturbation().field(x);
      }
    }
  });
  VtuOutputOptions3D options; options.format = VtuDataFormat3D::kAppendedRaw;
  std::vector<std::string> names{"density","radial_velocity","pressure","temperature","tangential_speed","radius","alpha","theta","pressure_minus_reference","Y_He","rho_air","rho_helium","X_He","closure_relative"};
  if(problem.perturbed())for(const char* name:{"initial_interface_radius","initial_interface_signed_distance","initial_perturbation_field"})names.emplace_back(name);
  writeMPIFieldSolutionVtu3D(directory, stem, ref, local.mesh(), local, field,names,
      time, options, mpi.communicator());
}
} // namespace dgsem::examples::spherical_implosion
