#pragma once
#include "spherical_implosion_mixture_reference.hpp"
#include "spherical_implosion_options.hpp"
#include "concentric_bubble_profile.hpp"
#include <chrono>
#include <iostream>

namespace dgsem::examples::spherical_implosion::reference_driver {
namespace si=dgsem::examples::spherical_implosion;
inline int runReference(int argc,char** argv,bool concentric=false) {
  const dgsem::MPIEnvironment mpi(argc,argv);
  try {
    si::Parameters p;p.transport="chapman-enskog";p.endTime=.0002;p.referenceRadius=.4064;
    if(concentric)p.problem="concentric-bubble";
    int cells=2048,intervals=400,maxSteps=2000000;double cfl=.25,cflV=.1,core=.0127;
    std::filesystem::path directory="docs/results/3d/euler/spherical_implosion_mpi/reference";
    if(concentric)directory="docs/results/3d/navier_stokes/concentric_shock_bubble_mpi/reference";
    const auto args=si::options(argc,argv);
    if(args.count("help")) {
      if(mpi.isRoot())std::cout<<"Independent spherical pressure-equilibrium multicomponent NS reference, one process\n"
        <<"--cells=2048 --intervals=400 --t-end=0.0002 --reference-radius=0.4064 --output-dir=PATH\n"
        <<"--transport=chapman-enskog|constant|inviscid --problem=implosion|uniform|smooth-mixture|concentric-bubble --bubble-radius=0.0254\n"
        <<"--helium-fraction=0 --composition-amplitude=0 --temperature-amplitude=0 --profile-length=0.0254\n"
        <<"--gamma=1.399 --gas-constant=287.032230405 --gamma-helium=1.667 --gas-constant-helium=2077.057861\n"
        <<"--pressure=101300 --temperature=293 --mach=1.68 --shock-radius=0.0762\n"
        <<"--mu=0.0000185 --kappa=0.03 --diffusivity=0.0000714 --cfl=0.25 --cfl-parabolic=0.1\n"
        <<"--core-radius=0.0127 --max-steps=2000000\n";
      return 0;
    }
    if(mpi.size()!=1)throw std::invalid_argument("Run the independent reference with one process.");
    for(const auto& [key,value]:args) {
      if(key=="cells")cells=si::integer(value);else if(key=="intervals")intervals=si::integer(value);
      else if(key=="max-steps")maxSteps=si::integer(value);else if(key=="cfl")cfl=si::real(value);
      else if(key=="cfl-parabolic")cflV=si::real(value);else if(key=="core-radius")core=si::real(value);
      else if(key=="transport")p.transport=value;else if(key=="problem")p.problem=value;
      else if(key=="output-dir")directory=value;
      else {
        bool found=false;for(const auto& field:si::parameterNumbers(p)) {
          std::string name(field.first);std::replace(name.begin(),name.end(),'_','-');
          if(name=="end-time")name="t-end";
          if(key==name){*field.second=si::real(value);found=true;break;}
        }
        if(!found)throw std::invalid_argument("Unknown reference option: --"+key);
      }
    }
    p.validate();
    if((p.problem=="concentric-bubble")!=concentric)throw std::invalid_argument("Use the dedicated concentric bubble reference executable for concentric-bubble, and the background executable otherwise.");
    if(cells<8 || cells>500000 || intervals<1 || intervals>=10000 || cfl<=0 || cfl>.5 || cflV<=0 || cflV>.2 ||
        core<=0 || core>=p.referenceRadius || maxSteps<1 ||
        2LL*cells*(intervals+1)>std::numeric_limits<int>::max()/5)throw std::invalid_argument("Invalid reference grid/CFL/core/step limit.");
    const auto start=std::chrono::steady_clock::now();si::RadialMixtureSolver coarse(p,cells),fine(p,2*cells);
    std::filesystem::create_directories(directory);
    const auto file=directory/"reference_1d.csv";std::ofstream profile(file),history(directory/"reference_history.csv"),fluxes(directory/"reference_fluxes.csv"),bubble;
    if(!profile || !history || !fluxes)throw std::runtime_error("Could not create spherical NS reference output.");
    if(concentric) {
      bubble.open(directory/"reference_bubble_history.csv");if(!bubble)throw std::runtime_error("Could not create bubble reference history.");
      bubble<<"time,interface_valid,interface_radius,interface_inner_X09,interface_outer_X01,interface_width,coarse_interface_radius,incident_radius,incident_mach,transmitted_radius,transmitted_mach,outward_shock_radius,mass_helium,analytic_initial_helium_mass,mass_helium_balance,helium_mass_r10,helium_mass_r50,helium_mass_r90,core_pressure_mean,coarse_core_pressure_mean,temperature_max,temperature_peak_radius\n"<<std::setprecision(17);
    }
    fluxes<<"time,r,tau_rr,tau_tt,conduction_flux_in_Fv,helium_flux_in_Fv,diffusion_enthalpy_flux_in_Fv,energy_flux_in_Fv\n"<<std::setprecision(17);
    si::writeMetadata(profile,p);
    profile<<"time,r,density,radial_velocity,pressure,temperature,Y_He,theta,rho_air,rho_helium,coarse_density,coarse_radial_velocity,coarse_pressure,coarse_Y_He,coarse_theta,shock_radius,coarse_shock_radius,inward_radius,outward_radius,coarse_inward_radius,coarse_outward_radius,closure_relative\n"<<std::setprecision(17);
    history<<"time,coarse_cells,fine_cells,coarse_steps,fine_steps,shock_radius,coarse_shock_radius,shock_radius_difference,inward_radius,outward_radius,coarse_inward_radius,coarse_outward_radius,density_rms_difference,velocity_rms_difference,pressure_rms_difference,Y_He_rms_difference,theta_rms_difference,mass_air_balance,mass_helium_balance,energy_balance,core_radius,core_volume,core_pressure_mean,core_total_energy,core_internal_energy,core_pressure_mean_coarse,core_total_energy_coarse,center_pressure,center_temperature,center_pressure_peak_time_so_far,core_pressure_peak_time_so_far,coarse_core_pressure_peak_time_so_far,closure_relative_linf,rejected_attempts\n"<<std::setprecision(17);
    const auto post=fine.physics().downstream();
    std::cout<<"Spherical inward shock: independent multicomponent pressure-equilibrium NS reference\n"
      <<"Model: radial momentum / total energy / air and helium partial densities / independent advective theta\n"
      <<"Method: shell FV, primitive MUSCL, HLLC, SSPRK3; no DGSEM/BR1 assembly\n"
      <<"Geometry: exact shell volumes, 2*(p-tau_tt)/r, tau_rr=4*mu*(du/dr-u/r)/3\n"
      <<"Transport: "<<p.transport<<"; radial conduction, corrected species diffusion, diffusion enthalpy; zero theta viscous flux\n"
      <<"Problem: "<<p.problem<<", Y_He="<<p.heliumFraction<<", initial Mach="<<p.mach<<", initial radius="<<p.shockRadius
      <<", postshock u_r="<<post(1)<<"\nCells: "<<cells<<'/'<<2*cells<<", time span [s]: [0, "<<si::decimal(p.endTime)<<"]\n"<<std::flush;
    if(concentric)std::cout<<"Bubble: concentric pure helium sphere, radius = "<<p.bubbleRadius
      <<" m, pure air outside; common initial p/T, exact shell-volume fractions\n"
      <<"Wave diagnostics: separate air incident / helium transmitted / outward compressive candidates; zero means absent\n"<<std::flush;
    double peak=0,peakTime=0,corePeak=0,corePeakTime=0,coarseCorePeak=0,coarseCorePeakTime=0;
    const auto coreValues=[&](const si::RadialMixtureSolver& solver,const std::vector<si::MixturePrimitive>& w) {
      Eigen::Vector4d v=Eigen::Vector4d::Zero();const double dr=p.referenceRadius/w.size();
      for(std::size_t i=0;i<w.size();++i) {
        const double a=i*dr,b=std::min(core,(i+1)*dr);if(a>=core)break;
        const double volume=4*si::pi*(b*b*b-a*a*a)/3;const auto& q=solver.states()[i];
        v(0)+=volume;v(1)+=volume*w[i](2);v(2)+=volume*q(1);v(3)+=volume*w[i](2)*w[i](4);
      }
      v(1)/=v(0);return v;
    };
    for(int sample=0;sample<=intervals;++sample) {
      const double time=sample==intervals?p.endTime:p.endTime*sample/intervals;
      coarse.advanceTo(time,cfl,cflV,maxSteps);fine.advanceTo(time,cfl,cflV,maxSteps);
      const auto low=coarse.primitives(),high=fine.primitives();const auto lo=si::observables(low),hi=si::observables(high);
      const double rs=si::shockRadius(fine.radii(),hi,p.shockRadius),crs=si::shockRadius(coarse.radii(),lo,p.shockRadius);
      const auto fronts=si::frontRadii(fine.radii(),hi,p.shockRadius,p.mixtureGamma(p.heliumFraction)),cfronts=si::frontRadii(coarse.radii(),lo,p.shockRadius,p.mixtureGamma(p.heliumFraction));
      si::MixturePrimitive errors=si::MixturePrimitive::Zero();double volume=0,closure=0;
      for(std::size_t i=0;i<high.size();++i) {
        const auto other=si::interpolateMixture(coarse.radii(),low,fine.radii()[i]);const auto& w=high[i];
        if(fine.radii()[i]<=p.shockRadius*1.1){errors+=fine.volumes()[i]*(w-other).array().square().matrix();volume+=fine.volumes()[i];}
        const double mismatch=w(4)/p.mixtureTheta(w(3))-1;closure=std::max(closure,std::abs(mismatch));
        profile<<time<<','<<fine.radii()[i]<<','<<w(0)<<','<<w(1)<<','<<w(2)<<','<<si::mixtureTemperature(p,w)<<','<<w(3)<<','<<w(4)
          <<','<<fine.states()[i](2)<<','<<fine.states()[i](3);
        for(int j=0;j<5;++j)profile<<','<<other(j);
        profile<<','<<rs<<','<<crs<<','<<fronts.inward<<','<<fronts.outward<<','<<cfronts.inward<<','<<cfronts.outward<<','<<mismatch<<'\n';
      }
      const auto transport=fine.viscousFluxes(fine.states());
      for(std::size_t face=0;face<transport.faces.size();++face)fluxes<<time<<','<<p.referenceRadius*face/high.size()
        <<','<<transport.faces[face](0)<<','<<-.5*transport.faces[face](0)<<','<<transport.conductive[face]
        <<','<<transport.faces[face](3)<<','<<transport.enthalpy[face]<<','<<transport.faces[face](1)<<'\n';
      errors=(errors/volume).array().sqrt();
      const si::RadialMixtureState balance=fine.totals()-fine.initialTotals()+fine.integratedOutwardFlux();
      const auto central=coreValues(fine,high),centralCoarse=coreValues(coarse,low);
      if(high[0](2)>peak){peak=high[0](2);peakTime=time;}
      if(central(1)>corePeak){corePeak=central(1);corePeakTime=time;}
      if(centralCoarse(1)>coarseCorePeak){coarseCorePeak=centralCoarse(1);coarseCorePeakTime=time;}
      history<<time<<','<<cells<<','<<2*cells<<','<<coarse.steps()<<','<<fine.steps()<<','<<rs<<','<<crs<<','<<rs-crs
        <<','<<fronts.inward<<','<<fronts.outward<<','<<cfronts.inward<<','<<cfronts.outward;
      for(int j=0;j<5;++j)history<<','<<errors(j);
      history<<','<<balance(2)<<','<<balance(3)<<','<<balance(1)<<','<<core<<','<<central(0)<<','<<central(1)<<','<<central(2)<<','<<central(3)
        <<','<<centralCoarse(1)<<','<<centralCoarse(2)<<','<<high[0](2)<<','<<si::mixtureTemperature(p,high[0])<<','<<peakTime
        <<','<<corePeakTime<<','<<coarseCorePeakTime<<','<<closure<<','<<fine.rejected()+coarse.rejected()<<'\n';
      if(concentric) {
        const auto b=si::bubbleProfile(p,fine.radii(),high),cb=si::bubbleProfile(p,coarse.radii(),low);
        double tmax=0,tradius=0;
        for(std::size_t i=0;i<high.size();++i)if(const double t=si::mixtureTemperature(p,high[i]);t>tmax){tmax=t;tradius=fine.radii()[i];}
        bubble<<time<<','<<b.hasInterface<<','<<b.radius<<','<<b.inner<<','<<b.outer<<','<<b.width<<','<<cb.radius
          <<','<<b.incident<<','<<b.incidentMach<<','<<b.transmitted<<','<<b.transmittedMach<<','<<b.outward
          <<','<<fine.totals()(3)<<','<<si::analyticHeliumMass(p)<<','<<balance(3)
          <<','<<si::heliumMassRadius(fine,.1)<<','<<si::heliumMassRadius(fine,.5)<<','<<si::heliumMassRadius(fine,.9)
          <<','<<central(1)<<','<<centralCoarse(1)<<','<<tmax<<','<<tradius<<'\n';
        if(sample==0 || sample==intervals || sample%std::max(1,intervals/8)==0)
          std::cout<<"Bubble reference: time = "<<si::decimal(time)<<", interface_radius = "<<b.radius
            <<", incident_radius = "<<b.incident<<", incident_mach = "<<b.incidentMach
            <<", transmitted_radius = "<<b.transmitted<<", outward_shock_radius = "<<b.outward
            <<", helium_mass = "<<fine.totals()(3)<<", helium_balance = "<<balance(3)<<'\n'<<std::flush;
      }
      if(sample==0 || sample==intervals || sample%std::max(1,intervals/8)==0)
        std::cout<<"Reference: time = "<<si::decimal(time)<<", shock_radius = "<<rs<<", inward_radius = "<<fronts.inward
          <<", outward_radius = "<<fronts.outward<<", core_pressure = "<<central(1)<<", center_pressure = "<<high[0](2)
          <<", density_rms_gap = "<<errors(0)<<", theta_rms_gap = "<<errors(4)<<", energy_balance = "<<balance(1)
          <<", steps = "<<fine.steps()<<'\n'<<std::flush;
    }
    profile.close();history.close();fluxes.close();if(concentric)bubble.close();
    if(!profile || !history || !fluxes || (concentric && !bubble))throw std::runtime_error("Failed writing spherical NS reference CSV.");
    std::cout<<"Reference CSV: "<<file<<"\nFinal: time = "<<si::decimal(p.endTime)<<", coarse/fine steps = "<<coarse.steps()<<'/'<<fine.steps()
      <<", rejected_attempts = "<<coarse.rejected()+fine.rejected()<<", center_pressure_peak_time = "<<si::decimal(peakTime)
      <<", core_pressure_peak_time = "<<si::decimal(corePeakTime)
      <<", wall_time = "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<" s\n";
    return 0;
  }catch(const std::exception& e){if(mpi.isRoot())std::cerr<<"Spherical reference error: "<<e.what()<<'\n';return 1;}
}

} // namespace dgsem::examples::spherical_implosion::reference_driver
