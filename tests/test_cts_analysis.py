import numpy as np
import pytest
from tokamak_analysis.cts_analysis import analyze_cts_spectrum, cts_spectral_density

def _case():
    f0=140e9; f=np.unique(np.r_[np.linspace(-7e9,-.8e9,60),np.linspace(-.8e9,.8e9,401),np.linspace(.8e9,7e9,60)]); g={"scattering_angle_rad":np.deg2rad(110.)}
    ions=[{"name":"D+","charge_state":1,"mass_amu":2.014}]
    return f0,f,g,ions,[1.],np.eye(f.size)


def test_cts_forward_model_has_finite_dilute_density_limit():
    f0, f, geometry, ions, fractions, _ = _case()
    spectrum = cts_spectral_density(
        f, f0, geometry,
        electron_density_m3=1e-300,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
    )
    # Optimizers may probe representable but extremely dilute trial states.
    # The Maxwellian susceptibility must approach zero continuously rather
    # than divide by an underflowed n*(Z*e)^2 intermediate.
    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum >= 0.0)
    assert np.any(spectrum > 0.0)

def test_cts_scattering_wave_number_includes_scattered_photon_frequency():
    from tokamak_analysis.cts_analysis import _frequency_dependent_scattering_wave_number

    f0 = 140e9
    shifts = np.array([-7e9, 0.0, 7e9])
    angle = np.deg2rad(110.0)
    actual = _frequency_dependent_scattering_wave_number(shifts, f0, angle)
    scattered = f0 + shifts
    expected = (2.0 * np.pi / 299792458.0) * np.sqrt(
        f0**2 + scattered**2 - 2.0 * f0 * scattered * np.cos(angle)
    )
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=0.0)
    assert actual[0] != pytest.approx(actual[2], rel=1e-8)
    assert actual[1] == pytest.approx(
        4.0 * np.pi * f0 / 299792458.0 * np.sin(angle / 2.0),
        rel=2e-15,
    )


def test_cts_multi_ion_species_resolved_flow_matches_common_flow_limit():
    f0, f, geometry, _, _, _ = _case()
    ions = [
        {"name": "D+", "charge_state": 1, "mass_amu": 2.014},
        {"name": "C6+", "charge_state": 6, "mass_amu": 12.0},
    ]
    common = dict(
        electron_density_m3=2.0e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=[800.0, 900.0], ion_species=ions,
        ion_fractions=[0.7, 0.3], electron_velocity_projection_m_s=0.0,
    )
    scalar = cts_spectral_density(
        f, f0, geometry, ion_velocity_projection_m_s=1.5e4, **common
    )
    vector = cts_spectral_density(
        f, f0, geometry, ion_velocity_projection_m_s=[1.5e4, 1.5e4], **common
    )
    mapping = cts_spectral_density(
        f, f0, geometry,
        ion_velocity_projection_m_s={"D+": 1.5e4, "C6+": 1.5e4}, **common
    )
    np.testing.assert_allclose(vector, scalar, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(mapping, scalar, rtol=1e-12, atol=0.0)


def test_cts_differential_multi_ion_flow_changes_physical_spectrum():
    f0, f, geometry, _, _, _ = _case()
    ions = [
        {"name": "D+", "charge_state": 1, "mass_amu": 2.014},
        {"name": "C6+", "charge_state": 6, "mass_amu": 12.0},
    ]
    common = dict(
        electron_density_m3=2.0e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=[800.0, 900.0], ion_species=ions,
        ion_fractions=[0.7, 0.3], electron_velocity_projection_m_s=0.0,
    )
    common_flow = cts_spectral_density(
        f, f0, geometry, ion_velocity_projection_m_s=0.0, **common
    )
    differential_flow = cts_spectral_density(
        f, f0, geometry,
        ion_velocity_projection_m_s={"D+": -8.0e4, "C6+": 1.2e5}, **common
    )
    assert np.all(np.isfinite(differential_flow))
    assert np.all(differential_flow >= 0.0)
    assert not np.allclose(differential_flow, common_flow, rtol=1e-8, atol=0.0)


def test_cts_species_resolved_flow_requires_exact_species_keys_and_subluminal_values():
    f0, f, geometry, _, _, _ = _case()
    ions = [
        {"name": "D+", "charge_state": 1, "mass_amu": 2.014},
        {"name": "C6+", "charge_state": 6, "mass_amu": 12.0},
    ]
    common = dict(
        electron_density_m3=2.0e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0, ion_species=ions, ion_fractions=[0.7, 0.3],
        electron_velocity_projection_m_s=0.0,
    )
    with pytest.raises(ValueError, match="exactly the ion species names"):
        cts_spectral_density(
            f, f0, geometry, ion_velocity_projection_m_s={"D+": 0.0}, **common
        )
    with pytest.raises(ValueError, match="subluminal"):
        cts_spectral_density(
            f, f0, geometry, ion_velocity_projection_m_s=[0.0, 3.0e8], **common
        )



def test_cts_multi_ion_flow_inference_recovers_species_resolved_projections():
    from tokamak_analysis.cts_analysis import fit_cts_ion_species_flows

    f0, frequency, geometry, _, _, _ = _case()
    ions = [
        {"name": "D+", "charge_state": 1, "mass_amu": 2.014},
        {"name": "C6+", "charge_state": 6, "mass_amu": 12.0},
    ]
    fractions = [0.7, 0.3]
    truth = {"D+": -4.0e4, "C6+": 8.0e4}
    physical = cts_spectral_density(
        frequency, f0, geometry,
        electron_density_m3=2.0e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=[800.0, 900.0], ion_species=ions,
        ion_fractions=fractions, electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=truth,
    )
    measured = 2.4e4 * physical + 3.0
    result = fit_cts_ion_species_flows(
        frequency, measured, probe_frequency_Hz=f0,
        scattering_geometry=geometry, electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0, ion_temperature_eV=[800.0, 900.0],
        ion_species=ions, ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        instrument_response=np.eye(frequency.size),
        ion_velocity_initial_m_s={"D+": -3.5e4, "C6+": 7.5e4},
        signal_uncertainty=np.full_like(measured, 0.01 * np.max(measured)),
    )
    assert result["optimizer_success"] is True
    assert result["identifiability"] == "identifiable_conditional_on_fixed_plasma_inputs"
    assert result["result_classification"] == "Conditional"
    assert result["reportable_as_inferred_parameter"] is True
    assert result["ion_velocity_projection_m_s"]["D+"] == pytest.approx(truth["D+"], rel=0.03, abs=1e3)
    assert result["ion_velocity_projection_m_s"]["C6+"] == pytest.approx(truth["C6+"], rel=0.03, abs=1e3)
    assert result["parameter_covariance"].shape == (4, 4)


def test_cts_omitted_background_state_does_not_claim_a_physical_zero():
    from tokamak_analysis.cts_analysis import cts_spectral_density

    f0, f, geometry, ions, fractions, response = _case()
    physical = cts_spectral_density(
        f, f0, geometry,
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
    )
    measured = 2.4e4 * physical + 3.0
    result = analyze_cts_spectrum(
        f, measured,
        probe_frequency_Hz=f0,
        scattering_geometry=geometry,
        ion_species=ions,
        ion_fractions=fractions,
        instrument_response=response,
        electron_density_initial_m3=2.0e19,
        electron_temperature_initial_eV=1200.0,
        ion_temperature_initial_eV=800.0,
        ion_velocity_initial_m_s=0.0,
        electron_velocity_projection_m_s=0.0,
        global_search=False,
        inversion_method="local_least_squares",
    )
    assert result["background_state"] == "uncharacterized_constant_offset"
    assert result["background_state_is_explicit"] is False
    assert result["background_zero_assumption"] is False
    assert result["physical_background_zero"] is None
    assert result["background_state_provenance"] == (
        "unresolved_legacy_default_constant_offset_nuisance"
    )


def test_cts_explicit_zero_background_declaration_is_preserved():
    from tokamak_analysis.cts_analysis import cts_spectral_density

    f0, f, geometry, ions, fractions, response = _case()
    physical = cts_spectral_density(
        f, f0, geometry,
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
    )
    result = analyze_cts_spectrum(
        f, 2.4e4 * physical,
        probe_frequency_Hz=f0,
        scattering_geometry=geometry,
        ion_species=ions,
        ion_fractions=fractions,
        instrument_response=response,
        electron_density_initial_m3=2.0e19,
        electron_temperature_initial_eV=1200.0,
        ion_temperature_initial_eV=800.0,
        ion_velocity_initial_m_s=0.0,
        electron_velocity_projection_m_s=0.0,
        global_search=False,
        inversion_method="local_least_squares",
        background_state="assumed_zero",
    )
    assert result["background_state"] == "assumed_zero"
    assert result["background_state_is_explicit"] is True
    assert result["background_zero_assumption"] is True
    assert result["physical_background_zero"] is True


def test_cts_automatic_optimizer_seed_estimation_from_calibrated_spectral_shape():
    from tokamak_analysis.cts_analysis import estimate_cts_optimizer_initial_parameters
    f0,f,g,ions,frac,response=_case()
    center=1.7e8
    spectrum=0.03+np.exp(-0.5*((f-center)/1.1e9)**2)+0.22*np.exp(-0.5*((f-center)/1.7e8)**2)
    seeds=estimate_cts_optimizer_initial_parameters(
        f,spectrum,probe_frequency_Hz=f0,scattering_geometry=g,
        ion_species=ions,ion_fractions=frac,
    )
    assert seeds["electron_density_m3"]>0
    assert seeds["electron_temperature_eV"]>0
    assert seeds["ion_temperature_eV"]>0
    assert seeds["role"]=="optimizer_initial_estimates_only"
    assert "alpha=1" in seeds["density_seed_assumption"]


def test_cts_automatic_optimizer_seed_rejects_spectrum_without_contrast():
    from tokamak_analysis.cts_analysis import estimate_cts_optimizer_initial_parameters
    f0,f,g,ions,frac,response=_case()
    with pytest.raises(ValueError, match="no positive contrast"):
        estimate_cts_optimizer_initial_parameters(
            f,np.ones_like(f),probe_frequency_Hz=f0,scattering_geometry=g,
            ion_species=ions,ion_fractions=frac,
        )


def test_cts_global_search_requires_explicit_finite_scientific_bounds():
    f0,f,g,ions,frac,response=_case()
    with pytest.raises(ValueError, match="Global search requires explicit finite parameter_bounds"):
        analyze_cts_spectrum(
            f,np.ones_like(f),probe_frequency_Hz=f0,scattering_geometry=g,
            ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
            instrument_response=response,electron_density_initial_m3=2e19,
            electron_temperature_initial_eV=1200.0,ion_temperature_initial_eV=800.0,
            ion_velocity_initial_m_s=0.0,global_search=True,inversion_method="differential_evolution",
        )


def test_cts_maxwellian_fast_ion_requires_explicit_temperature_initial_estimate():
    f0,f,g,ions,frac,response=_case()
    with pytest.raises(ValueError, match="fast_ion.temperature_initial_eV is required"):
        analyze_cts_spectrum(
            f,np.ones_like(f),probe_frequency_Hz=f0,scattering_geometry=g,
            ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
            instrument_response=response,electron_density_initial_m3=2e19,
            electron_temperature_initial_eV=1200.0,ion_temperature_initial_eV=800.0,
            ion_velocity_initial_m_s=0.0,
            fast_ion={"kind":"maxwellian","species_index":0,"fraction_initial":0.1},
            global_search=False, inversion_method="local_least_squares",
        )


def test_cts_forward_model_is_finite_positive_and_geometry_sensitive():
    f0,f,g,ions,frac,_=_case()
    a=cts_spectral_density(f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=0.0)
    b=cts_spectral_density(f,f0,{"scattering_angle_rad":np.deg2rad(70.)},electron_density_m3=2e19,electron_temperature_eV=1200,ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=0.0)
    assert a.shape==f.shape and np.all(np.isfinite(a)) and np.all(a>=0) and not np.allclose(a,b,rtol=1e-8,atol=0.0)

def test_cts_inversion_recovers_controlled_synthetic_parameters():
    f0,f,g,ions,frac,response=_case(); truth=(2e19,1200.,800.,1.5e4,2.5e5)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=truth[4],ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    out=analyze_cts_spectrum(f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,ion_fractions=frac,instrument_response=response,
      signal_uncertainty=np.full_like(y,.02*np.max(y)),electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
      ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3],global_search=False,inversion_method="local_least_squares")
    assert out["electron_density_m3"]==pytest.approx(truth[0],rel=.08)
    assert out["electron_temperature_eV"]==pytest.approx(truth[1],rel=.08)
    assert out["ion_temperature_eV"]==pytest.approx(truth[2],rel=.08)
    assert out["ion_velocity_projection_m_s"]==pytest.approx(truth[3],rel=.08)
    assert out["electron_velocity_projection_m_s"] == pytest.approx(truth[4],rel=0.12)
    assert out["electron_velocity_projection_is_fitted"] is True
    assert out["electron_velocity_projection_uncertainty_m_s"] >= 0.0

def test_cts_hot_ion_component_forward_model():
    f0,f,g,ions,frac,_=_case()
    z=cts_spectral_density(f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,ion_temperature_eV=800,
      ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=0.0,fast_ion={"kind":"maxwellian","species_index":0,"fraction":.08,"temperature_eV":12000})
    assert np.all(np.isfinite(z)) and np.all(z>0)

@pytest.mark.parametrize("g",[{},{"scattering_angle_rad":0.},{"scattering_angle_rad":4.}])
def test_cts_rejects_invalid_geometry(g):
    f0,f,_,ions,frac,_=_case()
    with pytest.raises(ValueError):
        cts_spectral_density(f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=0.0)


def test_cts_tabulated_non_maxwellian_fast_ion_forward_model():
    f0,f,g,ions,frac,_=_case()
    velocity=np.linspace(-1.2e6,1.2e6,81)
    pdf=np.exp(-0.5*(velocity/2.5e5)**2)*(1.0+0.35*np.exp(-0.5*((velocity-5e5)/1.2e5)**2))
    spectrum=cts_spectral_density(
        f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,
        ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,fast_ion={"species_index":0,"fraction":0.08,"kind":"tabulated_1d",
                  "velocity_m_s":velocity,"probability_density_m_s_inverse":pdf},
    )
    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum>=0)


def test_cts_tabulated_fast_ion_uses_species_resolved_doppler_flow():
    f0, _, geometry, ions, fractions, _ = _case()
    frequency = np.linspace(-0.5e9, 0.5e9, 51)
    velocity = np.linspace(-2.0e6, 2.0e6, 161)
    pdf = (
        np.exp(-0.5 * (velocity / 3.0e5) ** 2)
        + 0.35 * np.exp(-0.5 * ((velocity - 4.0e5) / 1.5e5) ** 2)
    )
    common = dict(
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        fast_ion={
            "species_index": 0,
            "fraction": 0.12,
            "kind": "tabulated_1d",
            "velocity_m_s": velocity,
            "probability_density_m_s_inverse": pdf,
        },
    )
    stationary = cts_spectral_density(
        frequency, f0, geometry, ion_velocity_projection_m_s={"D+": 0.0}, **common
    )
    flowing = cts_spectral_density(
        frequency, f0, geometry, ion_velocity_projection_m_s={"D+": 2.0e5}, **common
    )

    assert np.all(np.isfinite(stationary))
    assert np.all(np.isfinite(flowing))
    assert np.all(stationary >= 0.0)
    assert np.all(flowing >= 0.0)
    # A species flow shifts the tabulated fast-ion Landau resonance as well as
    # the thermal-ion resonance; it must not be silently ignored.
    assert not np.allclose(flowing, stationary, rtol=1e-8, atol=0.0)


def test_cts_improved_genetic_search_is_deterministic_and_bounded():
    from tokamak_analysis.cts_analysis import _improved_genetic_search

    objective=lambda p: float((p[0]-0.25)**2+(p[1]+0.4)**2)
    bounds=[(-1.0,1.0),(-1.0,1.0)]
    first=_improved_genetic_search(objective,bounds,seed=11,population_size=20,generations=25)
    second=_improved_genetic_search(objective,bounds,seed=11,population_size=20,generations=25)
    np.testing.assert_allclose(first[0],second[0])
    assert first[1] < 0.05
    assert np.all(first[0]>=np.array([-1.0,-1.0]))
    assert np.all(first[0]<=np.array([1.0,1.0]))



def test_cts_ion_flow_optimizer_seed_is_optional_and_not_fixed():
    f0,f,g,ions,frac,response=_case()
    truth=(2e19,1200.,800.,0.0)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,
        electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,instrument_response=response,
        electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2],
        global_search=False,inversion_method="local_least_squares",
    )
    assert out["ion_velocity_projection_m_s"] == pytest.approx(0.0, abs=1e3)
    assert "ion_velocity_projection_m_s" in out["parameter_names"]

def test_cts_correlated_frequency_covariance_is_accepted_and_reported():
    f0,f,g,ions,frac,response=_case()
    truth=(2e19,1200.,800.,1.5e4)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    covariance=np.eye(f.size)*(0.02*np.max(y))**2
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,spectral_covariance=covariance,
        electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3],
        global_search=False,inversion_method="local_least_squares",
    )
    assert out["reduced_chi_square"] is not None
    assert out["inversion_method"]=="local_least_squares"


def test_cts_regularized_inversion_requires_explicit_vdf_regularization_target():
    f0,f,g,ions,frac,response=_case()
    truth=(2e19,1200.,800.,1.5e4)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    with pytest.raises(ValueError,match="requires regularization_strength"):
        analyze_cts_spectrum(f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
            ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,inversion_method="regularized",
            global_search=False,electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
            ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3])
    with pytest.raises(ValueError,match="requires fast_ion.kind='infer_tabulated_1d'"):
        analyze_cts_spectrum(f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
            ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,inversion_method="regularized",
            regularization_strength=0.01,global_search=False,
            electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
            ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3])


def test_cts_unknown_fast_ion_kind_is_rejected():
    f0,f,g,ions,frac,response=_case()
    with pytest.raises(ValueError,match="fast_ion.kind must be"):
        analyze_cts_spectrum(
            f,np.ones_like(f),probe_frequency_Hz=f0,scattering_geometry=g,
            ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
            instrument_response=response,fast_ion={"species_index":0,"kind":"not-a-model"},
            electron_density_initial_m3=2e19,electron_temperature_initial_eV=1200.0,
            ion_temperature_initial_eV=800.0,ion_velocity_initial_m_s=0.0,
            global_search=False,inversion_method="local_least_squares",
        )


def test_cts_response_and_external_geometry_uncertainties_are_monte_carlo_propagated():
    f0,f,g,ions,frac,response=_case()
    truth=(2e19,1200.,800.,1.5e4)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,
        electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3],
        global_search=False,inversion_method="local_least_squares",instrument_response_uncertainty=np.zeros_like(response),
        external_parameter_uncertainties={"scattering_angle_rad":1e-4},
        response_mc_samples=20,
    )
    assert out["response_external_mc_successes"] >= 12
    assert out["response_uncertainty_propagated"] is True
    assert out["external_parameter_uncertainty_propagated"] is True
    assert out["fit_covariance"].shape[0]==5


def test_cts_analysis_can_fit_fraction_of_fixed_tabulated_fast_ion_vdf():
    f0,f,g,ions,frac,response=_case()
    velocity=np.linspace(-1.2e6,1.2e6,81)
    pdf=np.exp(-0.5*(velocity/2.5e5)**2)*(1.0+0.35*np.exp(-0.5*((velocity-5e5)/1.2e5)**2))
    truth={"species_index":0,"fraction":0.08,"kind":"tabulated_1d",
           "velocity_m_s":velocity,"probability_density_m_s_inverse":pdf}
    z=cts_spectral_density(f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,
        ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=1.5e4,fast_ion=truth)
    y=2.4e4*z+3.
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,
        electron_density_initial_m3=2e19,electron_temperature_initial_eV=1200,
        ion_temperature_initial_eV=800,ion_velocity_initial_m_s=1.5e4,
        fast_ion={**truth,"fraction_initial":0.08,"fraction_bounds":(0.01,0.2)},
        global_search=False,inversion_method="local_least_squares",
    )
    assert out["fast_ion"]["fraction"]==pytest.approx(0.08,rel=0.15)
    assert out["fast_ion_vdf_provenance"].startswith("externally supplied")
    assert "fast_ion_temperature_eV" not in out["parameter_names"]


def test_cts_regularized_tabulated_vdf_inversion_reconstructs_nonnegative_normalized_shape():
    f0,f,g,ions,frac,response=_case()
    # Keep the measured frequency window inside the supplied fast-ion VDF's
    # resonant velocity support; otherwise the inverse problem is correctly
    # rejected as non-identifiable.
    f=np.linspace(-1.5e9,1.5e9,f.size)
    velocity=np.linspace(-2.0e6,2.0e6,41)
    initial_pdf=np.exp(-0.5*(velocity/2.8e5)**2)*(1.0+0.2*np.exp(-0.5*((velocity-3e5)/1.5e5)**2))
    truth={"species_index":0,"fraction":0.06,"kind":"tabulated_1d",
           "velocity_m_s":velocity,"probability_density_m_s_inverse":initial_pdf}
    z=cts_spectral_density(f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,
        ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=1.5e4,fast_ion=truth)
    y=2.4e4*z+3.
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,
        electron_density_initial_m3=2e19,electron_temperature_initial_eV=1200,
        ion_temperature_initial_eV=800,ion_velocity_initial_m_s=1.5e4,
        fast_ion={"species_index":0,"kind":"infer_tabulated_1d",
                  "velocity_m_s":velocity,"initial_probability_density_m_s_inverse":initial_pdf,
                  "fraction_initial":0.06,"fraction_bounds":(0.01,0.15),"smoothness":0.5},
        inversion_method="regularized",regularization_strength=0.01,global_search=False,
    )
    pdf=out["fast_ion_vdf_probability_density_m_s_inverse"]
    assert np.all(pdf>=0)
    assert np.trapezoid(pdf,velocity)==pytest.approx(1.0,rel=1e-6)
    assert out["fast_ion_vdf_covariance"].shape==(velocity.size,velocity.size)
    assert out["fast_ion_vdf_uncertainty_m_s_inverse"].shape==velocity.shape
    assert "fast_ion_vdf_logit_0" in out["parameter_names"]
    assert len(out["parameter_names"]) == out["fit_covariance"].shape[0]
    assert out["identifiability_status"] == "regularized_fast_ion_vdf_identified_conditional_on_unidentified_plasma_parameters"
    assert out["fast_ion_vdf_identifiability_status"] == "identified_conditional_on_unidentified_plasma_parameter_subspace"
    assert out["unidentified_optimizer_parameter_names"]
    assert out["regularization_scope"] == "fast-ion VDF curvature and supplied reference-shape regularization only; no plasma-parameter prior"


def test_cts_forward_model_requires_explicit_ion_flow_projection():
    f0,f,g,ions,frac,_=_case()
    with pytest.raises(ValueError, match="ion_velocity_projection_m_s must be supplied explicitly"):
        cts_spectral_density(
            f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,
            ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,
            electron_velocity_projection_m_s=0.0,
        )


def test_cts_requires_an_explicit_electron_flow_projection():
    f0, f, g, ions, frac, _ = _case()
    with pytest.raises(ValueError, match="electron_velocity_projection_m_s must be supplied explicitly"):
        cts_spectral_density(
            f, f0, g, electron_density_m3=2e19,
            electron_temperature_eV=1200, ion_temperature_eV=800,
            ion_species=ions, ion_fractions=frac, ion_velocity_projection_m_s=0.0,
        )
    with pytest.raises(ValueError, match="no positive contrast"):
        analyze_cts_spectrum(
            f, np.ones_like(f), probe_frequency_Hz=f0,
            scattering_geometry=g, ion_species=ions, ion_fractions=frac,
            instrument_response=np.eye(f.size), inversion_method="local_least_squares",
        )



def test_cts_forward_model_rejects_unknown_fast_ion_kind():
    f0,f,g,ions,frac,_=_case()
    with pytest.raises(ValueError,match="requires explicit fast_ion.kind"):
        cts_spectral_density(
            f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200,
            ion_temperature_eV=800,ion_species=ions,ion_fractions=frac,
            electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=0.0,
            fast_ion={"species_index":0,"fraction":0.1,"kind":"not-a-model","temperature_eV":10000},
        )


def test_full_em_cts_returns_hermitian_density_current_field_covariance():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    shifts = np.array([0.8e9, 1.0e9, 1.2e9])
    result = full_em_cts_spectral_density(
        shifts, 140e9,
        {"incident_direction": [1.0, 0.0, 0.0],
         "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0]},
        electron_density_m3=2e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3, quadrature_order=4,
    )
    covariance = result["fluctuation_covariance_density_current_E_B"]
    assert result["bulk_electron_closure_validity_status"] == "not_quantitatively_screened"
    assert result["spectral_density"].shape == shifts.shape
    assert np.all(np.isfinite(result["spectral_density"]))
    assert np.all(result["spectral_density"] >= 0.0)
    assert covariance.shape == (shifts.size, 10, 10)
    for matrix in covariance:
        np.testing.assert_allclose(matrix, matrix.conj().T, rtol=1e-8, atol=1e-20)
        assert np.min(np.linalg.eigvalsh(matrix)) >= -1e-12 * max(np.max(np.abs(matrix)), 1.0)


def test_full_em_cts_forward_accepts_inferred_electron_flow_projection_without_vector():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    result = full_em_cts_spectral_density(
        [1e9], 140e9,
        {"incident_direction": [1, 0, 0], "scattered_direction": [0, 1, 0]},
        electron_density_m3=2e19, electron_temperature_eV=1200,
        ion_temperature_eV=800,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0, 0, 2],
        electron_flow_projection_m_s=1.5e5,
        ion_flow_projection_m_s={"D+": 0.0},
        incident_polarization=[0, 0, 1], scattered_polarization=[0, 0, 1],
        harmonic_order=3, quadrature_order=4,
    )
    assert np.all(np.isfinite(result["spectral_density"]))
    assert result["spectral_density"].shape == (1,)

    shifted = full_em_cts_spectral_density(
        [1e9], 140e9,
        {"incident_direction": [1, 0, 0], "scattered_direction": [0, 1, 0]},
        electron_density_m3=2e19, electron_temperature_eV=1200,
        ion_temperature_eV=800,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0, 0, 2],
        electron_flow_projection_m_s=1.5e5,
        ion_flow_projection_m_s={"D+": 2.5e5},
        incident_polarization=[0, 0, 1], scattered_polarization=[0, 0, 1],
        harmonic_order=3, quadrature_order=4,
    )
    assert not np.allclose(
        result["spectral_density"], shifted["spectral_density"],
        rtol=1e-12, atol=0.0,
    )


def test_cts_cold_plasma_dielectric_vacuum_limit_and_hermiticity():
    from tokamak_analysis.cts_em_geometry import cold_plasma_dielectric_tensor

    epsilon = cold_plasma_dielectric_tensor(2.0e11, [0.0, 0.0, 2.0], [])
    np.testing.assert_allclose(epsilon, np.eye(3), rtol=0.0, atol=1e-14)
    species = [
        {"density_m3": 2e19, "charge_C": -1.602176634e-19, "mass_kg": 9.1093837015e-31},
        {"density_m3": 2e19, "charge_C": 1.602176634e-19, "mass_kg": 3.3435837724e-27},
    ]
    epsilon = cold_plasma_dielectric_tensor(2.0e11, [0.3, -0.4, 1.2], species)
    np.testing.assert_allclose(epsilon, epsilon.conj().T, rtol=1e-12, atol=1e-12)


def test_cts_cold_plasma_vacuum_modes_and_gaussian_beam_overlap():
    from tokamak_analysis.cts_em_geometry import (
        solve_cold_plasma_modes, gaussian_beam_overlap,
    )

    omega = 2.0 * np.pi * 140e9
    k = np.array([omega / 299792458.0, 0.0, 0.0])
    modes = solve_cold_plasma_modes(omega, k, [0.0, 0.0, 2.0], [])
    np.testing.assert_allclose(modes["dispersion_eigenvalues"][:2], 0.0, atol=1e-12)
    overlap = gaussian_beam_overlap(
        [0, 0, 0], np.eye(3), [0, 0, 0], np.eye(3)
    )
    assert overlap == pytest.approx(1.0 / (8.0 * np.pi ** 1.5), rel=1e-12)
    displaced = gaussian_beam_overlap(
        [0, 0, 0], np.eye(3), [10, 0, 0], np.eye(3)
    )
    assert displaced < overlap


def test_cts_cold_plasma_ray_trace_is_straight_in_vacuum():
    from tokamak_analysis.cts_em_geometry import trace_cold_plasma_ray

    omega = 2.0 * np.pi * 140e9
    k0 = np.array([omega / 299792458.0, 0.0, 0.0])
    result = trace_cold_plasma_ray(
        [0.0, 0.0, 0.0], k0, omega,
        equilibrium=lambda position: {
            "magnetic_field_T": [0.0, 0.0, 2.0], "species": []
        },
        mode_index=0, path_parameter_max=1e-3, sample_count=8,
    )
    assert result["position_m"].shape == (8, 3)
    assert np.all(np.isfinite(result["wavevector_rad_m"]))
    np.testing.assert_allclose(result["wavevector_rad_m"], np.broadcast_to(k0, result["wavevector_rad_m"].shape), rtol=1e-7, atol=1e-7)


def test_cts_cold_plasma_vacuum_propagating_mode_is_flux_normalized():
    from tokamak_analysis.cts_em_geometry import solve_cold_plasma_propagating_modes

    omega = 2.0 * np.pi * 140e9
    mode = solve_cold_plasma_propagating_modes(
        omega, [1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [], mode_index=0
    )
    assert mode["refractive_index"] == pytest.approx(1.0, rel=1e-12)
    assert mode["signed_longitudinal_flux_before_normalization"] > 0
    assert np.dot(mode["poynting_vector_unit_flux"], [1.0, 0.0, 0.0]) == pytest.approx(1.0, rel=1e-10)
    assert np.all(np.isfinite(mode["electric_polarization_unit_flux"]))


def test_bindslev_gamma_inverse_and_x_tensor_are_finite_and_consistent():
    from tokamak_analysis.cts_bindslev import bindslev_gamma_tensor, bindslev_x_tensor

    omega = 2.0 * np.pi * 140e9
    b = np.array([0.0, 0.0, 2.0])
    gamma = bindslev_gamma_tensor(omega, b)
    assert gamma["inverse_identity_residual"] < 1e-10
    x = bindslev_x_tensor(omega, [120.0, 0.0, 80.0], b)
    assert x["X"].shape == (3, 3, 3)
    assert np.all(np.isfinite(x["X"]))
    np.testing.assert_allclose(x["rotation_lab_from_B"].T @ x["rotation_lab_from_B"],
                               np.eye(3), atol=1e-12)


def test_bindslev_source_current_operator_and_full_cross_spectrum_contraction():
    from tokamak_analysis.cts_bindslev import (
        bindslev_source_current_operator, bindslev_correlated_transfer_spectrum,
    )
    from tokamak_analysis.cts_em_geometry import cold_plasma_dielectric_tensor

    omega_i = 2.0 * np.pi * 140e9
    omega_s = 2.0 * np.pi * 141e9
    b = np.array([0.0, 0.0, 2.0])
    ne = 2e19
    species = [{"density_m3": ne, "charge_C": -1.602176634e-19,
                "mass_kg": 9.1093837015e-31}]
    chi_i = cold_plasma_dielectric_tensor(omega_i, b, species) - np.eye(3)
    chi_s = cold_plasma_dielectric_tensor(omega_s, b, species) - np.eye(3)
    ei = np.array([0.0, 0.0, 1.0], dtype=complex)
    source = bindslev_source_current_operator(
        omega_incident_rad_s=omega_i, omega_scattered_rad_s=omega_s,
        wavevector_incident_rad_m=[omega_i/299792458.0, 0.0, 0.0],
        wavevector_scattered_rad_m=[0.0, omega_s/299792458.0, 0.0],
        incident_electric_field=ei, incident_susceptibility=chi_i,
        scattered_susceptibility=chi_s, magnetic_field_T=b,
        electron_density_m3=ne,
    )
    operator = source["source_current_operator"]
    assert operator.shape == (3, 10)
    assert np.all(np.isfinite(operator))
    seed = np.arange(1, 11, dtype=float).astype(complex)
    covariance = np.outer(seed, seed.conj())
    result = bindslev_correlated_transfer_spectrum(
        covariance, operator, np.array([0.0, 0.0, 1.0])
    )
    assert result["received_source_current_spectral_power"] >= 0
    assert result["includes_all_cross_correlations"] is True
    assert set(result["transfer_contributions"]) == {
        "density", "particle_flux", "electric_field", "magnetic_field"
    }
    with pytest.raises(ValueError, match="positive semidefinite"):
        bindslev_correlated_transfer_spectrum(
            np.diag([1.0] * 9 + [-1e-3]), operator, np.array([0.0, 0.0, 1.0])
        )
    with pytest.raises(ValueError, match="receiver_polarization must be non-zero"):
        bindslev_correlated_transfer_spectrum(
            covariance, operator, np.zeros(3)
        )


def test_full_em_cts_exposes_bindslev_three_wave_coupling():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    result = full_em_cts_spectral_density(
        [0.8e9, 1.0e9, 1.2e9], 140e9,
        {"incident_direction": [1.0, 0.0, 0.0],
         "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0]},
        electron_density_m3=2e19, electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3, quadrature_order=4,
    )
    assert result["bindslev_source_current_operator"].shape == (3, 3, 10)
    assert result["bindslev_X_tensor"].shape == (3, 3, 3, 3)
    assert result["bindslev_Gamma_inverse_tensor"].shape == (3, 3, 3, 3, 3)
    assert result["bindslev_dielectric_form_factors"].shape == (3, 10, 10)
    assert len(result["bindslev_coupling_coefficients"]) == 3
    assert "Gamma^{-1}" in result["three_wave_coupling"]
    assert np.all(np.isfinite(result["spectral_density"]))


def test_relativistic_anisotropic_gyrotropic_fast_ion_response_and_shot_noise():
    from tokamak_analysis.cts_relativistic import relativistic_gyrotropic_species_response

    result = relativistic_gyrotropic_species_response(
        2*np.pi*1.0e8, [12.0, 0.0, 18.0], [0.0, 0.0, 2.0],
        density_m3=1.0e16, mass_kg=2.014*1.66053906660e-27,
        charge_C=1.602176634e-19,
        distribution={"kind":"relativistic_bigaussian",
                      "temperature_perpendicular_eV":8.0e5,
                      "temperature_parallel_eV":2.0e5},
        quadrature_order=4, gyrophase_points=16,
        resonance_width_rad_s=2*np.pi*1e5,
    )
    sigma=result["conductivity_S_m"]
    noise=result["bare_current_spectral_covariance"]
    assert sigma.shape==(3,3) and np.all(np.isfinite(sigma))
    assert noise.shape==(3,3) and np.all(np.isfinite(noise))
    np.testing.assert_allclose(noise,noise.conj().T,rtol=1e-10,atol=1e-30)
    assert np.min(np.linalg.eigvalsh(noise)) >= -1e-10*max(np.max(np.abs(noise)),1e-300)
    assert result["relativistic_kinematics"] is True
    assert result["anisotropy"].startswith("p_perpendicular")
    assert result["velocity_max_fraction_c"] > 0


def test_full_em_cts_accepts_relativistic_anisotropic_fast_ion_population():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    result=full_em_cts_spectral_density(
        [0.8e9,1.0e9],140e9,
        {"incident_direction":[1.0,0.0,0.0],
         "scattered_direction":[np.cos(1.8),np.sin(1.8),0.0]},
        electron_density_m3=2e19,electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=[{"name":"D+","charge_state":1,"mass_amu":2.014}],
        ion_fractions=[1.0],magnetic_field_T=[0.0,0.0,2.0],
        electron_flow_velocity_m_s=[0.0,0.0,0.0],
        ion_flow_velocity_m_s={"D+":[0.0,0.0,0.0]},
        incident_polarization=[0.0,0.0,1.0],
        scattered_polarization=[0.0,0.0,1.0],
        harmonic_order=3,quadrature_order=4,
        fast_ion_populations=[{
            "name":"D_fast","charge_state":1,"mass_amu":2.014,
            "density_m3":1e16,
            "distribution":{"kind":"relativistic_bigaussian",
                "temperature_perpendicular_eV":8e5,
                "temperature_parallel_eV":2e5}
        }],
    )
    assert len(result["fast_ion_populations"])==1
    assert len(result["fast_ion_kinetic_diagnostics"])==2
    assert result["fast_ion_kinetic_diagnostics"][0][0]["relativistic_kinematics"] is True
    assert result["spectral_density"].shape==(2,)
    assert np.all(np.isfinite(result["spectral_density"]))


def test_bindslev_dielectric_form_factors_are_hermitian_and_flux_normalized():
    from tokamak_analysis.cts_bindslev import (
        bindslev_source_current_operator, bindslev_dielectric_form_factors,
    )
    from tokamak_analysis.cts_em_geometry import cold_plasma_dielectric_tensor

    wi=2*np.pi*140e9; ws=2*np.pi*141e9; b=np.array([0.0,0.0,2.0]); ne=2e19
    ions=[{"density_m3":ne,"charge_C":-1.602176634e-19,"mass_kg":9.1093837015e-31}]
    chi_i=cold_plasma_dielectric_tensor(wi,b,ions)-np.eye(3)
    chi_s=cold_plasma_dielectric_tensor(ws,b,ions)-np.eye(3)
    ki=np.array([wi/299792458.0,0.0,0.0])
    ks=np.array([0.0,ws/299792458.0,0.0])
    ei=np.array([0.0,0.0,1.0],complex)
    es=np.array([0.0,0.0,1.0],complex)
    op=bindslev_source_current_operator(
        omega_incident_rad_s=wi,omega_scattered_rad_s=ws,
        wavevector_incident_rad_m=ki,wavevector_scattered_rad_m=ks,
        incident_electric_field=ei,incident_susceptibility=chi_i,
        scattered_susceptibility=chi_s,magnetic_field_T=b,electron_density_m3=ne,
    )["dielectric_coupling_operator"]
    result=bindslev_dielectric_form_factors(op,ei,es,ki,ks,wi,ws,ne)
    G=result["G_alpha_beta"]
    assert G.shape==(10,10)
    np.testing.assert_allclose(G,G.conj().T,rtol=1e-10,atol=1e-20)
    assert result["normalized_incident_flux_S_i"]>0
    assert result["normalized_scattered_flux_S_s"]>0


def test_full_em_species_resolved_ion_temperature_inputs():
    from tokamak_analysis.cts_full_em import _species_list

    species = _species_list(
        2.0e19,
        [
            {"name": "D+", "charge_state": 1, "mass_amu": 2.014},
            {"name": "C6+", "charge_state": 6, "mass_amu": 12.0},
        ],
        [0.7, 0.3], 1200.0,
        {"D+": 400.0, "C6+": 900.0},
        [0.0, 0.0, 0.0],
        {"D+": [0.0, 0.0, 0.0], "C6+": [0.0, 0.0, 0.0]},
    )
    assert species[1]["temperature"] == pytest.approx(400.0)
    assert species[2]["temperature"] == pytest.approx(900.0)
    assert species[1]["density"] == pytest.approx(0.7*2.0e19)
    assert species[2]["density"] == pytest.approx(0.3*2.0e19/6.0)
    with pytest.raises(ValueError, match="exactly the ion species names"):
        _species_list(
            2.0e19,
            [{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
            [1.0], 1200.0, {"T+": 400.0},
            [0.0, 0.0, 0.0], {"D+": [0.0, 0.0, 0.0]},
        )


def test_relativistic_gyrotropic_three_wave_vertex_is_finite():
    from tokamak_analysis.cts_relativistic import relativistic_gyrotropic_three_wave_vertex

    wi = 2*np.pi*140e9
    wf = 2*np.pi*1.0e8
    result = relativistic_gyrotropic_three_wave_vertex(
        wi, [wi/299792458.0, 0.0, 0.0], [0.0, 0.0, 1.0],
        wf, [0.0, 12.0, 18.0], [0.0, 0.0, 2.0],
        density_m3=1.0e14, mass_kg=2.014*1.66053906660e-27,
        charge_C=1.602176634e-19,
        distribution={"kind": "relativistic_bigaussian",
                      "temperature_perpendicular_eV": 2.0e5,
                      "temperature_parallel_eV": 1.0e5},
        quadrature_order=4, gyrophase_points=16,
        resonance_width_rad_s=2*np.pi*1.0e6,
    )
    vertex = result["current_vertex_A_m2_per_V_m"]
    assert vertex.shape == (3, 3)
    assert np.all(np.isfinite(vertex))
    assert result["relativistic_kinematics"] is True
    assert result["second_order_vlasov"] is True


def test_frequency_resolved_cts_ray_and_gaussian_overlap_geometry(monkeypatch):
    import tokamak_analysis.cts_em_geometry as geometry

    def fake_trace(position, wavevector, omega, **kwargs):
        base = np.asarray(position, dtype=float)
        k = np.asarray(wavevector, dtype=float)
        return {
            "position_m": np.vstack((base, base + np.array([0.5, 0.0, 0.0]), base + np.array([1.0, 0.0, 0.0]))),
            "wavevector_rad_m": np.vstack((k, k, k)),
        }

    monkeypatch.setattr(geometry, "trace_cold_plasma_ray", fake_trace)
    equilibrium = lambda x: {"magnetic_field_T": np.array([0.0, 0.0, 2.0]), "species": []}
    cov = np.eye(3)*1.0e-4
    shifts = np.array([0.8e9, 1.0e9])
    result = geometry.trace_cts_frequency_resolved_beams(
        shifts, 140e9,
        incident_ray={"initial_position_m": [0.0, 0.0, 0.0],
                      "initial_wavevector_rad_m": [1.0, 0.0, 0.0]},
        receiver_rays=[
            {"initial_position_m": [0.0, 0.0, 0.0],
             "initial_wavevector_rad_m": [0.0, 1.0, 0.0]},
            {"initial_position_m": [0.0, 0.0, 0.0],
             "initial_wavevector_rad_m": [0.0, 1.0, 0.0]},
        ],
        equilibrium=equilibrium,
        mode_index=0,
        incident_beam_covariance_m2=cov,
        receiver_beam_covariances_m2=cov,
    )
    assert len(result["frequency_resolved_geometry"]) == 2
    assert all(len(item["scattering_samples"]) == 3 for item in result["frequency_resolved_geometry"])
    for item in result["frequency_resolved_geometry"]:
        assert sum(sample["sample_weight"] for sample in item["scattering_samples"]) == pytest.approx(1.0)
    np.testing.assert_allclose(result["relative_beam_overlap"], [1.0, 1.0])
    np.testing.assert_allclose(
        result["frequency_resolved_geometry"][0]["magnetic_field_T"], [0.0, 0.0, 2.0]
    )


def test_full_em_cts_relativistic_non_maxwellian_electron_uses_kinetic_vertex():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    result = full_em_cts_spectral_density(
        [0.8e9, 1.0e9], 140e9,
        {"incident_direction": [1.0, 0.0, 0.0],
         "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0]},
        electron_density_m3=2e19, electron_temperature_eV=1200.0,
        ion_temperature_eV={"D+": 800.0},
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3, quadrature_order=4,
        electron_distribution={
            "kind": "relativistic_maxwell_juttner",
        },
    )
    assert result["relativistic_fast_ion_three_wave_vertex_used"] is False
    assert result["relativistic_kinetic_three_wave_vertex_used"] is True
    assert len(result["relativistic_three_wave_vertex_diagnostics"]) == 2
    assert result["relativistic_three_wave_vertex_diagnostics"][0][0]["population_role"] == "relativistic Maxwell-Juttner electron"
    assert result["nonthermal_electron_distribution"]["kind"] == "relativistic_maxwell_juttner"
    assert result["nonthermal_electron_distribution"]["temperature_eV"] == pytest.approx(1200.0)
    assert "non-Maxwellian electron" in result["model"]
    assert np.all(np.isfinite(result["spectral_density"]))


def test_full_em_cts_consumes_frequency_resolved_ray_and_overlap_geometry():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    shifts = np.array([0.8e9, 1.0e9])
    geometry = {
        "frequency_resolved_geometry": [
            {"incident_direction": [1.0, 0.0, 0.0],
             "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
             "magnetic_field_T": [0.0, 0.0, 2.0],
             "beam_overlap_relative": 0.25, "scattering_location_m": [0.0, 0.0, 0.0]},
            {"incident_direction": [1.0, 0.0, 0.0],
             "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
             "magnetic_field_T": [0.0, 0.0, 2.0],
             "beam_overlap_relative": 1.0, "scattering_location_m": [0.0, 0.0, 0.0]},
        ]
    }
    result = full_em_cts_spectral_density(
        shifts, 140e9, geometry,
        electron_density_m3=2e19, electron_temperature_eV=1200.0,
        ion_temperature_eV={"D+": 800.0},
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3, quadrature_order=4,
    )
    assert result["ray_tracing_geometry_used"] is True
    np.testing.assert_allclose(result["relative_gaussian_beam_overlap"], [0.25, 1.0])
    assert result["scattering_locations_m"].shape == (2, 3)
    assert np.all(np.isfinite(result["spectral_density"]))


def test_relativistic_maxwell_juttner_momentum_grid_is_normalized():
    from tokamak_analysis.cts_relativistic import _momentum_grid, ME

    pperp, ppar, f0, dfperp, dfpar, weights = _momentum_grid(
        {"kind": "relativistic_maxwell_juttner", "temperature_eV": 2.0e5},
        ME, 16,
    )
    assert pperp.shape == ppar.shape == f0.shape == weights.shape
    assert np.all(np.isfinite(dfperp)) and np.all(np.isfinite(dfpar))
    assert np.all(f0 >= 0)
    assert np.sum(weights*f0) == pytest.approx(1.0, rel=1e-10)


def test_full_em_cts_integrates_scattering_volume_samples():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    local_samples = [
        {"incident_direction": [1.0, 0.0, 0.0],
         "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
         "magnetic_field_T": [0.0, 0.0, 2.0],
         "scattering_location_m": [0.0, 0.0, 0.0],
         "sample_weight": 0.25, "beam_overlap_relative": 1.0},
        {"incident_direction": [1.0, 0.0, 0.0],
         "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
         "magnetic_field_T": [0.0, 0.0, 2.1],
         "scattering_location_m": [0.01, 0.0, 0.0],
         "sample_weight": 0.75, "beam_overlap_relative": 1.0},
    ]
    result = full_em_cts_spectral_density(
        [0.9e9], 140e9,
        {"frequency_shift_Hz": [0.9e9],
         "frequency_resolved_geometry": [{
             "incident_direction": [1.0, 0.0, 0.0],
             "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
             "magnetic_field_T": [0.0, 0.0, 2.075],
             "scattering_location_m": [0.0075, 0.0, 0.0],
             "beam_overlap_relative": 0.5,
             "scattering_samples": local_samples,
         }]},
        electron_density_m3=2e19, electron_temperature_eV=1200.0,
        ion_temperature_eV={"D+": 800.0},
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3, quadrature_order=4,
    )
    assert result["scattering_volume_integration_used"] is True
    np.testing.assert_array_equal(result["scattering_volume_sample_count"], [2])
    np.testing.assert_allclose(result["relative_gaussian_beam_overlap"], [0.5])
    np.testing.assert_allclose(result["scattering_locations_m"], [[0.0075, 0.0, 0.0]])
    assert result["spectral_density"].shape == (1,)
    assert np.all(np.isfinite(result["spectral_density"]))


def test_frequency_resolved_cts_ray_helper_has_no_implicit_propagation_branch():
    from inspect import signature
    from tokamak_analysis.cts_em_geometry import trace_cts_frequency_resolved_beams

    assert signature(trace_cts_frequency_resolved_beams).parameters["mode_index"].default is None


def test_full_em_bindslev_closure_enforces_researcher_supplied_theta_limit():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    with pytest.raises(ValueError, match="exceeds the researcher-supplied"):
        full_em_cts_spectral_density(
            [0.1e9, 0.2e9], 140e9, {},
            electron_density_m3=2e19, electron_temperature_eV=1200.0,
            ion_temperature_eV=800.0,
            ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
            ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
            electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
            ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
            incident_polarization=[0.0, 0.0, 1.0],
            scattered_polarization=[0.0, 0.0, 1.0],
            bindslev_validity_theta_e_limit=0.001,
        )


def test_cts_full_em_dispatcher_maps_public_spectrum_keyword(monkeypatch):
    from tokamak_analysis import cts_analysis

    captured = {}

    def fake_full_em(**kwargs):
        captured.update(kwargs)
        return {"received": True}

    monkeypatch.setattr(cts_analysis, "analyze_full_em_cts_spectrum", fake_full_em)
    result = cts_analysis.analyze_cts_spectrum_model(
        model="full_electromagnetic",
        frequency_shift_Hz=np.array([-1.0, 1.0]),
        spectrum=np.array([2.0, 3.0]),
    )
    assert result == {"received": True}
    assert "spectrum" not in captured
    np.testing.assert_array_equal(captured["measured_spectrum"], [2.0, 3.0])


def test_cts_full_em_dispatcher_rejects_duplicate_spectrum_keywords(monkeypatch):
    from tokamak_analysis import cts_analysis

    monkeypatch.setattr(
        cts_analysis, "analyze_full_em_cts_spectrum",
        lambda **kwargs: kwargs,
    )
    with pytest.raises(ValueError, match="Supply the calibrated CTS spectrum once"):
        cts_analysis.analyze_cts_spectrum_model(
            model="full_electromagnetic",
            spectrum=[1.0, 2.0],
            measured_spectrum=[1.0, 2.0],
        )



@pytest.mark.parametrize(
    "argument,bad_value",
    [
        ("frequency_shift_Hz", [True] * 8),
        ("measured_spectrum", ["1.0"] * 8),
        ("instrument_response", np.eye(8, dtype=bool)),
        ("signal_uncertainty", [True] * 8),
        ("spectral_covariance", np.eye(8, dtype=bool)),
    ],
)
def test_full_em_cts_rejects_non_real_numeric_measurement_and_response_inputs(argument, bad_value):
    from tokamak_analysis.cts_full_em import analyze_full_em_cts_spectrum

    frequency = np.linspace(1.0e8, 2.0e8, 8)
    spectrum = np.ones(8, dtype=float)
    response = np.eye(8, dtype=float)
    uncertainty = np.ones(8, dtype=float)
    covariance = None
    kwargs = {
        "probe_frequency_Hz": 140.0e9,
        "scattering_geometry": {},
        "electron_density_initial_m3": 2.0e19,
        "electron_temperature_initial_eV": 1000.0,
        "ion_temperature_initial_eV": 500.0,
        "ion_species": [{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        "ion_fractions": [1.0],
        "magnetic_field_T": [0.0, 0.0, 2.0],
        "electron_flow_projection_initial_m_s": 0.0,
        "ion_flow_projection_initial_m_s": {"D+": 0.0},
        "incident_polarization": [0.0, 0.0, 1.0],
        "scattered_polarization": [0.0, 0.0, 1.0],
        "instrument_response": response,
        "signal_uncertainty": uncertainty,
        "spectral_covariance": covariance,
    }
    if argument == "frequency_shift_Hz":
        frequency = bad_value
    elif argument == "measured_spectrum":
        spectrum = bad_value
    elif argument == "instrument_response":
        kwargs["instrument_response"] = bad_value
    elif argument == "signal_uncertainty":
        kwargs["signal_uncertainty"] = bad_value
    elif argument == "spectral_covariance":
        kwargs["signal_uncertainty"] = None
        kwargs["spectral_covariance"] = bad_value
    with pytest.raises(ValueError, match="real numeric"):
        analyze_full_em_cts_spectrum(frequency, spectrum, **kwargs)





@pytest.mark.parametrize("use_uncertainty", [True, False])
def test_full_em_cts_fits_electron_flow_projection_from_spectrum_without_vector(monkeypatch, use_uncertainty):
    import tokamak_analysis.cts_full_em as full_em

    frequency = np.linspace(-1.0, 1.0, 41) * 1.0e8
    x = np.linspace(-1.0, 1.0, frequency.size)
    truth = {
        "electron_density_m3": 2.2e19,
        "electron_temperature_eV": 1200.0,
        "ion_temperature_eV": 700.0,
        "electron_flow_projection_m_s": 2.2e5,
        "ion_flow_projection_m_s": 1.6e5,
    }

    def synthetic_forward(*args, **kwargs):
        assert "electron_flow_velocity_m_s" not in kwargs
        assert "ion_flow_velocity_m_s" not in kwargs
        flow = kwargs["electron_flow_projection_m_s"]
        ion_flow = kwargs["ion_flow_projection_m_s"]["D+"]
        ion_temperature = kwargs["ion_temperature_eV"]["D+"]
        spectrum = (
            1.0
            + 0.13 * np.log(kwargs["electron_density_m3"] / 2.0e19) * x
            + 0.11 * np.log(kwargs["electron_temperature_eV"] / 1000.0) * x**2
            + 0.09 * np.log(ion_temperature / 500.0) * x**3
            + 0.17 * (flow / 1.0e6) * x**4
            + 0.14 * (ion_flow / 1.0e6) * x**5
        )
        return {"spectral_density": spectrum}

    monkeypatch.setattr(full_em, "full_em_cts_spectral_density", synthetic_forward)
    synthetic = synthetic_forward(
        frequency, 140.0e9, {},
        electron_density_m3=truth["electron_density_m3"],
        electron_temperature_eV=truth["electron_temperature_eV"],
        ion_temperature_eV={"D+": truth["ion_temperature_eV"]},
        electron_flow_projection_m_s=truth["electron_flow_projection_m_s"],
        ion_flow_projection_m_s={"D+": truth["ion_flow_projection_m_s"]},
    )["spectral_density"]
    measured = 2.4 * synthetic + 0.7

    uncertainty_kwargs = (
        {"signal_uncertainty": np.full(frequency.size, 0.01)}
        if use_uncertainty else {}
    )
    result = full_em.analyze_full_em_cts_spectrum(
        frequency, measured,
        probe_frequency_Hz=140.0e9,
        scattering_geometry={},
        electron_density_initial_m3=2.0e19,
        electron_temperature_initial_eV=1000.0,
        ion_temperature_initial_eV=500.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        magnetic_field_T=[0.0, 0.0, 2.0],

        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        instrument_response=np.eye(frequency.size),
        instrument_response_uncertainty=np.zeros((frequency.size, frequency.size)),
        response_mc_samples=20,
        **uncertainty_kwargs,
        parameter_bounds={
            "electron_flow_projection_m_s": [1.0e5, 8.0e5],
            "ion_flow_projection_m_s:D+": [1.0e5, 8.0e5],
        },
    )
    assert result["electron_flow_projection_m_s"] == pytest.approx(
        truth["electron_flow_projection_m_s"], rel=2e-3
    )
    assert result["electron_flow_projection_is_fitted"] is True
    assert result["electron_flow_projection_uncertainty_m_s"] >= 0.0
    assert result["spectral_uncertainty_supplied"] is use_uncertainty
    if use_uncertainty:
        assert result["spectral_weighting_status"] == "diagonal_pointwise_measurement_uncertainty_weighted"
        assert result["reduced_chi_square"] is not None
    else:
        assert result["spectral_weighting_status"] == "unweighted_least_squares_no_measurement_uncertainty_supplied"
        assert result["parameter_covariance_interpretation"] == "residual_variance_scaled_local_covariance_not_measurement_noise_calibrated"
        assert result["reduced_chi_square"] is None
    assert "electron_flow_projection_m_s" in result["parameter_names"]
    assert result["ion_flow_projection_m_s_by_species"]["D+"] == pytest.approx(
        truth["ion_flow_projection_m_s"], rel=2e-3
    )
    assert result["ion_flow_projection_is_fitted"] is True
    assert result["ion_flow_projection_uncertainty_m_s_by_species"]["D+"] >= 0.0
    assert result["instrument_response_uncertainty_supplied"] is True
    assert result["instrument_response_uncertainty_propagated"] is True
    assert result["instrument_response_mc_successes"] >= 12
    assert result["conditional_fit_covariance"].shape == result["fit_covariance"].shape
    assert "instrument_response" in result["external_uncertainty_covariance_components"]
    np.testing.assert_allclose(
        result["fit_covariance"],
        result["conditional_fit_covariance"] + result["instrument_response_parameter_covariance"],
        rtol=1e-10, atol=1e-12,
    )

def test_full_em_cts_propagates_joint_local_field_geometry_and_polarization_covariance(monkeypatch):
    import tokamak_analysis.cts_full_em as full_em

    frequency = np.linspace(-1.0, 1.0, 41) * 1.0e8
    x = np.linspace(-1.0, 1.0, frequency.size)

    def synthetic_forward(*args, **kwargs):
        field = np.asarray(kwargs["magnetic_field_T"], dtype=float)
        geometry = kwargs["scattering_geometry"]
        incident_pol = np.asarray(kwargs["incident_polarization"], dtype=complex)
        spectrum = (
            1.0
            + 0.13 * np.log(kwargs["electron_density_m3"] / 2.0e19) * x
            + 0.11 * np.log(kwargs["electron_temperature_eV"] / 1000.0) * x**2
            + 0.09 * np.log(kwargs["ion_temperature_eV"]["D+"] / 500.0) * x**3
            + 0.17 * (kwargs["electron_flow_projection_m_s"] / 1.0e6) * x**4
            + 0.14 * (kwargs["ion_flow_projection_m_s"]["D+"] / 1.0e6) * x**5
            + 0.04 * (field[2] - 2.0) * x**2
            + 0.03 * (geometry["incident_direction"][1]) * x**3
            + 0.02 * (incident_pol[1].real) * x**4
            + 0.14 * (kwargs["ion_species"][0]["mass_amu"] - 2.014) * x**2
            + 0.08 * (kwargs["ion_species"][0]["charge_state"] - 1.0) * x**3
        )
        return {"spectral_density": spectrum}

    monkeypatch.setattr(full_em, "full_em_cts_spectral_density", synthetic_forward)
    geometry = {
        "incident_direction": [1.0, 0.0, 0.0],
        "scattered_direction": [np.cos(1.8), np.sin(1.8), 0.0],
    }
    truth = {
        "electron_density_m3": 2.2e19,
        "electron_temperature_eV": 1200.0,
        "ion_temperature_eV": 700.0,
        "electron_flow_projection_m_s": 2.2e5,
        "ion_flow_projection_m_s": 1.6e5,
    }
    synthetic = synthetic_forward(
        frequency, 140.0e9, geometry,
        electron_density_m3=truth["electron_density_m3"],
        electron_temperature_eV=truth["electron_temperature_eV"],
        ion_temperature_eV={"D+": truth["ion_temperature_eV"]},
        electron_flow_projection_m_s=truth["electron_flow_projection_m_s"],
        ion_flow_projection_m_s={"D+": truth["ion_flow_projection_m_s"]},
        magnetic_field_T=[0.0, 0.0, 2.0],
        incident_polarization=[0.0, 0.0, 1.0],
    )["spectral_density"]
    scales = np.array([1.0e-4, 1.0e-6, 1.0e-6, 1.0e-3, 1.0e-3])
    covariance = np.diag(scales**2)
    covariance[0, 3] = covariance[3, 0] = 0.25 * scales[0] * scales[3]
    result = full_em.analyze_full_em_cts_spectrum(
        frequency, 2.4 * synthetic + 0.7,
        probe_frequency_Hz=140.0e9,
        scattering_geometry=geometry,
        electron_density_initial_m3=2.0e19,
        electron_temperature_initial_eV=1000.0,
        ion_temperature_initial_eV=500.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        magnetic_field_T=[0.0, 0.0, 2.0],
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        instrument_response=np.eye(frequency.size),
        external_input_covariance=covariance,
        external_input_parameter_order=[
            "magnetic_field_T_z", "incident_direction_y",
            "incident_polarization_real_y",
            "ion_mass_amu_0", "ion_charge_state_0",
        ],
        external_input_mc_samples=20,
        external_input_mc_seed=17,
        numerical_convergence=False,
        parameter_bounds={
            "electron_flow_projection_m_s": [1.0e5, 8.0e5],
            "ion_flow_projection_m_s:D+": [1.0e5, 8.0e5],
        },
    )
    assert result["external_input_covariance_supplied"] is True
    assert result["external_input_covariance_propagated"] is True
    assert result["external_input_covariance_order"] == [
        "magnetic_field_T_z", "incident_direction_y",
        "incident_polarization_real_y",
        "ion_mass_amu_0", "ion_charge_state_0",
    ]
    assert result["external_input_mc_successes"] >= 12
    assert "magnetic_field_T" in result["external_inputs_with_supplied_covariance"]
    assert "scattering_geometry" in result["external_inputs_with_supplied_covariance"]
    assert "incident_polarization" in result["external_inputs_with_supplied_covariance"]
    assert "ion_species" in result["external_inputs_with_supplied_covariance"]
    assert "ion_fractions" in result["external_inputs_fixed"]
    component = result["external_uncertainty_covariance_components"]["local_external_inputs"]
    assert component.shape == result["conditional_fit_covariance"].shape
    assert np.any(np.diag(component) > 0.0)
    np.testing.assert_allclose(
        result["fit_covariance"],
        result["conditional_fit_covariance"] + component,
        rtol=1e-10, atol=1e-12,
    )


def test_full_em_cts_local_external_covariance_rejects_ray_geometry_and_partial_contract():
    from tokamak_analysis.cts_full_em import analyze_full_em_cts_spectrum

    frequency = np.linspace(-1.0e8, 1.0e8, 8)
    common = dict(
        probe_frequency_Hz=140.0e9,
        electron_density_initial_m3=2.0e19,
        electron_temperature_initial_eV=1000.0,
        ion_temperature_initial_eV=500.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        magnetic_field_T=[0.0, 0.0, 2.0],
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        instrument_response=np.eye(frequency.size),
        external_input_covariance=np.eye(1) * 1.0e-6,
        external_input_parameter_order=["magnetic_field_T_z"],
        external_input_mc_samples=20,
        numerical_convergence=False,
    )
    with pytest.raises(ValueError, match="must be supplied together"):
        analyze_full_em_cts_spectrum(
            frequency, np.ones(frequency.size),
            scattering_geometry={"incident_direction": [1, 0, 0],
                                 "scattered_direction": [0, 1, 0]},
            **{key: value for key, value in common.items()
               if key != "external_input_parameter_order"},
        )
    with pytest.raises(ValueError, match="frequency-resolved ray/equilibrium covariance"):
        analyze_full_em_cts_spectrum(
            frequency, np.ones(frequency.size),
            scattering_geometry={"frequency_resolved_geometry": [{}]},
            **common,
        )


def test_electrostatic_cts_response_conserves_area_on_nonuniform_frequency_bins():
    from tokamak_analysis.cts_analysis import _convolve

    frequency = np.array([-5.0, -3.0, 0.0, 4.0, 9.0, 15.0, 22.0, 30.0])
    edges = np.empty(frequency.size+1)
    edges[1:-1] = 0.5*(frequency[:-1]+frequency[1:])
    edges[0] = frequency[0]-0.5*(frequency[1]-frequency[0])
    edges[-1] = frequency[-1]+0.5*(frequency[-1]-frequency[-2])
    widths = np.diff(edges)
    spectrum = np.array([0.1, 0.4, 1.0, 1.8, 1.4, 0.7, 0.3, 0.1])
    response = 0.85*np.eye(frequency.size) + 0.15*np.roll(np.eye(frequency.size), 1, axis=0)
    convolved = _convolve(response, spectrum, frequency)
    assert np.sum(convolved*widths) == pytest.approx(np.sum(spectrum*widths), rel=1e-12)


def test_full_em_cts_response_conserves_area_on_nonuniform_frequency_bins():
    from tokamak_analysis.cts_full_em import _apply_frequency_response

    frequency = np.array([-5.0, -3.0, 0.0, 4.0, 9.0, 15.0, 22.0, 30.0])
    edges = np.empty(frequency.size+1)
    edges[1:-1] = 0.5*(frequency[:-1]+frequency[1:])
    edges[0] = frequency[0]-0.5*(frequency[1]-frequency[0])
    edges[-1] = frequency[-1]+0.5*(frequency[-1]-frequency[-2])
    widths = np.diff(edges)
    spectrum = np.array([0.1, 0.4, 1.0, 1.8, 1.4, 0.7, 0.3, 0.1])
    response = 0.85*np.eye(frequency.size) + 0.15*np.roll(np.eye(frequency.size), 1, axis=0)
    convolved = _apply_frequency_response(response, spectrum, frequency)
    assert np.sum(convolved*widths) == pytest.approx(np.sum(spectrum*widths), rel=1e-12)


def test_cts_registry_declares_required_branch_specific_inputs():
    from tokamak_analysis.analysis_registry import ANALYSES

    cts = next(item for item in ANALYSES if "collective" in item["name"].lower() and "thomson" in item["name"].lower())
    specs = {item["name"]: item for item in cts["execution_contract"]["input_specs"]}

    # Density and temperature starts are optional because the calibrated
    # spectrum now supplies automatic numerical optimizer seeds.
    for name in (
        "electron_density_initial_m3",
        "electron_temperature_initial_eV",
        "ion_temperature_initial_eV",
    ):
        assert specs[name]["required"] is False
        assert "automatic numerical starting estimate" in specs[name]["description"]

    assert specs["electron_velocity_projection_m_s"]["required"] is False
    assert "optional optimizer initial seed" in specs["electron_velocity_projection_m_s"]["description"]
    assert "fitted freely from the measured CTS spectrum" in specs["electron_velocity_projection_m_s"]["description"]
    assert specs["ion_velocity_initial_m_s"]["required"] is False
    assert "required_when_model" not in specs["ion_velocity_initial_m_s"]
    assert "optional numerical optimizer seed" in specs["ion_velocity_initial_m_s"]["description"]

    assert specs["external_parameter_covariance"]["required"] is False
    assert "positive-semidefinite" in specs["external_parameter_covariance"]["description"]
    assert specs["external_parameter_order"]["required"] is False
    assert "Required when external_parameter_covariance is supplied" in specs["external_parameter_order"]["description"]

    assert specs["electron_flow_projection_initial_m_s"]["required"] is False
    assert "fitted from the measured CTS spectrum" in specs["electron_flow_projection_initial_m_s"]["description"]
    assert "electron_flow_velocity_m_s" not in specs

    # Full-EM inputs are branch-conditional because the electrostatic model
    # does not consume them.
    for name in (
        "magnetic_field_T",
        "ion_flow_projection_initial_m_s",
        "incident_polarization",
        "scattered_polarization",
    ):
        assert specs[name]["required"] is False
        assert "full_electromagnetic" in specs[name].get("description", "")
    assert specs["ion_flow_projection_initial_m_s"]["required"] is False
    assert "fitted from the measured spectrum" in specs["ion_flow_projection_initial_m_s"]["description"]
    assert "ion_flow_velocity_m_s" not in specs
    # Relativistic gyrotropic electron distributions are forward-model-only;
    # the current measured-spectrum inversion rejects this keyword explicitly.
    assert "electron_distribution" not in specs
    full_em_inputs = cts["execution_contract"]["workflow_modes"][1]["inputs"]
    assert not any("electron_distribution" in item for item in full_em_inputs)


def test_cts_formula_contract_is_calibrated_measurement_to_physics():
    import json
    from pathlib import Path

    registry = json.loads(
        (Path(__file__).resolve().parents[1] / "tis" / "data" / "FORMULA_REGISTRY.json").read_text()
    )
    cts = next(item for item in registry if item["name"] == "Microwave collective Thomson spectral density")
    assert cts["raw_data_to_physics"] is False
    assert cts["calibrated_measurements_to_physics"] is True


def test_cts_full_external_parameter_covariance_propagates_correlations():
    f0,f,g,ions,frac,response=_case()
    truth=(2e19,1200.,800.,1.5e4)
    z=cts_spectral_density(f,f0,g,electron_density_m3=truth[0],electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],ion_species=ions,ion_fractions=frac,
        electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=truth[3])
    y=2.4e4*z+3.
    sig_f=1.0e6
    sig_angle=1.0e-4
    covariance=np.array([[sig_f**2,0.6*sig_f*sig_angle],
                         [0.6*sig_f*sig_angle,sig_angle**2]])
    out=analyze_cts_spectrum(
        f,y,probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        instrument_response=response,signal_uncertainty=np.full_like(y,.02*np.max(y)),
        electron_density_initial_m3=truth[0],electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2],ion_velocity_initial_m_s=truth[3],
        global_search=False,inversion_method="local_least_squares",
        external_parameter_covariance=covariance,
        external_parameter_order=["probe_frequency_Hz","scattering_angle_rad"],
        response_mc_samples=20,
    )
    assert out["external_parameter_covariance_supplied"] is True
    assert out["external_parameter_covariance_order"] == ["probe_frequency_Hz","scattering_angle_rad"]
    assert out["external_parameter_covariance_propagated"] is True
    assert out["external_parameter_uncertainty_propagated"] is True
    assert out["response_external_mc_successes"] >= 12


def test_cts_external_parameter_covariance_rejects_invalid_order_or_non_psd_matrix():
    f0,f,g,ions,frac,response=_case()
    common=dict(probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,instrument_response=response,
        electron_density_initial_m3=2e19,electron_temperature_initial_eV=1200.,
        ion_temperature_initial_eV=800.,ion_velocity_initial_m_s=0.,
        global_search=False,inversion_method="local_least_squares")
    trial_spectrum=np.exp(-0.5*(f/1.0e9)**2)+0.1
    with pytest.raises(ValueError,match="positive semidefinite"):
        analyze_cts_spectrum(trial_spectrum,**common,
            external_parameter_covariance=np.array([[1.,2.],[2.,1.]]),
            external_parameter_order=["probe_frequency_Hz","scattering_angle_rad"])
    with pytest.raises(ValueError,match="unsupported names"):
        analyze_cts_spectrum(trial_spectrum,**common,
            external_parameter_covariance=np.eye(2),
            external_parameter_order=["probe_frequency_Hz","not_supported"])

    with pytest.raises(ValueError,match="positive semidefinite"):
        analyze_cts_spectrum(trial_spectrum,**common,
            external_parameter_covariance=np.diag([1e-18,-1e-12]),
            external_parameter_order=["probe_frequency_Hz","scattering_angle_rad"])


@pytest.mark.parametrize("response_path", ["electrostatic", "full_em"])
def test_cts_measured_response_operator_is_rejected_not_renormalized(response_path):
    frequency = np.linspace(-5.0, 5.0, 8)
    response = 2.0 * np.eye(frequency.size)
    original = response.copy()
    spectrum = np.linspace(0.2, 1.0, frequency.size)
    if response_path == "electrostatic":
        from tokamak_analysis.cts_analysis import _convolve
        convolve = _convolve
    else:
        from tokamak_analysis.cts_full_em import _apply_frequency_response
        convolve = _apply_frequency_response
    with pytest.raises(ValueError, match="already sum to one"):
        convolve(response, spectrum, frequency)
    np.testing.assert_array_equal(response, original)


def test_electrostatic_cts_analysis_rejects_non_normalized_calibrated_response():
    f0, f, g, ions, fractions, response = _case()
    response *= 2.0
    with pytest.raises(ValueError, match="already sum to one"):
        analyze_cts_spectrum(
            f, np.ones_like(f), probe_frequency_Hz=f0, scattering_geometry=g,
            ion_species=ions, ion_fractions=fractions,
            electron_velocity_projection_m_s=0.0, instrument_response=response,
            electron_density_initial_m3=2.0e19,
            electron_temperature_initial_eV=1200.0,
            ion_temperature_initial_eV=800.0,
            ion_velocity_initial_m_s=0.0, global_search=False,
            inversion_method="local_least_squares",
        )


def test_full_em_cts_analysis_rejects_non_normalized_calibrated_response():
    from tokamak_analysis.cts_full_em import analyze_full_em_cts_spectrum

    frequency = np.linspace(-1.0e8, 1.0e8, 8)
    response = 2.0 * np.eye(frequency.size)
    with pytest.raises(ValueError, match="already sum to one"):
        analyze_full_em_cts_spectrum(
            frequency, np.ones(frequency.size),
            probe_frequency_Hz=140.0e9, scattering_geometry={},
            electron_density_initial_m3=2.0e19,
            electron_temperature_initial_eV=1000.0,
            ion_temperature_initial_eV=500.0,
            ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
            ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
            incident_polarization=[0.0, 0.0, 1.0],
            scattered_polarization=[0.0, 0.0, 1.0],
            instrument_response=response,
        )



def test_cts_frequency_resolved_geometry_uses_maximum_wave_number_for_flow_support():
    from tokamak_analysis.cts_analysis import _maximum_geometry_wave_number, _geometry

    f0 = 140e9
    geometries = [
        {"scattering_angle_rad": np.deg2rad(angle)}
        for angle in (35.0, 110.0, 155.0)
    ]
    actual = _maximum_geometry_wave_number(
        {"frequency_resolved_geometry": geometries}, f0
    )
    expected = max(_geometry(item, f0)[0] for item in geometries)
    assert actual == pytest.approx(expected, rel=1e-14)
    assert actual > _geometry(geometries[1], f0)[0]


def test_cts_frequency_resolved_geometry_rejects_single_q_automatic_width_seeds():
    from tokamak_analysis.cts_analysis import estimate_cts_optimizer_initial_parameters

    f0, f, _, ions, fractions, _ = _case()
    spectrum = 0.03 + np.exp(-0.5 * (f / 1.1e9) ** 2)
    geometries = [
        {"scattering_angle_rad": np.deg2rad(angle)}
        for angle in (65.0, 110.0, 145.0)
    ]
    with pytest.raises(ValueError, match="one fixed scattering vector"):
        estimate_cts_optimizer_initial_parameters(
            f, spectrum, probe_frequency_Hz=f0,
            scattering_geometry={"frequency_resolved_geometry": geometries},
            ion_species=ions, ion_fractions=fractions,
        )

def test_cts_frequency_resolved_geometry_uses_each_frequency_sample_geometry():
    from tokamak_analysis.cts_analysis import cts_spectral_density

    f0 = 140e9
    shifts = np.array([-1.2e9, 0.0, 1.4e9])
    geometries = [
        {"scattering_angle_rad": np.deg2rad(angle)}
        for angle in (65.0, 110.0, 145.0)
    ]
    common = dict(
        electron_density_m3=2e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        electron_velocity_projection_m_s=1.0e5,
        ion_velocity_projection_m_s=1.0e4,
    )
    resolved = cts_spectral_density(
        shifts, f0, {"frequency_resolved_geometry": geometries}, **common
    )
    expected = np.array([
        cts_spectral_density(np.array([shift]), f0, geometry, **common)[0]
        for shift, geometry in zip(shifts, geometries)
    ])
    assert np.allclose(resolved, expected, rtol=1e-12, atol=0.0)
    assert not np.allclose(
        resolved,
        cts_spectral_density(
            shifts, f0, geometries[1], **common
        ),
        rtol=1e-5, atol=0.0,
    )


def test_cts_frequency_resolved_geometry_requires_one_entry_per_frequency():
    from tokamak_analysis.cts_analysis import cts_spectral_density

    with pytest.raises(ValueError, match="exactly one geometry mapping per frequency"):
        cts_spectral_density(
            np.array([-1e9, 0.0, 1e9]), 140e9,
            {"frequency_resolved_geometry": [{"scattering_angle_rad": 1.0}]},
            electron_density_m3=2e19, electron_temperature_eV=1200.0,
            ion_temperature_eV=800.0,
            ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
            ion_fractions=[1.0], electron_velocity_projection_m_s=0.0,
            ion_velocity_projection_m_s=0.0,
        )


def test_cts_whitener_checks_covariance_symmetry_relative_to_its_scale():
    from tokamak_analysis.cts_analysis import _whitener

    scale = 1e-24
    valid = scale * np.array([[2.0, 0.2], [0.2, 1.0]])
    whiten, returned = _whitener(valid, 2, None)
    assert np.array_equal(returned, valid)
    assert np.all(np.isfinite(whiten(np.array([1.0, -1.0]))))

    invalid = scale * np.array([[2.0, 0.2], [0.199, 1.0]])
    with pytest.raises(ValueError, match="scale-relative tolerance"):
        _whitener(invalid, 2, None)


def test_full_em_scattering_volume_uses_each_sample_local_magnetic_field():
    from tokamak_analysis.cts_full_em import full_em_cts_spectral_density

    shifts = [0.9e9]
    incident = [1.0, 0.0, 0.0]
    scattered = [np.cos(1.8), np.sin(1.8), 0.0]
    samples = [
        {
            "incident_direction": incident,
            "scattered_direction": scattered,
            "magnetic_field_T": [0.0, 0.0, 2.0],
            "scattering_location_m": [0.0, 0.0, 0.0],
            "sample_weight": 0.25,
        },
        {
            "incident_direction": incident,
            "scattered_direction": scattered,
            "magnetic_field_T": [0.0, 0.0, 2.1],
            "scattering_location_m": [0.01, 0.0, 0.0],
            "sample_weight": 0.75,
        },
    ]
    common = dict(
        electron_density_m3=2e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV={"D+": 800.0},
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        electron_flow_velocity_m_s=[0.0, 0.0, 0.0],
        ion_flow_velocity_m_s={"D+": [0.0, 0.0, 0.0]},
        incident_polarization=[0.0, 0.0, 1.0],
        scattered_polarization=[0.0, 0.0, 1.0],
        harmonic_order=3,
        quadrature_order=4,
    )
    integrated = full_em_cts_spectral_density(
        shifts, 140e9,
        {"frequency_shift_Hz": shifts, "frequency_resolved_geometry": [{
            "incident_direction": incident,
            "scattered_direction": scattered,
            "magnetic_field_T": [0.0, 0.0, 2.075],
            "scattering_location_m": [0.0075, 0.0, 0.0],
            "beam_overlap_relative": 0.5,
            "scattering_samples": samples,
        }]},
        magnetic_field_T=[0.0, 0.0, 2.0],
        **common,
    )
    expected_local = []
    for sample in samples:
        local = full_em_cts_spectral_density(
            shifts, 140e9,
            {"incident_direction": incident, "scattered_direction": scattered},
            magnetic_field_T=sample["magnetic_field_T"],
            **common,
        )
        expected_local.append(local["spectral_density"][0])
    expected = 0.5 * (
        0.25 * expected_local[0] + 0.75 * expected_local[1]
    )
    np.testing.assert_allclose(integrated["spectral_density"], [expected], rtol=1e-11, atol=0.0)
    np.testing.assert_allclose(
        integrated["frequency_resolved_magnetic_field_T"], [[0.0, 0.0, 2.075]]
    )


def test_cts_reference_pca_background_is_used_as_fixed_calibrated_nuisance_basis():
    f0, f, g, ions, frac, response = _case()
    truth = (2e19, 1200.0, 800.0, 1.5e4, 2.5e5)
    physical = cts_spectral_density(
        f, f0, g,
        electron_density_m3=truth[0],
        electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2],
        ion_species=ions,
        ion_fractions=frac,
        electron_velocity_projection_m_s=truth[4],
        ion_velocity_projection_m_s=truth[3],
    )
    coordinate = np.linspace(-1.0, 1.0, f.size)
    mode = np.sin(np.pi * coordinate)
    references = np.vstack([
        3.0 + 0.20 * mode,
        3.0 + 0.10 * mode,
        3.0 - 0.10 * mode,
        3.0 - 0.20 * mode,
    ])
    original_references = references.copy()
    target_background = 3.0 + 0.15 * mode
    measured = 2.4e4 * physical + target_background

    result = analyze_cts_spectrum(
        f, measured,
        probe_frequency_Hz=f0,
        scattering_geometry=g,
        ion_species=ions,
        ion_fractions=frac,
        instrument_response=response,
        signal_uncertainty=np.full_like(measured, 0.02 * np.max(measured)),
        electron_density_initial_m3=truth[0],
        electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2],
        ion_velocity_initial_m_s=truth[3],
        global_search=False,
        inversion_method="local_least_squares",
        background_reference_spectra=references,
        background_components=1,
    )

    assert result["background_model"] == "reference_spectrum_PCA"
    assert result["background_pca_components_used"] == 1
    assert result["background_spectrum"].shape == measured.shape
    assert result["background_coefficients"].shape == (3,)
    assert np.all(np.isfinite(result["background_spectrum"]))
    assert np.all(np.isfinite(result["fitted_spectrum"]))
    np.testing.assert_array_equal(references, original_references)


def test_cts_reference_pca_bootstrap_covariance_is_included_in_total_fit_covariance():
    f0, f, g, ions, frac, response = _case()
    truth = (2e19, 1200.0, 800.0, 1.5e4, 2.5e5)
    physical = cts_spectral_density(
        f, f0, g,
        electron_density_m3=truth[0], electron_temperature_eV=truth[1],
        ion_temperature_eV=truth[2], ion_species=ions, ion_fractions=frac,
        electron_velocity_projection_m_s=truth[4], ion_velocity_projection_m_s=truth[3],
    )
    coordinate = np.linspace(-1.0, 1.0, f.size)
    mode = np.sin(np.pi * coordinate)
    references = np.vstack([
        3.0 + 0.20 * mode, 3.0 + 0.10 * mode,
        3.0 - 0.10 * mode, 3.0 - 0.20 * mode,
    ])
    measured = 2.4e4 * physical + 3.0 + 0.15 * mode
    result = analyze_cts_spectrum(
        f, measured, probe_frequency_Hz=f0, scattering_geometry=g,
        ion_species=ions, ion_fractions=frac, instrument_response=response,
        signal_uncertainty=np.full_like(measured, 0.02 * np.max(measured)),
        electron_density_initial_m3=truth[0], electron_temperature_initial_eV=truth[1],
        ion_temperature_initial_eV=truth[2], ion_velocity_initial_m_s=truth[3],
        global_search=False, inversion_method="local_least_squares",
        background_reference_spectra=references, background_components=1,
        background_reference_basis_mc_samples=30,
        background_reference_parameter_mc_samples=20,
    )
    assert result["background_reference_basis_uncertainty_propagated"] is True
    assert result["background_reference_parameter_covariance_included"] is True
    reference_covariance = result["background_reference_parameter_covariance"]
    assert reference_covariance.shape == result["fit_covariance"].shape
    assert np.all(np.isfinite(reference_covariance))
    assert np.allclose(result["fit_covariance"], result["total_fit_covariance_including_discrepancy"])
    assert np.allclose(result["parameter_uncertainties"]**2, np.diag(result["fit_covariance"]))


def test_cts_reference_pca_background_requires_explicit_component_count():
    f0, f, g, ions, frac, response = _case()
    references = np.vstack([np.ones_like(f), 1.0 + 0.1 * np.sin(f / np.max(np.abs(f)))])
    with pytest.raises(ValueError, match="background_components must be an explicit positive integer"):
        analyze_cts_spectrum(
            f, np.ones_like(f),
            probe_frequency_Hz=f0,
            scattering_geometry=g,
            ion_species=ions,
            ion_fractions=frac,
            instrument_response=response,
            background_reference_spectra=references,
        )


def test_cts_improved_genetic_search_history_includes_initial_and_final_best():
    from tokamak_analysis.cts_analysis import _improved_genetic_search

    objective = lambda p: float((p[0]-0.25)**2 + (p[1]+0.4)**2)
    best, score, history = _improved_genetic_search(
        objective, [(-1.0, 1.0), (-1.0, 1.0)],
        seed=19, population_size=24, generations=12,
    )
    assert history.shape == (13,)
    assert np.all(np.diff(history) <= 0.0)
    assert history[-1] == pytest.approx(score)
    assert score == pytest.approx(objective(best))


@pytest.mark.parametrize("kwargs,match", [
    ({"population_size": 3}, "population_size"),
    ({"generations": 0}, "generations"),
    ({"seed": 1.5}, "seed"),
])
def test_cts_improved_genetic_search_rejects_invalid_controls(kwargs, match):
    from tokamak_analysis.cts_analysis import _improved_genetic_search

    with pytest.raises(ValueError, match=match):
        _improved_genetic_search(
            lambda p: float(np.dot(p, p)), [(-1.0, 1.0)],
            **kwargs,
        )


def test_cts_improved_genetic_search_rejects_all_nonfinite_objective():
    from tokamak_analysis.cts_analysis import _improved_genetic_search

    with pytest.raises(ValueError, match="entire population"):
        _improved_genetic_search(
            lambda p: np.inf, [(-1.0, 1.0)],
            seed=3, population_size=8, generations=2,
        )



def test_cts_species_resolved_ion_temperatures_and_correlated_species_covariance():
    f0,f,g,ions,frac,response=_case()
    two_ions=[ions[0],{"name":"C6+","charge_state":6,"mass_amu":12.0}]
    temperatures=np.array([700.0,1100.0])
    spectrum=cts_spectral_density(
        f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200.0,
        ion_temperature_eV=temperatures,ion_species=two_ions,
        ion_fractions=[0.7,0.3],electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=1.5e4,
    )
    assert spectrum.shape==f.shape and np.all(np.isfinite(spectrum)) and np.all(spectrum>=0)
    common=dict(
        probe_frequency_Hz=f0,scattering_geometry=g,ion_species=ions,
        ion_fractions=frac,electron_velocity_projection_m_s=0.0,
        instrument_response=response,
        electron_density_initial_m3=2e19,
        electron_temperature_initial_eV=1200.0,
        ion_temperature_initial_eV=800.0,ion_velocity_initial_m_s=1.5e4,
        global_search=False,inversion_method="local_least_squares",
    )
    truth=cts_spectral_density(
        f,f0,g,electron_density_m3=2e19,electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,ion_species=ions,ion_fractions=frac,
        electron_velocity_projection_m_s=0.0,ion_velocity_projection_m_s=1.5e4,
    )
    measured=2.4e4*truth+3.0
    scales=np.array([1e-3,1e-3,5.0])
    covariance=np.diag(scales**2)
    out=analyze_cts_spectrum(
        f,measured,**common,
        external_parameter_covariance=covariance,
        external_parameter_order=[
            "ion_mass_amu_0","ion_charge_state_0","ion_temperature_eV_0"
        ],
        response_mc_samples=20,
    )
    assert out["external_parameter_covariance_propagated"] is True
    assert out["response_external_mc_successes"]>=12
    assert np.all(np.isfinite(out["fit_covariance"]))


@pytest.mark.parametrize("invalid_strength", [True, False, "0.1", "not-a-number", None])
def test_cts_regularization_strength_rejects_non_numeric_and_boolean_values(invalid_strength):
    from tokamak_analysis.cts_analysis import _nonnegative_real

    with pytest.raises(ValueError, match="real numeric scalar"):
        _nonnegative_real(invalid_strength, "regularization_strength")


@pytest.mark.parametrize("invalid_strength", [-1.0, np.inf, -np.inf, np.nan])
def test_cts_regularization_strength_rejects_negative_or_nonfinite_values(invalid_strength):
    from tokamak_analysis.cts_analysis import _nonnegative_real

    with pytest.raises(ValueError, match="finite and non-negative"):
        _nonnegative_real(invalid_strength, "regularization_strength")


@pytest.mark.parametrize("valid_strength", [0, 0.0, 0.25, np.float64(1.0)])
def test_cts_regularization_strength_accepts_finite_nonnegative_real_values(valid_strength):
    from tokamak_analysis.cts_analysis import _nonnegative_real

    assert _nonnegative_real(valid_strength, "regularization_strength") == float(valid_strength)

@pytest.mark.parametrize(
    "invalid_strength, message",
    [
        (True, "real numeric scalar"),
        (False, "real numeric scalar"),
        ("0.1", "real numeric scalar"),
        ("not-a-number", "real numeric scalar"),
        (None, "real numeric scalar"),
        (-1.0, "finite and non-negative"),
        (np.inf, "finite and non-negative"),
        (-np.inf, "finite and non-negative"),
        (np.nan, "finite and non-negative"),
    ],
)
def test_cts_public_inversion_api_rejects_invalid_regularization_strength(
    invalid_strength, message
):
    """Exercise TS-13 validation through the public CTS inversion API."""
    f0, f, geometry, ions, fractions, response = _case()
    spectrum = 0.03 + np.exp(-0.5 * (f / 1.0e9) ** 2)

    with pytest.raises(ValueError, match=message):
        analyze_cts_spectrum(
            f,
            spectrum,
            probe_frequency_Hz=f0,
            scattering_geometry=geometry,
            ion_species=ions,
            ion_fractions=fractions,
            instrument_response=response,
            electron_density_initial_m3=2.0e19,
            electron_temperature_initial_eV=1200.0,
            ion_temperature_initial_eV=800.0,
            ion_velocity_initial_m_s=0.0,
            electron_velocity_projection_m_s=0.0,
            inversion_method="local_least_squares",
            regularization_strength=invalid_strength,
        )


@pytest.mark.parametrize("invalid_strength", [True, "0.01", None, np.nan])
def test_cts_inferred_fast_ion_validates_regularization_before_vdf_setup(invalid_strength):
    """Invalid regularization controls fail consistently before VDF construction."""
    f0, f, geometry, ions, fractions, response = _case()
    velocity = np.linspace(-1.2e6, 1.2e6, 81)
    initial_pdf = np.exp(-0.5 * (velocity / 2.8e5) ** 2)
    with pytest.raises(ValueError, match="regularization_strength"):
        analyze_cts_spectrum(
            f,
            np.ones_like(f),
            probe_frequency_Hz=f0,
            scattering_geometry=geometry,
            ion_species=ions,
            ion_fractions=fractions,
            instrument_response=response,
            electron_density_initial_m3=2.0e19,
            electron_temperature_initial_eV=1200.0,
            ion_temperature_initial_eV=800.0,
            ion_velocity_initial_m_s=0.0,
            electron_velocity_projection_m_s=0.0,
            inversion_method="regularized",
            regularization_strength=invalid_strength,
            fast_ion={
                "species_index": 0,
                "kind": "infer_tabulated_1d",
                "velocity_m_s": velocity,
                "initial_probability_density_m_s_inverse": initial_pdf,
                "fraction_initial": 0.06,
                "fraction_bounds": (0.01, 0.15),
                "smoothness": 0.5,
            },
        )


def test_describe_cts_spectrum_is_descriptive_and_requires_explicit_baseline():
    from tokamak_analysis.cts_analysis import describe_cts_spectrum

    frequency = np.linspace(-5.0, 5.0, 101)
    spectrum = 2.0 + np.exp(-0.5 * (frequency / 1.2) ** 2)
    result = describe_cts_spectrum(frequency, spectrum, baseline_level=2.0)
    assert result["analysis_type"] == "descriptive_spectral_shape_only"
    assert result["physical_parameter_inference_performed"] is False
    assert result["spectral_centroid_Hz"] == pytest.approx(0.0, abs=1e-12)
    assert result["spectral_rms_width_Hz"] == pytest.approx(1.2, rel=0.02)
    assert result["peak_frequency_Hz"] == pytest.approx(0.0)
    assert result["frequency_quantile_50_Hz"] == pytest.approx(0.0, abs=0.11)


@pytest.mark.parametrize(
    "frequency, spectrum, baseline",
    [
        ([0.0, 1.0], [1.0, 2.0], 0.0),
        ([0.0, 1.0, 0.5], [1.0, 2.0, 1.0], 0.0),
        ([0.0, 1.0, 2.0], [1.0, 2.0], 0.0),
        ([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], None),
        ([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], -1.0),
        ([0.0, 1.0, 2.0], [1.0, 2.0, 1.0], True),
    ],
)
def test_describe_cts_spectrum_rejects_invalid_inputs(frequency, spectrum, baseline):
    from tokamak_analysis.cts_analysis import describe_cts_spectrum

    with pytest.raises(ValueError):
        describe_cts_spectrum(frequency, spectrum, baseline_level=baseline)


def test_describe_cts_spectrum_rejects_zero_contrast():
    from tokamak_analysis.cts_analysis import describe_cts_spectrum

    with pytest.raises(ValueError, match="no positive integrated contrast"):
        describe_cts_spectrum(
            np.array([0.0, 1.0, 2.0]), np.ones(3), baseline_level=1.0
        )

def test_cts_frequency_resolved_geometry_uses_each_bin_scattering_vector():
    from tokamak_analysis.cts_analysis import _maximum_geometry_wave_number

    f0, f, geometry, ions, fractions, _ = _case()
    entries = [
        {"scattering_angle_rad": np.deg2rad(angle)}
        for angle in np.linspace(65.0, 125.0, f.size)
    ]
    resolved = {"frequency_resolved_geometry": entries}
    actual = cts_spectral_density(
        f, f0, resolved,
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=fractions,
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
    )
    expected = np.asarray([
        cts_spectral_density(
            np.asarray([frequency]), f0, entry,
            electron_density_m3=2.0e19,
            electron_temperature_eV=1200.0,
            ion_temperature_eV=800.0,
            ion_species=ions,
            ion_fractions=fractions,
            electron_velocity_projection_m_s=0.0,
            ion_velocity_projection_m_s=0.0,
        )[0]
        for frequency, entry in zip(f, entries)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0.0)
    assert _maximum_geometry_wave_number(resolved, f0) == pytest.approx(
        max(_maximum_geometry_wave_number(entry, f0) for entry in entries)
    )


def test_cts_descriptive_spectrum_api_never_claims_physical_parameter_inference():
    from tokamak_analysis.cts_analysis import describe_cts_spectrum

    frequency = np.linspace(-5.0e8, 5.0e8, 101)
    spectrum = 0.2 + np.exp(-0.5 * (frequency / 1.2e8) ** 2)
    result = describe_cts_spectrum(
        frequency, spectrum, baseline_level=0.2
    )
    assert result["analysis_type"] == "descriptive_spectral_shape_only"
    assert result["physical_parameter_inference_performed"] is False
    assert result["integrated_spectral_contrast"] > 0.0
    assert result["spectral_rms_width_Hz"] > 0.0
    assert "temperature" in result["interpretation_limit"]
    assert not any(
        key in result
        for key in (
            "electron_density_m3",
            "electron_temperature_eV",
            "ion_temperature_eV",
            "electron_velocity_projection_m_s",
            "ion_velocity_projection_m_s",
        )
    )


@pytest.mark.parametrize("baseline", [-1.0, True, "0.1", np.nan, np.inf])
def test_cts_descriptive_spectrum_requires_explicit_valid_baseline(baseline):
    from tokamak_analysis.cts_analysis import describe_cts_spectrum

    frequency = np.linspace(-1.0, 1.0, 21)
    spectrum = np.ones_like(frequency)
    with pytest.raises(ValueError):
        describe_cts_spectrum(frequency, spectrum, baseline_level=baseline)



@pytest.mark.parametrize("explicit_zero", [False, True])
def test_full_em_cts_background_state_distinguishes_omission_from_explicit_zero(monkeypatch, explicit_zero):
    import tokamak_analysis.cts_full_em as full_em

    frequency = np.linspace(-1.0, 1.0, 41) * 1.0e8
    x = np.linspace(-1.0, 1.0, frequency.size)

    def synthetic_forward(*args, **kwargs):
        return {"spectral_density": (
            1.0
            + 0.13 * np.log(kwargs["electron_density_m3"] / 2.0e19) * x
            + 0.11 * np.log(kwargs["electron_temperature_eV"] / 1000.0) * x**2
            + 0.09 * np.log(kwargs["ion_temperature_eV"]["D+"] / 500.0) * x**3
            + 0.17 * (kwargs["electron_flow_projection_m_s"] / 1.0e6) * x**4
            + 0.14 * (kwargs["ion_flow_projection_m_s"]["D+"] / 1.0e6) * x**5
        )}

    monkeypatch.setattr(full_em, "full_em_cts_spectral_density", synthetic_forward)
    physical = synthetic_forward(
        frequency, 140.0e9, {}, electron_density_m3=2.2e19,
        electron_temperature_eV=1200.0, ion_temperature_eV={"D+": 700.0},
        electron_flow_projection_m_s=2.2e5, ion_flow_projection_m_s={"D+": 1.6e5},
    )["spectral_density"]
    kwargs = dict(
        probe_frequency_Hz=140.0e9, scattering_geometry={},
        electron_density_initial_m3=2.0e19, electron_temperature_initial_eV=1000.0,
        ion_temperature_initial_eV=500.0,
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        incident_polarization=[0.0, 0.0, 1.0], scattered_polarization=[0.0, 0.0, 1.0],
        instrument_response=np.eye(frequency.size), numerical_convergence=False,
        parameter_bounds={
            "electron_flow_projection_m_s": [1.0e5, 8.0e5],
            "ion_flow_projection_m_s:D+": [1.0e5, 8.0e5],
        },
    )
    if explicit_zero:
        kwargs["physical_background_spectrum_W_Hz"] = np.zeros(frequency.size)
    result = full_em.analyze_full_em_cts_spectrum(frequency, 2.4 * physical + 0.7, **kwargs)
    if explicit_zero:
        assert result["background_state"] == "explicit_physical_background_plus_profiled_constant_offset"
        assert result["background_state_is_explicit"] is True
        assert result["physical_background_zero"] is True
        assert result["physical_background_zero_status"] == "zero_background_exact_zero_receiver_grid_spectrum"
    else:
        assert result["background_state"] == "uncharacterized_constant_offset"
        assert result["background_state_is_explicit"] is False
        assert result["physical_background_zero"] is None
        assert "physical background is unknown rather than assumed zero" in result["background_state_provenance"]
    assert result["background_zero_assumption"] is False
    assert result["profiled_offset"] == pytest.approx(0.7, abs=1e-5)


def test_cts_frequency_resolved_geometry_uses_binwise_wave_number_for_physical_alpha():
    from tokamak_analysis.cts_analysis import (
        _frequency_resolved_scattering_wave_numbers,
        _frequency_dependent_scattering_wave_number,
        _geometry,
    )

    f0, frequency, _, *_ = _case()
    entries = [
        {"scattering_angle_rad": np.deg2rad(angle)}
        for angle in np.linspace(55.0, 135.0, frequency.size)
    ]
    geometry = {"frequency_resolved_geometry": entries}
    actual = _frequency_resolved_scattering_wave_numbers(frequency, f0, geometry)
    expected = np.asarray([
        _frequency_dependent_scattering_wave_number(
            np.asarray([shift]), f0, _geometry(entry, f0)[2]
        )[0]
        for shift, entry in zip(frequency, entries)
    ])
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)
    assert np.ptp(actual) > 0.0
    representative_angle = _geometry(geometry, f0)[2]
    representative = _frequency_dependent_scattering_wave_number(
        frequency, f0, representative_angle
    )
    assert not np.allclose(actual, representative, rtol=1e-5, atol=0.0)


def test_cts_dispatcher_forwards_joint_multi_population_covariance(monkeypatch):
    from tokamak_analysis import cts_analysis, thomson_kinetic_models

    captured = {}

    def fake_fit_collective_kappa(**kwargs):
        captured.update(kwargs)
        return {"dispatcher_forwarded": True}

    monkeypatch.setattr(thomson_kinetic_models, "fit_collective_kappa", fake_fit_collective_kappa)
    wavelength = np.linspace(1050.0, 1070.0, 12)
    populations = [
        {"density_fraction": 0.8, "temperature_ratio": 0.8,
         "kappa": 4.0, "flow_projection_m_s": 0.0},
        {"density_fraction": 0.2, "temperature_ratio": 2.0,
         "kappa": 3.0, "flow_projection_m_s": 1.0e5},
    ]
    population_covariance = np.zeros((8, 8))
    result = cts_analysis.analyze_cts_spectrum_model(
        model="electrostatic_kappa",
        wavelength_nm=wavelength,
        signal=np.ones(wavelength.size),
        laser_wavelength_nm=1064.0,
        scattering_angle_rad=np.pi/2,
        response=np.eye(wavelength.size),
        incident_direction=[-np.sin(np.pi/4), np.cos(np.pi/4), 0.0],
        scattered_direction=[np.sin(np.pi/4), np.cos(np.pi/4), 0.0],
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        ion_temperature_eV=[80.0],
        electron_velocity_m_s=[0.0, 0.0, 0.0],
        ion_velocity_m_s=[[0.0, 0.0, 0.0]],
        initial_density_m3=1.0e19,
        initial_temperature_eV=100.0,
        initial_kappa=3.5,
        electron_populations=populations,
        electron_population_parameter_covariance=population_covariance,
        population_mc_samples=20,
        population_mc_seed=123,
    )
    assert result["dispatcher_forwarded"] is True
    np.testing.assert_array_equal(
        captured["electron_population_parameter_covariance"], population_covariance
    )
    assert captured["population_mc_samples"] == 20
    assert captured["population_mc_seed"] == 123

def _anisotropic_tabulated_3d_fast_ion():
    axis = np.linspace(-1.2e6, 1.2e6, 9)
    vx, vy, vz = np.meshgrid(axis, axis, axis, indexing="ij")
    velocity = np.column_stack((vx.ravel(), vy.ravel(), vz.ravel()))
    sigma = np.array([2.2e5, 5.0e5, 8.0e5])
    pdf = np.exp(-0.5 * np.sum((velocity / sigma) ** 2, axis=1))
    cell_volume = np.full(pdf.size, (axis[1] - axis[0]) ** 3)
    return {
        "species_index": 0,
        "fraction": 0.12,
        "kind": "tabulated_3d",
        "velocity_vectors_m_s": velocity,
        "probability_density_s3_per_m3": pdf,
        "velocity_cell_volume_m3_per_s3": cell_volume,
        "projection_velocity_grid_m_s": np.linspace(-2.0e6, 2.0e6, 241),
    }


def test_cts_3d_fast_ion_projection_is_conservative_and_geometry_dependent():
    from tis.products.thomson.physics.cts_analysis import (
        _project_tabulated_3d_fast_ion_to_q_marginal,
    )

    fast = _anisotropic_tabulated_3d_fast_ion()
    grid_x, pdf_x, diag_x = _project_tabulated_3d_fast_ion_to_q_marginal(
        fast, np.array([1.0, 0.0, 0.0])
    )
    grid_z, pdf_z, diag_z = _project_tabulated_3d_fast_ion_to_q_marginal(
        fast, np.array([0.0, 0.0, 1.0])
    )
    np.testing.assert_array_equal(grid_x, grid_z)
    weights = np.empty(grid_x.size)
    weights[0] = 0.5 * (grid_x[1] - grid_x[0])
    weights[-1] = 0.5 * (grid_x[-1] - grid_x[-2])
    weights[1:-1] = 0.5 * (grid_x[2:] - grid_x[:-2])
    assert weights @ pdf_x == pytest.approx(1.0, rel=1e-12)
    assert weights @ pdf_z == pytest.approx(1.0, rel=1e-12)
    variance_x = weights @ (pdf_x * grid_x**2)
    variance_z = weights @ (pdf_z * grid_z**2)
    assert variance_x < variance_z
    assert diag_x["projection_method"] == "conservative_linear_finite_volume_deposition"
    assert diag_z["input_distribution_scope"] == "externally_supplied_3d_species_rest_frame_evdf"


def test_cts_forward_spectrum_uses_geometry_specific_projection_of_3d_fast_ions():
    f0 = 140e9
    shifts = np.linspace(-0.3e9, 0.3e9, 41)
    fast = _anisotropic_tabulated_3d_fast_ion()
    ions = [{"name": "D+", "charge_state": 1, "mass_amu": 2.014}]
    common = dict(
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=[1.0],
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
        fast_ion=fast,
    )
    geometry_x = {
        "incident_direction": [1.0, 0.0, 0.0],
        "scattered_direction": [0.0, 1.0, 0.0],
    }
    geometry_z = {
        "incident_direction": [0.0, 0.0, 1.0],
        "scattered_direction": [1.0, 0.0, 0.0],
    }
    from tis.products.thomson.physics.cts_analysis import cts_spectral_density as product_cts_spectral_density

    spectrum_x = product_cts_spectral_density(shifts, f0, geometry_x, **common)
    spectrum_z = product_cts_spectral_density(shifts, f0, geometry_z, **common)
    assert np.all(np.isfinite(spectrum_x)) and np.all(spectrum_x >= 0.0)
    assert np.all(np.isfinite(spectrum_z)) and np.all(spectrum_z >= 0.0)
    assert not np.allclose(spectrum_x, spectrum_z, rtol=1e-5, atol=0.0)


def test_cts_3d_fast_ion_projection_rejects_insufficient_velocity_support():
    from tis.products.thomson.physics.cts_analysis import _project_tabulated_3d_fast_ion_to_q_marginal

    fast = _anisotropic_tabulated_3d_fast_ion()
    fast["projection_velocity_grid_m_s"] = np.linspace(-1.0e5, 1.0e5, 41)
    with pytest.raises(ValueError, match="must cover every projected"):
        _project_tabulated_3d_fast_ion_to_q_marginal(fast, [1.0, 0.0, 0.0])

def test_cts_3d_fast_ion_is_reachable_through_registered_product_api(monkeypatch):
    import tis.products.thomson.physics.cts_analysis as product_cts
    from tis.products.thomson.api import analyze_cts

    fast = _anisotropic_tabulated_3d_fast_ion()
    fast["fraction_initial"] = 0.12
    fast["fraction_bounds"] = [0.01, 0.4]
    captured = {}

    def fake_solver(**kwargs):
        captured.update(kwargs)
        return {"solver": "electrostatic_cts", "received_fast_ion": kwargs.get("fast_ion")}

    monkeypatch.setattr(product_cts, "analyze_cts_spectrum", fake_solver)
    result = analyze_cts(
        model="electrostatic",
        frequency_shift_Hz=np.linspace(-1.0e8, 1.0e8, 21),
        spectrum=np.ones(21),
        probe_frequency_Hz=140e9,
        scattering_geometry={"scattering_angle_rad": np.deg2rad(110.0)},
        ion_species=[{"name": "D+", "charge_state": 1, "mass_amu": 2.014}],
        ion_fractions=[1.0],
        instrument_response=np.eye(21),
        fast_ion=fast,
    )
    assert result["solver"] == "electrostatic_cts"
    assert captured["fast_ion"]["kind"] == "tabulated_3d"
    assert captured["fast_ion"]["velocity_vectors_m_s"].shape[1] == 3


def test_cts_registry_declares_finite_volume_3d_fast_ion_input():
    import json
    from pathlib import Path

    rows = json.loads(
        (Path(__file__).resolve().parents[1] / "DIAGNOSTIC_REGISTRY.json").read_text(
            encoding="utf-8"
        )
    )
    entry = next(
        row for row in rows
        if row["diagnostic"] == "Collective Thomson / coherent scattering (CTS)"
    )
    spec = next(
        item for item in entry["execution_contract"]["input_specs"]
        if item["name"] == "fast_ion"
    )
    assert "tabulated_3d" in spec["description"]
    assert "probability_density_s3_per_m3" in spec["description"]
    assert "only its population fraction is fitted" in spec["description"]

def test_cts_3d_fast_ion_formula_and_dashboard_are_connected():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    formulas = json.loads((root / "FORMULA_REGISTRY.json").read_text(encoding="utf-8"))
    formula = next(
        item for item in formulas
        if item.get("execution_contract", {}).get("formula_key")
        == "cts_tabulated_3d_fast_ion_q_projection"
    )
    assert formula["execution_contract"]["implementation_link_status"] == "mapped"
    assert "delta" in formula["equation"]
    assert "conservative" in formula["execution_contract"]["note"]

    dashboard = (root / "app.py").read_text(encoding="utf-8")
    assert "Fixed tabulated 3-D EVDF" in dashboard
    assert "velocity_cell_volume_m3_per_s3" in dashboard
    assert "Geometry-projected 3-D fast-ion EVDF marginal" in dashboard
    assert "only the population fraction is fitted" in dashboard
    assert "flow_velocity_vector_m_s" in dashboard
    assert "flow_velocity_vector_m_s" in formula["execution_contract"]["note"] or any(
        item["name"] == "flow_velocity_vector_m_s"
        for item in formula["execution_contract"]["input_specs"]
    )

def test_cts_3d_fast_ion_identifiability_keeps_distribution_shape_external():
    from tis.physics.shared.thomson_identifiability import cts_electrostatic_identifiability

    result = cts_electrostatic_identifiability(fast_ion_model="tabulated_3d")
    fraction = next(
        item for item in result["conditional"]
        if item["parameter"] == "fast_ion_fraction"
    )
    assert fraction["status"] == "computed_for_externally_supplied_fixed_finite_volume_3d_EVDF_shape"
    assert any(
        item["parameter"] == "unknown_three_dimensional_fast_ion_EVDF_shape"
        for item in result["non_identifiable"]
    )

def test_cts_3d_fast_ion_projection_recovers_direct_q_parallel_second_moment():
    from tis.products.thomson.physics.cts_analysis import (
        _project_tabulated_3d_fast_ion_to_q_marginal,
    )

    fast = _anisotropic_tabulated_3d_fast_ion()
    direction = np.array([0.3, -0.4, 0.5])
    direction /= np.linalg.norm(direction)
    grid, marginal, _ = _project_tabulated_3d_fast_ion_to_q_marginal(
        fast, direction
    )
    velocity = np.asarray(fast["velocity_vectors_m_s"])
    density = np.asarray(fast["probability_density_s3_per_m3"])
    volume = np.asarray(fast["velocity_cell_volume_m3_per_s3"])
    probability = density * volume
    probability /= probability.sum()
    direct_projection = velocity @ direction
    direct_mean = float(probability @ direct_projection)
    direct_variance = float(probability @ (direct_projection - direct_mean) ** 2)
    grid_weights = np.empty(grid.size)
    grid_weights[0] = 0.5 * (grid[1] - grid[0])
    grid_weights[-1] = 0.5 * (grid[-1] - grid[-2])
    grid_weights[1:-1] = 0.5 * (grid[2:] - grid[:-2])
    projected_mean = float(grid_weights @ (grid * marginal))
    projected_variance = float(grid_weights @ ((grid - projected_mean) ** 2 * marginal))
    assert projected_mean == pytest.approx(direct_mean, rel=1e-10, abs=1e-6)
    assert projected_variance == pytest.approx(direct_variance, rel=5e-3)

def test_cts_3d_fast_ion_vector_flow_is_projected_onto_q_and_frequency_resolved_geometry():
    from tis.products.thomson.physics.cts_analysis import cts_spectral_density as product_cts_spectral_density

    f0 = 140e9
    shifts = np.linspace(-0.25e9, 0.25e9, 31)
    fast = _anisotropic_tabulated_3d_fast_ion()
    ions = [{"name": "D+", "charge_state": 1, "mass_amu": 2.014}]
    common = dict(
        electron_density_m3=2.0e19,
        electron_temperature_eV=1200.0,
        ion_temperature_eV=800.0,
        ion_species=ions,
        ion_fractions=[1.0],
        electron_velocity_projection_m_s=0.0,
        ion_velocity_projection_m_s=0.0,
    )
    geometry = {
        "incident_direction": [1.0, 0.0, 0.0],
        "scattered_direction": [0.0, 1.0, 0.0],
    }
    co_moving = product_cts_spectral_density(
        shifts, f0, geometry, fast_ion={**fast, "fraction": 0.12}, **common
    )
    drifting = product_cts_spectral_density(
        shifts, f0, geometry,
        fast_ion={
            **fast, "fraction": 0.12,
            "flow_velocity_vector_m_s": [1.0e5, 0.0, 0.0],
        },
        **common,
    )
    assert not np.allclose(co_moving, drifting, rtol=1e-6, atol=0.0)

    ray_geometry = {
        "frequency_resolved_geometry": [
            geometry,
            {
                "incident_direction": [0.0, 0.0, 1.0],
                "scattered_direction": [1.0, 0.0, 0.0],
            },
        ]
    }
    with pytest.raises(ValueError, match="requires fast_ion.flow_velocity_vector_m_s"):
        product_cts_spectral_density(
            np.array([-1.0e8, 1.0e8]), f0, ray_geometry,
            fast_ion={**fast, "fraction": 0.12}, **common
        )
    ray_spectrum = product_cts_spectral_density(
        np.array([-1.0e8, 1.0e8]), f0, ray_geometry,
        fast_ion={
            **fast, "fraction": 0.12,
            "flow_velocity_vector_m_s": [1.0e5, 0.0, 0.0],
        },
        **common,
    )
    assert np.all(np.isfinite(ray_spectrum))
    assert np.all(ray_spectrum >= 0.0)



def test_cts_ion_flow_fit_accepts_full_cross_frequency_covariance(monkeypatch):
    from tis.products.thomson.physics import cts_analysis as cts

    frequency = np.linspace(-2.0, 2.0, 31)
    response = np.eye(frequency.size)
    species = [{"name": "D+", "charge_state": 1, "mass_amu": 2.014}]

    def forward(freq, probe_frequency_Hz, geometry, **kwargs):
        flow = kwargs["ion_velocity_projection_m_s"]
        if isinstance(flow, dict):
            flow = flow["D+"]
        center = 0.35 * float(np.asarray(flow).reshape(-1)[0]) / 1.0e5
        return np.exp(-0.5 * ((freq - center) / 0.55) ** 2)

    monkeypatch.setattr(cts, "cts_spectral_density", forward)
    truth = forward(
        frequency, 140e9, {"scattering_angle_rad": 1.2},
        ion_velocity_projection_m_s={"D+": 7.5e4},
    )
    correlation = 0.35 ** np.abs(
        np.subtract.outer(np.arange(frequency.size), np.arange(frequency.size))
    )
    covariance = 0.0025 * correlation + np.eye(frequency.size) * 1.0e-8

    result = cts.fit_cts_ion_species_flows(
        frequency, 1.7 * truth + 0.03,
        probe_frequency_Hz=140e9,
        scattering_geometry={"scattering_angle_rad": 1.2},
        electron_density_m3=2.0e19,
        electron_temperature_eV=1000.0,
        ion_temperature_eV=500.0,
        ion_species=species, ion_fractions=[1.0],
        electron_velocity_projection_m_s=0.0,
        instrument_response=response,
        ion_velocity_initial_m_s={"D+": 5.0e4},
        spectral_covariance=covariance,
        ion_velocity_bounds_m_s=(-2.0e5, 2.0e5),
    )
    assert result["spectral_covariance_used"] is True
    assert "cross-frequency" in result["spectral_covariance_assumption"]
    assert result["candidate_ion_velocity_projection_m_s"]["D+"] == pytest.approx(
        7.5e4, rel=2e-3
    )
    assert result["parameter_covariance"].shape == (3, 3)
    np.testing.assert_allclose(
        result["parameter_covariance"], result["parameter_covariance"].T,
        rtol=1e-10, atol=1e-12,
    )


def test_cts_ion_flow_fit_requires_one_uncertainty_representation():
    from tis.products.thomson.physics.cts_analysis import fit_cts_ion_species_flows

    with pytest.raises(ValueError, match="exactly one"):
        fit_cts_ion_species_flows(
            np.linspace(-1.0, 1.0, 12), np.ones(12),
            probe_frequency_Hz=140e9,
            scattering_geometry={"scattering_angle_rad": 1.0},
            electron_density_m3=1e19,
            electron_temperature_eV=100.0,
            ion_temperature_eV=50.0,
            ion_species=[{"name": "D+"}], ion_fractions=[1.0],
            electron_velocity_projection_m_s=0.0,
            instrument_response=np.eye(12),
            ion_velocity_initial_m_s={"D+": 0.0},
        )


def test_product_cts_api_exposes_species_flow_solver(monkeypatch):
    import tis.products.thomson.physics.cts_analysis as solver_module
    from tis.products.thomson.api import fit_cts_ion_species_flows as api_solver

    sentinel = {"solver": "product_owned_cts_species_flow"}
    captured = {}

    def fake_solver(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr(solver_module, "fit_cts_ion_species_flows", fake_solver)
    covariance = np.eye(12)
    result = api_solver("frequency", "spectrum", spectral_covariance=covariance)
    assert result is sentinel
    assert captured["args"] == ("frequency", "spectrum")
    assert captured["kwargs"]["spectral_covariance"] is covariance


def test_cts_ion_flow_fit_rejects_non_positive_definite_spectral_covariance():
    from tis.products.thomson.physics.cts_analysis import fit_cts_ion_species_flows

    with pytest.raises(ValueError, match="positive definite"):
        fit_cts_ion_species_flows(
            np.linspace(-1.0, 1.0, 12), np.ones(12),
            probe_frequency_Hz=140e9,
            scattering_geometry={"scattering_angle_rad": 1.0},
            electron_density_m3=1e19,
            electron_temperature_eV=100.0,
            ion_temperature_eV=50.0,
            ion_species=[{"name": "D+"}], ion_fractions=[1.0],
            electron_velocity_projection_m_s=0.0,
            instrument_response=np.eye(12),
            ion_velocity_initial_m_s={"D+": 0.0},
            spectral_covariance=np.zeros((12, 12)),
        )



def test_full_em_fast_ion_shape_inverse_has_physical_softmax_contract(monkeypatch):
    """The inverse must call the Full-EM forward solver and preserve p-space normalization."""
    from tis.physics.shared import cts_full_em

    captured = {}

    def fake_full_em(frequency, probe_frequency, geometry, **kwargs):
        distribution = kwargs["fast_ion_populations"][0]["distribution"]
        pdf = np.asarray(distribution["distribution_kg_m_s_inverse3"], dtype=float)
        captured["pdf"] = pdf.copy()
        # Distinct response for each p-space cell, repeated over measured bins.
        basis = np.linspace(0.5, 1.5, pdf.size)
        spectrum = np.full(np.asarray(frequency).shape, float(np.sum(pdf.ravel() * basis)))
        return {"spectral_density": spectrum}

    monkeypatch.setattr(cts_full_em, "full_em_cts_spectral_density", fake_full_em)
    pp = np.array([0.5, 1.0, 1.5, 2.0]) * 1.0e-21
    pa = np.linspace(-1.5, 1.5, 4) * 1.0e-21
    initial = np.exp(-0.5 * ((pp[:, None] / 0.9e-21) ** 2 + (pa[None, :] / 0.9e-21) ** 2))
    frequency = np.linspace(-2.0e9, 2.0e9, 12)
    response = np.eye(frequency.size)
    weights = 2.0 * np.pi * pp[:, None] * np.gradient(pp)[:, None] * np.gradient(pa)[None, :]
    initial = initial / np.sum(initial * weights)
    result = cts_full_em.fit_full_em_gyrotropic_population_shape(
        frequency, np.linspace(1.0, 1.2, frequency.size),
        probe_frequency_Hz=140.0e9,
        scattering_geometry={"incident_direction": [1.0, 0.0, 0.0], "scattered_direction": [0.0, 1.0, 0.0]},
        population_kind="fast_ion", p_perpendicular_kg_m_s=pp,
        p_parallel_kg_m_s=pa, initial_distribution_kg_m_s_inverse3=initial,
        electron_density_m3=2.0e19, electron_temperature_eV=1000.0,
        ion_temperature_eV=500.0,
        ion_species=[{"name": "D+", "mass_amu": 2.014, "charge_state": 1.0}],
        ion_fractions=[1.0], magnetic_field_T=[0.0, 0.0, 2.0],
        incident_polarization=[0.0, 0.0, 1.0], scattered_polarization=[0.0, 0.0, 1.0],
        instrument_response=response, regularization_matrix=np.diff(np.eye(initial.size), axis=0),
        regularization_strength=1.0e-4, population_density_m3=1.0e17,
        population_mass_amu=2.014, population_charge_state=1.0,
        electron_flow_projection_m_s=0.0, measurement_uncertainty=np.full(frequency.size, 0.1),
        max_nfev=100,
    )
    assert result["population_kind"] == "fast_ion"
    assert result["bulk_plasma_and_geometry_fixed"] is True
    assert result["population_density_fixed"] is True
    assert np.isclose(result["normalization"], 1.0, rtol=1e-10, atol=1e-10)
    assert result["regularized_candidate_distribution_kg_m_s_inverse3"].shape == (4, 4)
    assert result["physics"].startswith("each optimizer evaluation calls the relativistic gyrotropic conductivity")
