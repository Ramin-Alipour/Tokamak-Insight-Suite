"""Public execution API for the Thomson Scattering specialist product.

Each function routes to the canonical registered scientific workflow. The
registry remains the source of truth for callable ownership and contracts.
"""
from __future__ import annotations

from typing import Any

from ..api import execute_product_analysis

PRODUCT_ID = "thomson-scattering"


def run_analysis(analysis_id: int, *args: Any, **kwargs: Any) -> Any:
    """Execute only a registered Thomson Scattering workflow."""
    return execute_product_analysis(PRODUCT_ID, analysis_id, *args, **kwargs)


def _run(analysis_id: int, *args: Any, **kwargs: Any) -> Any:
    return run_analysis(analysis_id, *args, **kwargs)


def analyze_spectra(*args: Any, **kwargs: Any) -> Any:
    """Run the registered optical Thomson spectrum-to-physics pipeline (analysis 1).

    The canonical workflow returns model-specific plasma inference together
    with a projected q-parallel EVDF when its inverse is enabled. For the
    non-collective isotropic-Kappa branch, supplied laser-wavelength and
    scattering-angle calibration uncertainties (including their cross-covariance)
    are propagated into the fitted temperature, q-parallel flow and analytic
    projected-Kappa moment closure. Dimensional third/fourth central velocity
    moments and their covariance remain projected-marginal quantities. The
    isotropic Maxwellian branch now reports its exact model-implied Gaussian
    projected moments through sixth order, with uncertainty propagated from
    the fitted temperature; these are explicitly not data-driven measurements
    of non-Maxwellian moments. For kappa > 7/2, the analytic closure additionally
    returns the finite sixth central moment, standardized sixth central moment
    and sixth cumulant with delta-method covariance; these outputs are withheld
    when the corresponding absolute moment diverges. The non-relativistic
    Maxwellian/Kappa branches additionally report the
    identifiable q-direction pressure component and one-dimensional
    projected kinetic-energy flux when the primary fit independently
    identifies absolute density. Total absolute uncertainty is withheld
    without the joint density/EVDF covariance; a single view does not identify
    the full three-dimensional pressure tensor, heat flux or unrestricted EVDF.

    For non-relativistic projected-EVDF inversion, the measured incident-laser
    spectrum and detector response are now passed as separate operators. The
    solver composes source broadening before detector response exactly once;
    finite-window edge probability is retained rather than renormalized.
    """
    return _run(1, *args, **kwargs)


def analyze_cts(*args: Any, **kwargs: Any) -> Any:
    """Run registered collective/coherent Thomson scattering workflows (entry 30).

    Select model="electrostatic_tabulated_evdf" to evaluate the generalized
    unmagnetized Landau response from explicit projected electron/ion EVDFs.
    That forward model uses exact frequency-resolved photon kinematics and can
    apply a calibrated finite-volume wavelength-response matrix. It does not
    infer the supplied distributions or plasma parameters.
    """
    return _run(30, *args, **kwargs)

def fit_cts_ion_species_flows(*args: Any, **kwargs: Any) -> Any:
    """Conditionally infer species-resolved projected ion flows from CTS.

    Accepts either independent per-bin signal_uncertainty or a full
    positive-definite spectral_covariance, used in the GLS likelihood.
    """
    from .physics.cts_analysis import fit_cts_ion_species_flows as solve
    return solve(*args, **kwargs)



def reconstruct_profiles(*args: Any, **kwargs: Any) -> Any:
    """Reconstruct spatial profiles from measured Thomson spectra (entry 46)."""
    return _run(46, *args, **kwargs)


def analyze_spectral_distribution(*args: Any, **kwargs: Any) -> Any:
    """Analyze measured Thomson spectral distribution (entry 81).

    For relativistic Thomson/Compton projected-EVDF inversion, top-level
    laser_wavelength_uncertainty_nm, scattering_angle_uncertainty_rad and
    laser_angle_covariance_nm_rad are propagated through the exact inverse
    using a central finite-difference geometry Jacobian at fixed selected
    regularization. The resulting first-order geometry covariance is added
    to the spectral EVDF covariance when the inverse returns a covariance.

    Set projected_evdf_options to reconstruct the q-parallel EVDF from the
    same calibrated spectrum. Optional electron_density_m3 and
    electron_density_uncertainty_m3 inside that mapping enable the
    one-dimensional projected parallel kinetic-energy-flux estimate; the
    returned quantity is explicitly not the full 3-D electron heat flux.
    The same options expose P_qq = m_e n_e sigma_q^2, the q-direction
    pressure component, with optional density/EVDF-variance cross-covariance.
    For relativistic kinematics, the same independent density also enables
    absolute laboratory-frame projected kinetic-energy flux; supply
    electron_density_flux_per_density_cross_covariance_W_m2 when its
    covariance with the EVDF flux-per-density estimate is known.
    The physical-moment result also returns exact piecewise-linear EVDF
    moments through sixth order, including the fifth cumulant κ5=μ5−10μ3μ2,
    its standardized form and covariance, plus the standardized sixth cumulant
    mu6/sigma6 - 15 mu4/sigma4 - 10 mu3^2/sigma6 + 30, with its analytic
    normalization-aware covariance Jacobian. The historical
    excess_sixth_standardized_central_moment output remains available with
    its original Gaussian-reference offset definition (mu6/sigma6 - 15);
    the corrected sixth cumulant is exposed separately. When the inverse solver supplies
    candidate-family model averaging, the exact physical moments of the
    Akaike-weighted EVDF mixture are returned with its
    within/between-family covariance scope explicitly distinguished. The
    mixture is computed as f_bar(v)=sum_m w_m f_m(v), and its moment covariance
    uses C_M=J_M C_bar J_M.T; relative Akaike weights are not posterior
    probabilities. The solver also reports a one-edge-cell velocity-grid
    truncation sensitivity diagnostic (not folded into statistical
    uncertainty) and the cumulative q-parallel random-energy distribution
    with covariance. With an
    independent density and uncertainty, it returns P_qq and q_q^(1D) plus
    their joint covariance, retaining Cov(sigma_q^2, mu_3,q) and only
    caller-supplied density cross-covariances. These are one-dimensional
    q-direction quantities, not the full 3-D pressure tensor or heat flux;
    the non-relativistic closures are withheld for relativistic kinematics.
    """
    return _run(81, *args, **kwargs)



def reconstruct_projected_evdf_poisson(*args: Any, **kwargs: Any) -> Any:
    """Infer the q-parallel optical-Thomson EVDF directly from photon counts.

    This is a distinct count-space inverse: observed_counts must be integer
    detector-bin counts, while background_expected_counts is a supplied
    expected-count vector. The solver uses the finite-bin Doppler operator,
    measured detector response, exact Poisson likelihood and explicit
    second-derivative regularization. It does not convert counts to Gaussian
    power uncertainties or infer absolute density.
    """
    from .physics.thomson_evdf_poisson import reconstruct_thomson_evdf_poisson as solve
    return solve(*args, **kwargs)

def reconstruct_thomson_evdf_poisson(*args: Any, **kwargs: Any) -> Any:
    """Execute registered Thomson analysis 89 through the product API boundary."""
    return run_analysis(89, *args, **kwargs)


def fit_gyrotropic(*args: Any, **kwargs: Any) -> Any:
    """Fit multi-view gyrotropic anisotropic Thomson spectra (entry 82)."""
    return _run(82, *args, **kwargs)


def fit_temperature_tensor(*args: Any, **kwargs: Any) -> Any:
    """Fit a general non-gyrotropic 3-D electron temperature tensor (entry 83)."""
    return _run(83, *args, **kwargs)


def analyze_landau_fdt_convergence(*args: Any, **kwargs: Any) -> Any:
    """Run the registered Landau-FDT Full-EM convergence solver (entry 84)."""
    return _run(84, *args, **kwargs)


def reconstruct_relativistic_evdf(*args: Any, **kwargs: Any) -> Any:
    """Reconstruct relativistic 3-D EVDF from multi-view optical spectra (entry 85)."""
    return _run(85, *args, **kwargs)


def compare_temperature_tensor_models(*args: Any, **kwargs: Any) -> Any:
    """Compare Maxwellian/Kappa tensor model families (entry 86)."""
    return _run(86, *args, **kwargs)


def infer_path_averaged_density(*args: Any, **kwargs: Any) -> Any:
    """Infer Thomson sightline density (entry 87).

    A scalar scattered_power_W returns one kernel-weighted path average.
    A channel vector returns one weighted path average per sightline and can
    propagate the full joint covariance of all channel powers and path-resolved
    optical factors. Neither mode claims a pointwise density profile.
    """
    return _run(87, *args, **kwargs)

def reconstruct_nonrelativistic_3d_evdf(*args: Any, **kwargs: Any) -> Any:
    """Reconstruct a non-negative 3-D EVDF and its identifiable velocity moments (entry 88).

    The registered solver returns the mean-flow vector, full central velocity
    covariance, principal kinetic-temperature tensor, third central-moment
    tensor and (inside the declared classical domain) heat flux per density.
    When the data-only multi-view operator identifies the EVDF, covariance
    propagation includes the normalized-distribution Jacobian; the returned
    temperature-tensor covariance is in row-major [xx,xy,xz,yx,yy,yz,zx,zy,zz]
    component order. Regularization-only candidates are never promoted to
    primary physical measurements.
    """
    return _run(88, *args, **kwargs)


def fit_optical_thomson_poisson_counts(
    *args: Any, distribution_model: str = "maxwellian", **kwargs: Any
) -> Any:
    """Run Analysis-1 finite-bin Poisson inference for Maxwellian or Kappa EVDFs.

    Kappa fits estimate kappa jointly with the spectral centroid, standard
    deviation, amplitude and detector-background coefficients. The Kappa
    branch requires kappa > 3/2 for a finite second-moment temperature.
    """
    if distribution_model not in {"maxwellian", "kappa"}:
        raise ValueError("distribution_model must be 'maxwellian' or 'kappa'")
    kwargs["likelihood"] = "independent_Poisson"
    kwargs["distribution_model"] = distribution_model
    return _run(1, *args, **kwargs)


def fit_two_population_relativistic_spectrum(*args: Any, **kwargs: Any) -> Any:
    """Fit the explicitly parameterized two-population relativistic TS model."""
    from .physics.thomson_workflow import fit_two_population_relativistic_thomson_spectrum
    return fit_two_population_relativistic_thomson_spectrum(*args, **kwargs)


def fit_n_population_relativistic_spectrum(*args: Any, **kwargs: Any) -> Any:
    """Fit the explicitly parameterized finite N-population relativistic TS model."""
    from .physics.thomson_workflow import fit_n_population_relativistic_thomson_spectrum
    return fit_n_population_relativistic_thomson_spectrum(*args, **kwargs)


def fit_kinetic_spectrum_with_background(*args: Any, **kwargs: Any) -> Any:
    """Jointly infer a non-collective kinetic Thomson spectrum and structured background."""
    from .physics.thomson_workflow import fit_noncollective_kinetic_thomson_with_background
    return fit_noncollective_kinetic_thomson_with_background(*args, **kwargs)


def reconstruct_projected_evdf(*args: Any, **kwargs: Any) -> Any:
    """Reconstruct the measured optical-Thomson q-projected EVDF and its physical moments."""
    from tis.physics.shared.thomson_evdf import reconstruct_thomson_evdf
    return reconstruct_thomson_evdf(*args, **kwargs)


def run_advanced_physics(model: str, *args: Any, **kwargs: Any) -> Any:
    """Execute an explicitly named advanced Thomson physics kernel via the product API.

    This boundary is for advanced, composable physical kernels that are not
    separate catalog analysis IDs. Catalog workflows must continue to use
    run_analysis(), which enforces product ownership and registered contracts.
    """
    if model == "thomson_projected_evdf_poisson":
        return reconstruct_projected_evdf_poisson(*args, **kwargs)
    if model == "thomson_projected_evdf":
        return reconstruct_projected_evdf(*args, **kwargs)
    from .physics.cts_full_physics import run_advanced_thomson_physics
    return run_advanced_thomson_physics(model, *args, **kwargs)



def fit_cts_ion_species_flows(*args: Any, **kwargs: Any) -> Any:
    """Infer identifiable per-species CTS flow projections from measured spectra.

    The solver keeps ion composition, temperatures, electron state, geometry
    and response as explicit supplied inputs. It reports species flows only
    when the measured-spectrum Jacobian identifies the requested parameters.
    """
    return run_advanced_physics("cts_multi_ion_flow_inference", *args, **kwargs)

def calculate_cts_tabulated_evdf_spectrum(*args: Any, **kwargs: Any) -> Any:
    """Evaluate electrostatic CTS from an explicitly supplied projected 1-D electron EVDF.

    This is a forward model, not a 3-D fast-ion inverse. Ion composition and
    ion velocity distributions/temperatures remain explicit caller inputs.
    """
    return run_advanced_physics("cts_tabulated_evdf_landau", *args, **kwargs)


def calculate_cts_multi_population_tabulated_evdf_spectrum(*args: Any, **kwargs: Any) -> Any:
    """Evaluate electrostatic CTS for explicit multiple tabulated populations.

    Population fractions, projected velocity grids and distributions are not
    inferred or fabricated by this wrapper.
    """
    return run_advanced_physics("cts_multi_population_tabulated_evdf_landau", *args, **kwargs)


def fit_full_em_cts_spatial_profiles(*args: Any, **kwargs: Any) -> Any:
    """Infer node-wise relative plasma profiles from spatially resolved Full-EM CTS."""
    return run_advanced_physics("cts_full_em_spatial_profiles", *args, **kwargs)


def propagate_full_em_cts_ray_geometry_uncertainty(*args: Any, **kwargs: Any) -> Any:
    """Propagate supplied ray/equilibrium geometry uncertainty through Full-EM CTS refits."""
    from .physics.thomson_workflow import propagate_full_em_cts_ray_geometry_uncertainty as propagate
    return propagate(*args, **kwargs)

__all__ = [
    "PRODUCT_ID",
    "run_analysis",
    "run_advanced_physics",
    "analyze_spectra",
    "analyze_cts",
    "reconstruct_profiles",
    "analyze_spectral_distribution",
    "reconstruct_projected_evdf_poisson",
    "reconstruct_projected_evdf",
    "reconstruct_thomson_evdf_poisson",
    "fit_gyrotropic",
    "fit_temperature_tensor",
    "analyze_landau_fdt_convergence",
    "reconstruct_relativistic_evdf",
    "compare_temperature_tensor_models",
    "infer_path_averaged_density",
    "reconstruct_nonrelativistic_3d_evdf",
    "fit_optical_thomson_poisson_counts",
    "fit_two_population_relativistic_spectrum",
    "fit_n_population_relativistic_spectrum",
    "fit_kinetic_spectrum_with_background",
    "propagate_full_em_cts_ray_geometry_uncertainty",
    "fit_cts_ion_species_flows",
    "calculate_cts_tabulated_evdf_spectrum",
    "calculate_cts_multi_population_tabulated_evdf_spectrum",
    "fit_full_em_cts_spatial_profiles",
]



def reconstruct_joint_spatial_spectra(*args: Any, **kwargs: Any) -> Any:
    """Run the joint wavelength-resolved spatial Thomson inverse (Analysis 1).

    This is the stable product-API entry point for the calibrated channel-by-
    wavelength inverse. It forwards the measured mixing/PSF and spectral
    response operators to the physical solver; it does not estimate those
    calibration operators from the plasma spectra.
    """
    from .physics.thomson_workflow import reconstruct_thomson_joint_spatial_spectra
    return reconstruct_thomson_joint_spatial_spectra(*args, **kwargs)



def fit_full_em_gyrotropic_population_shape(*args: Any, **kwargs: Any) -> Any:
    """Infer a relativistic gyrotropic electron or fast-ion VDF shape with Full-EM CTS.

    Bulk plasma state, geometry, composition, mode polarizations, population
    density and measured receiver response remain fixed external inputs. The
    solver repeatedly evaluates the complete relativistic Full-EM forward model;
    it does not fit bulk density/temperature or infer a free population density.
    """
    return run_advanced_physics("cts_full_em_gyrotropic_population_shape", *args, **kwargs)
