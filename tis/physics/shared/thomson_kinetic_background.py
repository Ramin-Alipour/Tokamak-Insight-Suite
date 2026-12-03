"""Native structured-background fitting for non-collective kinetic Thomson models.

The physical forward model, calibrated response, and detector-space nuisance
basis are fitted simultaneously. This helper is deliberately shape-only:
absolute density is not inferred from normalized or freely-amplitude-scaled
spectra. It complements, rather than silently changes, the legacy channel-wise
fitters until their UI contracts are migrated.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import stdtr

_C = 299_792_458.0
_E_REST_EV = 510_998.95069


def _real_vector(value, name, minimum=7):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf" or raw.ndim != 1 or raw.size < minimum:
        raise ValueError(f"{name} must be a real one-dimensional vector with at least {minimum} entries")
    out = raw.astype(float, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite values")
    return out


def _wavelength_edges(axis):
    """Midpoint-defined finite-volume wavelength edges for measured bins."""
    x = np.asarray(axis, dtype=float)
    if x.ndim != 1 or x.size < 7 or np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("wavelength axis must be finite, one-dimensional and strictly increasing")
    edges = np.empty(x.size + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    if np.any(np.diff(edges) <= 0):
        raise ValueError("wavelength bins must have positive widths")
    return edges


def _kappa_bin_average_spectral_density(wavelength_nm, laser_wavelength_nm,
                                        scattering_angle_rad, temperature_eV,
                                        flow_projection_m_s, kappa):
    """Exact finite-bin Student-t probability for the isotropic Kappa q-marginal.

    The projected marginal has nu=2*kappa-1 degrees of freedom and scale
    sigma_lambda*sqrt((nu-2)/nu), where sigma_lambda is fixed by the
    second-moment temperature. Integrating the CDF over each wavelength bin
    avoids point-sampling bias and preserves probability before detector
    response convolution.
    """
    x = np.asarray(wavelength_nm, dtype=float)
    laser = float(laser_wavelength_nm)
    angle = float(scattering_angle_rad)
    temperature = float(temperature_eV)
    flow = float(flow_projection_m_s)
    index = float(kappa)
    if (x.ndim != 1 or x.size < 7 or np.any(~np.isfinite(x))
            or np.any(np.diff(x) <= 0) or laser <= 0 or temperature <= 0
            or not 0 < angle < np.pi or abs(flow) >= _C or index <= 1.5):
        raise ValueError("invalid wavelength or isotropic finite-variance Kappa parameters")
    edges = _wavelength_edges(x)
    q = 2.0 * np.sin(angle / 2.0)
    center = laser * (1.0 - q * flow / _C)
    sigma_nm = laser * q * np.sqrt(temperature / _E_REST_EV)
    degrees = 2.0 * index - 1.0
    scale_nm = sigma_nm * np.sqrt((degrees - 2.0) / degrees)
    lower = (edges[:-1] - center) / scale_nm
    upper = (edges[1:] - center) / scale_nm
    probability = np.empty_like(lower)
    # In the positive tail, subtract survival probabilities rather than two
    # CDF values rounded to one. This preserves finite-bin probability for
    # red/blue wings far from line centre (especially low-kappa heavy tails).
    positive_tail = lower > 0.0
    probability[positive_tail] = (
        stdtr(degrees, -lower[positive_tail])
        - stdtr(degrees, -upper[positive_tail])
    )
    probability[~positive_tail] = (
        stdtr(degrees, upper[~positive_tail])
        - stdtr(degrees, lower[~positive_tail])
    )
    if np.any(probability < -1e-12) or np.any(~np.isfinite(probability)):
        raise ValueError("Kappa finite-bin integration produced invalid probability")
    return np.maximum(probability, 0.0) / np.diff(edges)


def _maxwellian_bin_average_spectral_density(
    wavelength_nm, laser_wavelength_nm, scattering_angle_rad,
    temperature_eV, flow_projection_m_s,
):
    """Finite-volume non-relativistic Maxwellian Thomson spectrum.

    sigma_v^2=e*T_e/m_e, lambda_c=lambda_0*(1-q*u_q/c), and
    sigma_lambda=lambda_0*q*sqrt(T_e/(m_e*c^2/e)). Integrating the normal
    CDF between measured bin edges preserves captured probability on
    nonuniform grids; the detector response acts afterwards.
    """
    from scipy.special import ndtr
    x = np.asarray(wavelength_nm, dtype=float)
    laser, angle = float(laser_wavelength_nm), float(scattering_angle_rad)
    temperature, flow = float(temperature_eV), float(flow_projection_m_s)
    if (x.ndim != 1 or x.size < 7 or np.any(~np.isfinite(x))
            or np.any(np.diff(x) <= 0.0) or not np.isfinite(laser) or laser <= 0.0
            or not np.isfinite(angle) or not 0.0 < angle < np.pi
            or not np.isfinite(temperature) or temperature <= 0.0
            or not np.isfinite(flow) or abs(flow) >= _C):
        raise ValueError("invalid wavelength or non-relativistic Maxwellian parameters")
    edges = _wavelength_edges(x)
    q = 2.0 * np.sin(angle / 2.0)
    center = laser * (1.0 - q * flow / _C)
    sigma = laser * q * np.sqrt(temperature / _E_REST_EV)
    lower = (edges[:-1] - center) / sigma
    upper = (edges[1:] - center) / sigma
    probability = np.empty_like(lower)
    positive_tail = lower > 0.0
    probability[positive_tail] = ndtr(-lower[positive_tail]) - ndtr(-upper[positive_tail])
    probability[~positive_tail] = ndtr(upper[~positive_tail]) - ndtr(lower[~positive_tail])
    if np.any(~np.isfinite(probability)) or np.any(probability < -1e-12):
        raise ValueError("Maxwellian finite-bin integration produced invalid probability")
    return np.maximum(probability, 0.0) / np.diff(edges)


def _apply_response(response, spectrum, axis):
    x = np.asarray(axis, dtype=float)
    y = np.asarray(spectrum, dtype=float)
    r = np.asarray(response, dtype=float)
    if r.shape != (x.size, x.size) or y.shape != x.shape or np.any(~np.isfinite(r)) or np.any(r < 0):
        raise ValueError("instrument_response must be a finite non-negative square matrix on the measured wavelength grid")
    if not np.allclose(r.sum(axis=0), 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError("measured instrument-response columns must already sum to one")
    edges = np.empty(x.size + 1)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    widths = np.diff(edges)
    if np.any(widths <= 0):
        raise ValueError("wavelength grid must define positive bin widths")
    return (r @ (y * widths)) / widths


def _estimate_kinetic_initial_from_spectrum(wavelength_nm, measured_spectrum, laser_wavelength_nm, scattering_angle_rad, physical_model):
    """Build deterministic optimizer seeds from the measured line's finite-volume moments.

    A robust linear edge baseline is used only to initialize the optimizer. The
    returned values are not measurements; the response-convolved physical
    likelihood and identifiability gate determine the reportable result.
    """
    x = _real_vector(wavelength_nm, "wavelength_nm")
    y = _real_vector(measured_spectrum, "measured_spectrum")
    if y.shape != x.shape or np.any(np.diff(x) <= 0) or np.any(y < 0):
        raise ValueError("automatic kinetic initialization requires a non-negative spectrum on an increasing wavelength grid")
    edges = _wavelength_edges(x)
    widths = np.diff(edges)
    edge_count = max(3, int(np.ceil(0.12 * x.size)))
    edge_indices = np.unique(np.r_[np.arange(edge_count), np.arange(x.size-edge_count, x.size)])
    x_scale = max(float(np.ptp(x)), np.finfo(float).tiny)
    design = np.column_stack((np.ones(edge_indices.size), (x[edge_indices]-np.mean(x))/x_scale))
    baseline_coefficients, *_ = np.linalg.lstsq(design, y[edge_indices], rcond=None)
    baseline = np.column_stack((np.ones(x.size), (x-np.mean(x))/x_scale)) @ baseline_coefficients
    weights = np.maximum(y-baseline, 0.0) * widths
    area = float(np.sum(weights))
    if not np.isfinite(area) or area <= np.finfo(float).eps * max(float(np.sum(y*widths)), 1.0):
        raise ValueError("automatic kinetic initialization could not identify a positive spectral feature; supply physical_initial explicitly")
    center = float(np.sum(weights*x)/area)
    variance = float(np.sum(weights*(x-center)**2)/area)
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("automatic kinetic initialization requires a finite non-zero spectral width; supply physical_initial explicitly")
    laser, angle = float(laser_wavelength_nm), float(scattering_angle_rad)
    if not np.isfinite(laser) or laser <= 0.0 or not 0.0 < angle < np.pi:
        raise ValueError("laser wavelength and scattering angle must be physical for automatic kinetic initialization")
    q = 2.0*np.sin(angle/2.0)
    temperature = _E_REST_EV * variance / (laser*q)**2
    flow = _C * (1.0-center/laser) / q
    if physical_model in {"maxwellian", "kappa"}:
        return np.array([
            np.clip(temperature, 1.0e-3, 0.009*_E_REST_EV),
            np.clip(flow, -0.09*_C, 0.09*_C),
            *([4.0] if physical_model == "kappa" else []),
        ], dtype=float)
    return np.array([
        np.clip(temperature, 1.0e-3, 1.0e6),
        np.clip(flow, -0.5*_C, 0.5*_C),
    ], dtype=float)


def fit_noncollective_kinetic_thomson_with_background(
    wavelength_nm, measured_spectrum, *, physical_model,
    laser_wavelength_nm, scattering_angle_rad, instrument_response,
    physical_initial=None, background_model="linear", background_degree=2,
    background_interior_knots=3, background_templates=None,
    measurement_uncertainty=None, measurement_covariance=None,
    model_discrepancy_covariance=None, systematic_covariance=None,
    laser_wavelength_uncertainty_nm=0.0,
    scattering_angle_uncertainty_rad=0.0,
    laser_angle_covariance_nm_rad=0.0,
    incident_polarization=None, radial_order=36, angular_order=18,
    maximum_recoil_correction_fraction=0.01, include_compton_recoil=False,
    laser_spectrum_wavelength_nm=None, laser_spectrum_density_per_nm=None,
    laser_spectrum_quadrature_order=9,
    physical_bounds=None, max_nfev=5000,
):
    """Fit Maxwellian, isotropic Kappa, or relativistic Maxwell-Juttner TS spectra.

    For q=2 sin(theta/2), the non-relativistic model uses
    lambda_c=lambda_0(1-q*u_q/c) and
    sigma_lambda=lambda_0*q*sqrt(T_e/(m_e*c^2/e)). Maxwellian bins integrate
    the normal CDF; Kappa bins integrate the Student-t marginal with
    nu=2*kappa-1 and scale=sigma_lambda*sqrt((nu-2)/nu), requiring kappa>3/2.
    Both non-relativistic closures are explicitly restricted to the declared
    asymptotic domain T_e/(m_e*c^2/e)<=0.01 and |u_q|/c<=0.1. The relativistic
    Maxwell-Juttner branch integrates the polarized single-particle kernel
    over finite detector bins and supports exact Compton recoil/Klein-Nishina
    weighting when explicitly selected.

    The physical spectrum is convolved with the measured column-normalized
    detector response. Spectral amplitude and structured detector background
    are profiled linearly in the same GLS metric; local joint covariance
    includes physical/nuisance cross terms and optional measurement,
    model-discrepancy, systematic, and laser/angle calibration contributions.
    Kappa is the isotropic finite-variance projected marginal, not the
    generalized Skolar plasma dispersion-function method. Absolute density
    is not identifiable from a freely amplitude-scaled normalized shape.
    """
    from scipy.optimize import least_squares
    from .thomson_background import _background_design
    from .thomson_kinetic_models import relativistic_maxwell_juttner_spectrum

    x = _real_vector(wavelength_nm, "wavelength_nm")
    y = _real_vector(measured_spectrum, "measured_spectrum")
    if y.shape != x.shape or np.any(np.diff(x) <= 0) or np.any(x <= 0) or np.any(y < 0):
        raise ValueError("measured spectrum must be non-negative and match a positive increasing wavelength grid")
    laser = float(laser_wavelength_nm)
    angle = float(scattering_angle_rad)
    if not np.isfinite(laser) or laser <= 0 or not np.isfinite(angle) or not 0 < angle < np.pi:
        raise ValueError("laser_wavelength_nm must be positive and scattering_angle_rad must lie in (0, pi)")
    geometry_sigma_laser = float(laser_wavelength_uncertainty_nm)
    geometry_sigma_angle = float(scattering_angle_uncertainty_rad)
    geometry_cross = float(laser_angle_covariance_nm_rad)
    if (not np.isfinite(geometry_sigma_laser) or geometry_sigma_laser < 0.0
            or not np.isfinite(geometry_sigma_angle) or geometry_sigma_angle < 0.0
            or not np.isfinite(geometry_cross)):
        raise ValueError("geometry uncertainties must be finite and non-negative; their covariance must be finite")
    geometry_covariance = np.array([
        [geometry_sigma_laser**2, geometry_cross],
        [geometry_cross, geometry_sigma_angle**2],
    ], dtype=float)
    geometry_eigenvalues = np.linalg.eigvalsh(geometry_covariance)
    geometry_scale = max(float(np.max(np.abs(geometry_eigenvalues))), np.finfo(float).tiny)
    if geometry_eigenvalues[0] < -1e-12 * geometry_scale:
        raise ValueError("laser/angle geometry covariance must be positive semidefinite")
    if physical_model not in {"maxwellian", "kappa", "relativistic_maxwell_juttner"}:
        raise ValueError("physical_model must be 'maxwellian', 'kappa' or 'relativistic_maxwell_juttner'")
    if not isinstance(include_compton_recoil, (bool, np.bool_)):
        raise ValueError("include_compton_recoil must be boolean")
    if include_compton_recoil and physical_model != "relativistic_maxwell_juttner":
        raise ValueError("Compton recoil is available only for relativistic Maxwell-Juttner inference")
    initial_source = "user_supplied"
    if physical_initial is None:
        p0 = _estimate_kinetic_initial_from_spectrum(
            x, y, laser, angle, physical_model
        )
        initial_source = "deterministic_spectral_moment_seed"
    else:
        p0 = _real_vector(physical_initial, "physical_initial", minimum=2)
    expected = 3 if physical_model == "kappa" else 2
    if p0.size != expected:
        raise ValueError(f"physical_initial must contain {expected} values for {physical_model}")
    if p0[0] <= 0 or abs(p0[1]) >= _C:
        raise ValueError("initial Te must be positive and flow projection subluminal")
    if physical_model == "kappa" and p0[2] <= 1.5:
        raise ValueError("finite-variance Kappa index must exceed 1.5")
    if physical_model == "relativistic_maxwell_juttner" and incident_polarization is None:
        raise ValueError("incident_polarization is required for relativistic Maxwell-Juttner inference")
    if (laser_spectrum_wavelength_nm is None) != (laser_spectrum_density_per_nm is None):
        raise ValueError("supply both laser_spectrum_wavelength_nm and laser_spectrum_density_per_nm, or neither")
    source_nodes = source_weights = None
    if laser_spectrum_wavelength_nm is not None:
        if physical_model != "relativistic_maxwell_juttner":
            raise ValueError("measured source-profile convolution is currently implemented for the relativistic Maxwell-Juttner forward model")
        source_x = _real_vector(laser_spectrum_wavelength_nm, "laser_spectrum_wavelength_nm", minimum=3)
        source_y = _real_vector(laser_spectrum_density_per_nm, "laser_spectrum_density_per_nm", minimum=3)
        if source_y.shape != source_x.shape or np.any(np.diff(source_x) <= 0) or np.any(source_x <= 0) or np.any(source_y < 0):
            raise ValueError("laser source profile must be paired, positive-wavelength, increasing and non-negative")
        source_area = float(trapezoid(source_y, source_x))
        if not np.isfinite(source_area) or source_area <= 0:
            raise ValueError("laser source profile must have positive finite integrated spectral power")
        order = int(laser_spectrum_quadrature_order)
        if isinstance(laser_spectrum_quadrature_order, (bool, np.bool_)) or order != laser_spectrum_quadrature_order or order < 3 or order > 31:
            raise ValueError("laser_spectrum_quadrature_order must be an integer from 3 through 31")
        # Integrate the measured piecewise-linear spectral-power density as
        # photon flux: dN/dlambda = P_lambda * lambda / (h*c). Construct its
        # exact piecewise-polynomial CDF, then apply a fixed-order Gauss rule in
        # probability space. Runtime therefore scales with the selected order,
        # not with the number of laser-profile samples.
        segment_width = np.diff(source_x)
        segment_slope = np.diff(source_y) / segment_width
        segment_photon_integral = (
            source_x[:-1]*source_y[:-1]*segment_width
            + 0.5*(source_y[:-1] + source_x[:-1]*segment_slope)*segment_width**2
            + (segment_slope*segment_width**3)/3.0
        )
        photon_cdf = np.r_[0.0, np.cumsum(segment_photon_integral)]
        photon_norm = float(photon_cdf[-1])
        if not np.isfinite(photon_norm) or photon_norm <= 0:
            raise ValueError("laser source profile has zero photon-flux integral")
        photon_cdf /= photon_norm
        unique_cdf, reverse_indices = np.unique(photon_cdf[::-1], return_index=True)
        unique_indices = photon_cdf.size - 1 - reverse_indices
        cdf_order = np.argsort(unique_cdf)
        unique_cdf, unique_indices = unique_cdf[cdf_order], unique_indices[cdf_order]
        if unique_cdf.size < 2:
            raise ValueError("laser source profile has insufficient non-zero photon-flux support")
        probability_nodes, probability_weights = np.polynomial.legendre.leggauss(order)
        probability_nodes = 0.5*(probability_nodes+1.0)
        source_nodes = np.interp(
            probability_nodes, unique_cdf, source_x[unique_indices]
        )
        source_weights = 0.5*probability_weights
    response = np.asarray(instrument_response, dtype=float)
    # Validate response independently before optimization.
    _apply_response(response, np.ones_like(x), x)
    basis = _background_design(
        x, background_model, degree=background_degree,
        interior_knots=background_interior_knots, templates=background_templates,
    )

    if physical_bounds is None:
        if physical_model == "kappa":
            lower, upper = np.r_[1e-4, -0.09 * _C, 1.500001], np.r_[0.009 * _E_REST_EV, 0.09 * _C, 100.0]
        elif physical_model == "maxwellian":
            lower, upper = np.array([1e-4, -0.09 * _C]), np.array([0.009 * _E_REST_EV, 0.09 * _C])
        else:
            lower, upper = np.array([1e-4, -0.95 * _C]), np.array([2e6, 0.95 * _C])
    else:
        lower, upper = (np.asarray(v, dtype=float).copy() for v in physical_bounds)
        if lower.shape != p0.shape or upper.shape != p0.shape or np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("physical_bounds must be two finite vectors matching physical_initial")
    validity_limits = None
    if physical_model in {"maxwellian", "kappa"}:
        # Non-relativistic Maxwellian/Kappa projected marginal and first-order Doppler map.
        theta_limit, beta_limit = 1.0e-2, 1.0e-1
        te_limit, flow_limit = theta_limit * _E_REST_EV, beta_limit * _C
        lower[0], upper[0] = max(float(lower[0]), np.finfo(float).tiny), min(float(upper[0]), te_limit)
        lower[1], upper[1] = max(float(lower[1]), -flow_limit), min(float(upper[1]), flow_limit)
        validity_limits = {
            "electron_temperature_over_rest_energy_max": theta_limit,
            "absolute_flow_speed_over_c_max": beta_limit,
            "maximum_temperature_eV": te_limit,
            "maximum_absolute_flow_m_s": flow_limit,
            "interpretation": "software asymptotic-domain screen, not a universal plasma boundary",
        }
    if np.any(lower >= upper) or np.any(p0 < lower) or np.any(p0 > upper):
        raise ValueError("physical initial values must lie within the valid, strictly ordered physical_bounds")

    if measurement_uncertainty is not None and measurement_covariance is not None:
        raise ValueError("supply measurement_uncertainty or measurement_covariance, not both")
    if measurement_uncertainty is not None:
        sigma = _real_vector(measurement_uncertainty, "measurement_uncertainty")
        if sigma.shape != y.shape or np.any(sigma <= 0):
            raise ValueError("measurement_uncertainty must be positive and match measured_spectrum")
        total_covariance = np.diag(sigma**2)
        measurement_supplied = True
    elif measurement_covariance is not None:
        total_covariance = np.asarray(measurement_covariance, dtype=float)
        if (total_covariance.shape != (x.size, x.size)
                or np.any(~np.isfinite(total_covariance))
                or not np.allclose(total_covariance, total_covariance.T, rtol=1e-10, atol=1e-13)):
            raise ValueError("measurement_covariance must be finite, symmetric and wavelength-sized")
        total_covariance = 0.5 * (total_covariance + total_covariance.T)
        measurement_supplied = True
    else:
        total_covariance = np.zeros((x.size, x.size), dtype=float)
        measurement_supplied = False

    discrepancy_supplied = model_discrepancy_covariance is not None
    systematic_supplied = systematic_covariance is not None
    for name, component in (
        ("model_discrepancy_covariance", model_discrepancy_covariance),
        ("systematic_covariance", systematic_covariance),
    ):
        if component is None:
            continue
        component = np.asarray(component, dtype=float)
        if (component.shape != (x.size, x.size) or np.any(~np.isfinite(component))
                or not np.allclose(component, component.T, rtol=1e-10, atol=1e-13)):
            raise ValueError(f"{name} must be finite, symmetric and wavelength-sized")
        component = 0.5 * (component + component.T)
        eigenvalues = np.linalg.eigvalsh(component)
        scale = max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny)
        if eigenvalues.min() < -1e-10 * scale:
            raise ValueError(f"{name} must be positive semidefinite")
        total_covariance += component

    covariance_supplied = measurement_supplied or discrepancy_supplied or systematic_supplied
    if covariance_supplied:
        try:
            chol = np.linalg.cholesky(total_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "the sum of supplied measurement, model-discrepancy and systematic "
                "covariances must be positive definite"
            ) from exc
        whiten = lambda a: np.linalg.solve(chol, np.asarray(a))
        if discrepancy_supplied and systematic_supplied:
            noise_model = "measurement_plus_model_discrepancy_plus_systematic_covariance" if measurement_supplied else "model_discrepancy_plus_systematic_covariance_only"
        elif discrepancy_supplied:
            noise_model = "measurement_plus_model_discrepancy_covariance" if measurement_supplied else "model_discrepancy_covariance_only"
        elif systematic_supplied:
            noise_model = "measurement_plus_systematic_covariance" if measurement_supplied else "systematic_covariance_only"
        else:
            noise_model = "supplied_measurement_covariance"
    else:
        chol = None
        whiten = lambda a: np.asarray(a)
        noise_model = "unweighted_no_measurement_uncertainty_supplied"

    q = 2.0 * np.sin(angle / 2.0)

    def intrinsic(parameters, laser_value=None, angle_value=None):
        te, flow = float(parameters[0]), float(parameters[1])
        laser_value = laser if laser_value is None else float(laser_value)
        angle_value = angle if angle_value is None else float(angle_value)
        if physical_model == "maxwellian":
            return _maxwellian_bin_average_spectral_density(
                x, laser_value, angle_value, te, flow
            )
        if physical_model == "kappa":
            return _kappa_bin_average_spectral_density(
                x, laser_value, angle_value, te, flow, float(parameters[2])
            )
        # Evaluate the relativistic kernel inside each measured finite bin and
        # Gauss-Legendre average before the response acts on bin-integrated power.
        edges = _wavelength_edges(x)
        nodes, weights = np.polynomial.legendre.leggauss(8)
        half_width = 0.5 * np.diff(edges)
        midpoint = 0.5 * (edges[1:] + edges[:-1])
        quadrature_wavelength = (midpoint[:, None] + half_width[:, None] * nodes[None, :]).ravel()
        source_lasers = [(laser_value, 1.0)] if source_nodes is None else zip(source_nodes, source_weights)
        combined = np.zeros(quadrature_wavelength.size, dtype=float)
        total_scattered_weight = 0.0
        for incident_laser_nm, photon_weight in source_lasers:
            result = relativistic_maxwell_juttner_spectrum(
                quadrature_wavelength, float(incident_laser_nm), angle_value, te, flow_projection_m_s=flow,
                incident_polarization=np.asarray(incident_polarization, dtype=float),
                radial_order=radial_order, angular_order=angular_order,
                maximum_recoil_correction_fraction=maximum_recoil_correction_fraction,
                include_compton_recoil=include_compton_recoil,
                require_full_spectrum=False,
            )
            # Restore finite-window capture and wavelength-dependent differential
            # cross-section before mixing incident photons. This prevents the
            # per-wavelength normalized kernels from receiving equal artificial
            # weights when their physical scattering probabilities differ.
            cross_section = float(result["effective_differential_cross_section_m2_sr"])
            captured = float(result["captured_spectral_probability"])
            component_weight = float(photon_weight)*cross_section*captured
            # The forward kernel is a scattered-photon probability density.
            # Convert it to detected spectral power with E_s = h*c/lambda_s
            # before integrating over the measured finite wavelength bins.
            photon_density = np.asarray(result["spectral_density_per_nm"], dtype=float)
            power_density = photon_density / quadrature_wavelength
            combined += component_weight*power_density
            bin_energy_weight = float(np.sum(
                (power_density.reshape(x.size, nodes.size) * weights[None, :]
                 * half_width[:, None])
            ))
            total_scattered_weight += component_weight*bin_energy_weight
        if not np.isfinite(total_scattered_weight) or total_scattered_weight <= 0:
            raise ValueError("source-convolved relativistic Thomson spectrum has zero captured scattering power")
        density = (combined/total_scattered_weight).reshape(x.size, nodes.size)
        return 0.5 * (density @ weights)

    def profiled(parameters, laser_value=None, angle_value=None):
        shape = _apply_response(response, intrinsic(parameters, laser_value, angle_value), x)
        design = np.column_stack((shape, basis))
        a = whiten(design)
        b = whiten(y)
        coefficients = np.linalg.lstsq(a, b, rcond=None)[0]
        if coefficients[0] < 0:
            coefficients[0] = 0.0
            coefficients[1:] = np.linalg.lstsq(whiten(basis), b, rcond=None)[0]
        fitted = design @ coefficients
        return coefficients, fitted, shape

    def residual(parameters, laser_value=None, angle_value=None):
        _, fitted, _ = profiled(parameters, laser_value, angle_value)
        return whiten(fitted - y)

    fit = least_squares(residual, p0, bounds=(lower, upper), method="trf", x_scale="jac", max_nfev=int(max_nfev))
    if not fit.success or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"kinetic Thomson/background fit failed: {fit.message}")
    profiled_jacobian = np.asarray(fit.jac, dtype=float)
    profiled_singular = np.linalg.svd(profiled_jacobian, compute_uv=False)
    profiled_tolerance = np.finfo(float).eps * max(profiled_jacobian.shape) * (
        profiled_singular[0] if profiled_singular.size else 0.0
    )
    profiled_rank = int(np.count_nonzero(profiled_singular > profiled_tolerance))
    profiled_condition = (
        float(profiled_singular[0] / profiled_singular[-1])
        if profiled_singular.size and profiled_singular[-1] > 0 else float("inf")
    )
    if profiled_rank < p0.size or not np.isfinite(profiled_condition) or profiled_condition > 1e12:
        raise ValueError(
            f"{physical_model} physical parameters are not jointly identifiable "
            f"after profiling background (rank {profiled_rank}/{p0.size}, "
            f"condition={profiled_condition:.6g})"
        )
    coefficients, fitted, shape = profiled(fit.x)
    amplitude = float(coefficients[0])
    background_coefficients = np.asarray(coefficients[1:], dtype=float)
    background = basis @ background_coefficients
    fitted_signal = amplitude * shape

    # Build the full local Jacobian for [physical parameters, amplitude,
    # background coefficients]. This restores the nuisance cross-covariance
    # that a profile-only covariance cannot provide.
    n_physical = p0.size
    n_nuisance = coefficients.size
    joint_jacobian = np.empty((x.size, n_physical + n_nuisance), dtype=float)
    step_scale = np.cbrt(np.finfo(float).eps)
    for index in range(n_physical):
        value = float(fit.x[index])
        step = step_scale * max(1.0, abs(value))
        forward_room, backward_room = float(upper[index] - value), float(value - lower[index])
        if forward_room >= step and backward_room >= step:
            plus, minus = fit.x.copy(), fit.x.copy()
            plus[index] += step
            minus[index] -= step
            derivative = (_apply_response(response, intrinsic(plus), x) - _apply_response(response, intrinsic(minus), x)) / (2.0 * step)
        elif forward_room > 0.0:
            step = min(step, forward_room)
            plus = fit.x.copy()
            plus[index] += step
            derivative = (_apply_response(response, intrinsic(plus), x) - shape) / step
        elif backward_room > 0.0:
            step = min(step, backward_room)
            minus = fit.x.copy()
            minus[index] -= step
            derivative = (shape - _apply_response(response, intrinsic(minus), x)) / step
        else:
            raise ValueError(f"cannot estimate covariance derivative for fixed parameter {index}")
        joint_jacobian[:, index] = whiten(amplitude * derivative)
    design_at_solution = np.column_stack((shape, basis))
    joint_jacobian[:, n_physical:] = whiten(design_at_solution)
    joint_singular = np.linalg.svd(joint_jacobian, compute_uv=False)
    joint_tolerance = np.finfo(float).eps * max(joint_jacobian.shape) * (
        joint_singular[0] if joint_singular.size else 0.0
    )
    rank = int(np.count_nonzero(joint_singular > joint_tolerance))
    condition = (
        float(joint_singular[0] / joint_singular[-1])
        if joint_singular.size and joint_singular[-1] > 0 else float("inf")
    )
    parameter_count = n_physical + n_nuisance
    if rank < parameter_count or not np.isfinite(condition) or condition > 1e12:
        raise ValueError(
            f"{physical_model} plus selected structured background is not jointly "
            f"identifiable (rank {rank}/{parameter_count}, condition={condition:.6g}); "
            "change the measured background basis or acquire additional spectral information"
        )
    joint_covariance = np.linalg.pinv(joint_jacobian.T @ joint_jacobian, rcond=1e-12)
    dof = max(1, x.size - parameter_count)
    if not covariance_supplied:
        joint_covariance *= float(fit.fun @ fit.fun / dof)
        covariance_status = (
            "residual_scaled_unweighted_joint_covariance_not_measurement_uncertainty"
        )
    else:
        covariance_status = (
            "local_joint_GLS_covariance_conditional_on_supplied_measurement_"
            "model_discrepancy_and_systematic_covariance_components"
        )
    # Propagate calibrated laser/angle uncertainty through the refitted physical
    # model, retaining cross-covariance with fitted amplitude and background.
    geometry_parameter_covariance = np.zeros_like(joint_covariance)
    if np.any(geometry_covariance != 0.0):
        geometry_sensitivity = np.empty((parameter_count, 2), dtype=float)
        geometry_steps = (
            max(abs(laser) * 1.0e-5, 1.0e-8),
            min(max(abs(angle) * 1.0e-5, 1.0e-6), 0.25 * min(angle, np.pi - angle)),
        )
        for coordinate, step in enumerate(geometry_steps):
            if coordinate == 0:
                plus_geometry, minus_geometry = (laser + step, angle), (laser - step, angle)
            else:
                plus_geometry, minus_geometry = (laser, angle + step), (laser, angle - step)
            plus_fit = least_squares(
                lambda parameters: residual(parameters, *plus_geometry),
                fit.x, bounds=(lower, upper), method="trf",
                x_scale="jac", max_nfev=int(max_nfev),
            )
            minus_fit = least_squares(
                lambda parameters: residual(parameters, *minus_geometry),
                fit.x, bounds=(lower, upper), method="trf",
                x_scale="jac", max_nfev=int(max_nfev),
            )
            if (not plus_fit.success or not minus_fit.success
                    or not np.all(np.isfinite(plus_fit.x))
                    or not np.all(np.isfinite(minus_fit.x))):
                raise ValueError("geometry-uncertainty sensitivity refit failed; physical covariance is incomplete")
            plus_coefficients, _, _ = profiled(plus_fit.x, *plus_geometry)
            minus_coefficients, _, _ = profiled(minus_fit.x, *minus_geometry)
            geometry_sensitivity[:, coordinate] = (
                np.r_[plus_fit.x, plus_coefficients]
                - np.r_[minus_fit.x, minus_coefficients]
            ) / (2.0 * step)
        geometry_parameter_covariance = (
            geometry_sensitivity @ geometry_covariance @ geometry_sensitivity.T
        )
        geometry_parameter_covariance = 0.5 * (
            geometry_parameter_covariance + geometry_parameter_covariance.T
        )
        joint_covariance = 0.5 * (
            joint_covariance + geometry_parameter_covariance
            + (joint_covariance + geometry_parameter_covariance).T
        )
    physical_covariance = joint_covariance[:n_physical, :n_physical]
    nuisance_covariance = joint_covariance[n_physical:, n_physical:]
    physical_background_cross_covariance = joint_covariance[
        :n_physical, n_physical + 1:
    ]
    return {
        # This solver raises before returning if optimization, physical
        # identifiability, or joint physical/background identifiability fails.
        # Publish that enforced gate in the public result contract so callers
        # (notably Spectral Distribution) can distinguish a reportable fit
        # from a descriptive Gaussian-width diagnostic.
        "status": "identified_from_measurement",
        "primary_result_status": "identified_from_measurement",
        "reportable_as_primary_inference": True,
        "model": f"non_collective_{physical_model}_with_structured_detector_background",
        "physical_model": physical_model,
        "forward_model_equations": {
            "scattering_vector_magnitude": "q=2*sin(scattering_angle_rad/2)",
            "nonrelativistic_doppler_centre": "lambda_c=lambda_0*(1-q*u_q/c)",
            "nonrelativistic_thermal_width": "sigma_lambda=lambda_0*q*sqrt(T_e/(m_e*c^2/e))",
            "maxwellian_bin_probability": "Phi((lambda_hi-lambda_c)/sigma_lambda)-Phi((lambda_lo-lambda_c)/sigma_lambda)",
            "kappa_projected_marginal": "StudentT(nu=2*kappa-1, scale=sigma_lambda*sqrt((nu-2)/nu)); kappa>3/2",
            "kappa_bin_probability": "F_t((lambda_hi-lambda_c)/scale;nu)-F_t((lambda_lo-lambda_c)/scale)",
            "relativistic_model": "finite-bin quadrature of polarized Maxwell-Juttner single-particle scattering; optional exact Compton four-momentum recoil and Klein-Nishina weighting",
            "detector_response": "y_detected=R*(p_bin/Delta_lambda), with measured column-normalized R",
            "likelihood": "GLS residual whitening using measurement+model_discrepancy+systematic covariance when supplied",
            "nuisance_profile": "linear GLS profiling of non-negative signal amplitude and selected structured background basis",
        },
        "solver_method": "bounded_trust_region_least_squares_with_profiled_linear_nuisance_GLS",
        "finite_bin_forward_model": True,
        "physical_parameter_names": ["electron_temperature_eV", "electron_velocity_projection_m_s"] + (["kappa_index"] if physical_model == "kappa" else []),
        "physical_parameters": fit.x.copy(),
        "physical_initial": p0.copy(),
        "initialization_source": initial_source,
        "electron_temperature_eV": float(fit.x[0]),
        "electron_velocity_projection_m_s": float(fit.x[1]),
        "kappa_index": float(fit.x[2]) if physical_model == "kappa" else None,
        "amplitude": amplitude,
        "background_model": background_model,
        "background_coefficients": background_coefficients,
        "fitted_thomson_spectrum": fitted_signal,
        "fitted_background": background,
        "fitted_spectrum": fitted,
        "residual": y - fitted,
        "physical_parameter_covariance": physical_covariance,
        "physical_parameter_standard_uncertainty": np.sqrt(np.maximum(np.diag(physical_covariance), 0.0)),
        "geometry_covariance": geometry_covariance.copy(),
        "geometry_parameter_covariance": geometry_parameter_covariance,
        "geometry_uncertainty_propagated": bool(np.any(geometry_covariance != 0.0)),
        "geometry_uncertainty_method": "symmetric_finite_difference_refit_implicit_sensitivity",
        "joint_parameter_names": (
            ["electron_temperature_eV", "electron_velocity_projection_m_s"]
            + (["kappa_index"] if physical_model == "kappa" else [])
            + ["spectral_amplitude"]
            + [f"background_coefficient_{i}" for i in range(background_coefficients.size)]
        ),
        "joint_parameter_covariance": joint_covariance,
        "background_parameter_covariance": nuisance_covariance[1:, 1:],
        "physical_background_cross_covariance": physical_background_cross_covariance,
        "spectral_amplitude_standard_uncertainty": float(np.sqrt(max(nuisance_covariance[0, 0], 0.0))),
        "jacobian_rank": rank,
        "jacobian_parameter_count": parameter_count,
        "jacobian_condition_number": condition,
        "profiled_physical_jacobian_rank": profiled_rank,
        "profiled_physical_jacobian_condition_number": profiled_condition,
        "parameter_identifiability": {
            "status": "locally_identifiable_after_joint_structured_background_fit",
            "physical_parameter_count": n_physical,
            "joint_parameter_count": parameter_count,
            "joint_jacobian_rank": rank,
            "joint_jacobian_condition_number": condition,
            "background_basis": background_model,
            "regularization_used": False,
        },
        "model_discrepancy_covariance_included": discrepancy_supplied,
        "systematic_covariance_included": systematic_supplied,
        "covariance_components": {
            "measurement_covariance_supplied": measurement_supplied,
            "model_discrepancy_covariance_supplied": discrepancy_supplied,
            "systematic_covariance_supplied": systematic_supplied,
            "combined_covariance_used_for_whitening": covariance_supplied,
        },
        "optimizer_success": bool(fit.success),
        "optimizer_message": str(fit.message),
        "noise_model": noise_model,
        "covariance_status": covariance_status,
        "uncertainty_semantics": "Joint local covariance for physical parameters, spectral amplitude and detector-background coefficients; physical/background cross-covariance is returned. Conditional on the selected background basis and fixed instrument response; supplied measurement, model-discrepancy and systematic covariance components are combined with a separate finite-difference refit propagation of laser/angle calibration covariance. This is a local covariance, not a posterior distribution.",
        "absolute_density_inferred": False,
        "recoil_included": bool(include_compton_recoil) if physical_model == "relativistic_maxwell_juttner" else False,
        "cross_section_model": ("polarized_single_scattering_Klein_Nishina" if include_compton_recoil else "polarized_elastic_Thomson") if physical_model == "relativistic_maxwell_juttner" else ("nonrelativistic_Maxwellian_Gaussian_projection" if physical_model == "maxwellian" else "not_applicable_nonrelativistic_kappa_projection"),
        "model_validity_limits": validity_limits,
        "model_validity_status": ("within_declared_nonrelativistic_Maxwellian_domain" if physical_model == "maxwellian" else "within_declared_nonrelativistic_Kappa_domain") if physical_model in {"maxwellian", "kappa"} else "relativistic_model_selected",
        "laser_source_profile_used": source_nodes is not None,
        "laser_source_profile_convolution": (
            "piecewise_linear_spectral_power_to_photon_flux_times_scattered_photon_energy_with_wavelength_resolved_recoil_and_Klein_Nishina_cross_section"
            if source_nodes is not None else "monochromatic_incident_laser"
        ),
        "laser_source_quadrature_nodes": 0 if source_nodes is None else int(source_nodes.size),
        "laser_source_quadrature_wavelength_nm": [] if source_nodes is None else source_nodes.tolist(),
        "experimental_validation": "not_performed",
    }


def fit_noncollective_kinetic_thomson_with_joint_background(*args, **kwargs):
    """Joint physical, amplitude and structured-background fit with full covariance.

    This entry point uses the same physical forward models and input contract
    as fit_noncollective_kinetic_thomson_with_background, but optimizes all
    nuisance coefficients explicitly so the returned covariance contains the
    physical/background cross blocks.
    """
    from scipy.optimize import least_squares
    from .thomson_background import _background_design
    from .thomson_kinetic_models import relativistic_maxwell_juttner_spectrum

    (wavelength_nm, measured_spectrum) = args[:2] if len(args) >= 2 else (kwargs.pop("wavelength_nm"), kwargs.pop("measured_spectrum"))
    kw = dict(kwargs)
    model = kw.pop("physical_model")
    laser = float(kw.pop("laser_wavelength_nm"))
    angle = float(kw.pop("scattering_angle_rad"))
    response = np.asarray(kw.pop("instrument_response"), dtype=float)
    p0 = np.asarray(kw.pop("physical_initial"), dtype=float)
    bg_model = kw.pop("background_model", "linear")
    bg_degree = kw.pop("background_degree", 2)
    bg_knots = kw.pop("background_interior_knots", 3)
    bg_templates = kw.pop("background_templates", None)
    uncertainty = kw.pop("measurement_uncertainty", None)
    covariance = kw.pop("measurement_covariance", None)
    model_discrepancy_covariance = kw.pop("model_discrepancy_covariance", None)
    polarization = kw.pop("incident_polarization", None)
    radial_order = kw.pop("radial_order", 36)
    angular_order = kw.pop("angular_order", 18)
    recoil_limit = kw.pop("maximum_recoil_correction_fraction", 0.01)
    recoil = kw.pop("include_compton_recoil", False)
    source_profile_wavelength = kw.pop("laser_spectrum_wavelength_nm", None)
    source_profile_power = kw.pop("laser_spectrum_density_per_nm", None)
    source_quadrature_order = kw.pop("laser_spectrum_quadrature_order", 9)
    bounds = kw.pop("physical_bounds", None)
    max_nfev = kw.pop("max_nfev", 5000)
    if kw:
        raise TypeError("unexpected keyword arguments: " + ", ".join(sorted(kw)))
    x = _real_vector(wavelength_nm, "wavelength_nm")
    y = _real_vector(measured_spectrum, "measured_spectrum")
    if y.shape != x.shape or np.any(np.diff(x) <= 0) or np.any(x <= 0) or np.any(y < 0):
        raise ValueError("measured spectrum must be non-negative and match a positive increasing wavelength grid")
    if model not in {"kappa", "relativistic_maxwell_juttner"}:
        raise ValueError("physical_model must be kappa or relativistic_maxwell_juttner")
    nphys = 3 if model == "kappa" else 2
    if p0.shape != (nphys,) or np.any(~np.isfinite(p0)) or p0[0] <= 0 or abs(p0[1]) >= _C:
        raise ValueError("physical_initial must contain finite positive Te and subluminal flow, plus Kappa index when selected")
    if model == "kappa" and p0[2] <= 1.5:
        raise ValueError("Kappa index must exceed 1.5")
    if model == "relativistic_maxwell_juttner" and polarization is None:
        raise ValueError("incident_polarization is required for relativistic Maxwell-Juttner")
    if not isinstance(recoil, (bool, np.bool_)):
        raise ValueError("include_compton_recoil must be boolean")
    if model == "kappa" and recoil:
        raise ValueError("Compton recoil selection is available only for the relativistic Maxwell-Juttner model")
    if (source_profile_wavelength is None) != (source_profile_power is None):
        raise ValueError("supply both laser_spectrum_wavelength_nm and laser_spectrum_density_per_nm, or neither")
    source_nodes = source_weights = None
    if source_profile_wavelength is not None:
        if model != "relativistic_maxwell_juttner":
            raise ValueError("measured source-profile convolution is currently implemented for relativistic Maxwell-Juttner inference")
        source_x = _real_vector(source_profile_wavelength, "laser_spectrum_wavelength_nm", minimum=3)
        source_y = _real_vector(source_profile_power, "laser_spectrum_density_per_nm", minimum=3)
        if source_y.shape != source_x.shape or np.any(np.diff(source_x) <= 0) or np.any(source_x <= 0) or np.any(source_y < 0):
            raise ValueError("laser source profile must be paired, positive-wavelength, increasing and non-negative")
        if not np.isfinite(trapezoid(source_y, source_x)) or trapezoid(source_y, source_x) <= 0:
            raise ValueError("laser source profile must have positive finite integrated spectral power")
        order = int(source_quadrature_order)
        if isinstance(source_quadrature_order, (bool, np.bool_)) or order != source_quadrature_order or order < 3 or order > 31:
            raise ValueError("laser_spectrum_quadrature_order must be an integer from 3 through 31")
        widths_source = np.diff(source_x)
        slopes_source = np.diff(source_y)/widths_source
        photon_segment = (
            source_x[:-1]*source_y[:-1]*widths_source
            + 0.5*(source_y[:-1]+source_x[:-1]*slopes_source)*widths_source**2
            + slopes_source*widths_source**3/3.0
        )
        photon_cdf = np.r_[0.0,np.cumsum(photon_segment)]
        photon_total = float(photon_cdf[-1])
        if not np.isfinite(photon_total) or photon_total <= 0:
            raise ValueError("laser source profile has zero photon-flux integral")
        photon_cdf /= photon_total
        cdf_unique, reverse_indices = np.unique(photon_cdf[::-1], return_index=True)
        cdf_indices = photon_cdf.size - 1 - reverse_indices
        cdf_order = np.argsort(cdf_unique)
        cdf_unique, cdf_indices = cdf_unique[cdf_order], cdf_indices[cdf_order]
        if cdf_unique.size < 2:
            raise ValueError("laser source profile has insufficient non-zero photon-flux support")
        qnodes, qweights = np.polynomial.legendre.leggauss(order)
        source_nodes = np.interp(0.5*(qnodes+1.0),cdf_unique,source_x[cdf_indices])
        source_weights = 0.5*qweights
    if uncertainty is not None and covariance is not None:
        raise ValueError("supply measurement_uncertainty or measurement_covariance, not both")
    if uncertainty is not None:
        sigma = _real_vector(uncertainty, "measurement_uncertainty")
        if sigma.shape != y.shape or np.any(sigma <= 0):
            raise ValueError("measurement_uncertainty must be positive and match the spectrum")
        total_covariance = np.diag(sigma**2)
        noise = "supplied_pointwise_measurement_uncertainty"
    elif covariance is not None:
        total_covariance = np.asarray(covariance, dtype=float)
        noise = "supplied_full_spectral_covariance"
    else:
        total_covariance = None
        noise = "unweighted_no_measurement_uncertainty_supplied"

    if model_discrepancy_covariance is not None:
        discrepancy = np.asarray(model_discrepancy_covariance, dtype=float)
        if (discrepancy.shape != (x.size, x.size)
                or np.any(~np.isfinite(discrepancy))
                or not np.allclose(discrepancy, discrepancy.T, rtol=1e-10, atol=1e-13)):
            raise ValueError("model_discrepancy_covariance must be finite, symmetric and wavelength-sized")
        try:
            np.linalg.cholesky(discrepancy)
        except np.linalg.LinAlgError as exc:
            raise ValueError("model_discrepancy_covariance must be positive definite") from exc
        total_covariance = discrepancy.copy() if total_covariance is None else total_covariance + discrepancy
        noise = "measurement_plus_model_discrepancy_covariance" if uncertainty is not None or covariance is not None else "model_discrepancy_covariance_only"

    if total_covariance is not None:
        if (total_covariance.shape != (x.size, x.size)
                or np.any(~np.isfinite(total_covariance))
                or not np.allclose(total_covariance, total_covariance.T, rtol=1e-10, atol=1e-13)):
            raise ValueError("combined spectral covariance must be finite, symmetric and wavelength-sized")
        try:
            chol = np.linalg.cholesky(total_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("combined spectral covariance must be positive definite") from exc
        whiten = lambda z: np.linalg.solve(chol, np.asarray(z))
    else:
        whiten = lambda z: np.asarray(z)
    basis = _background_design(x, bg_model, degree=bg_degree, interior_knots=bg_knots, templates=bg_templates)
    if response.shape != (x.size, x.size) or np.any(~np.isfinite(response)) or np.any(response < 0) or not np.allclose(response.sum(axis=0), 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError("instrument_response must be a measured non-negative column-normalized square matrix")
    if bounds is None:
        lo = np.r_[1e-4, -0.95*_C, 1.500001] if model == "kappa" else np.array([1e-4, -0.95*_C])
        hi = np.r_[2e6, 0.95*_C, 100.0] if model == "kappa" else np.array([2e6, 0.95*_C])
    else:
        lo, hi = (np.asarray(v, dtype=float) for v in bounds)
    if lo.shape != p0.shape or hi.shape != p0.shape or np.any(lo >= hi) or np.any(p0 < lo) or np.any(p0 > hi):
        raise ValueError("physical_bounds must match physical_initial and contain the initial values")
    q = 2*np.sin(angle/2)
    def shape(p):
        edges = _wavelength_edges(x)
        widths = np.diff(edges)
        if model == "kappa":
            te, flow, kap = p
            center = laser*(1-q*flow/_C)
            sigma_nm = laser*2.0*np.sin(angle/2)*np.sqrt(te/_E_REST_EV)
            df = 2*kap-1
            scale = sigma_nm*np.sqrt((df-2)/df)
            from scipy.special import stdtr
            probability = stdtr(df,(edges[1:]-center)/scale)-stdtr(df,(edges[:-1]-center)/scale)
            intrinsic = np.maximum(probability,0.0)/widths
        else:
            # Evaluate each incident wavelength with its own exact recoil and
            # polarized Klein-Nishina kernel. Integrate each scattered finite
            # detector bin before applying the measured response operator.
            output_nodes, output_weights = np.polynomial.legendre.leggauss(8)
            half_width = 0.5*widths
            midpoint = 0.5*(edges[1:]+edges[:-1])
            scattered_wavelength_nodes = (
                midpoint[:,None]+half_width[:,None]*output_nodes[None,:]
            ).ravel()
            incident_nodes = [(laser,1.0)] if source_nodes is None else zip(source_nodes,source_weights)
            combined = np.zeros(scattered_wavelength_nodes.size,dtype=float)
            total_power_weight = 0.0
            for incident_laser_nm, photon_weight in incident_nodes:
                physical = relativistic_maxwell_juttner_spectrum(
                    scattered_wavelength_nodes, float(incident_laser_nm), angle,
                    float(p[0]), flow_projection_m_s=float(p[1]),
                    incident_polarization=np.asarray(polarization,dtype=float),
                    radial_order=radial_order, angular_order=angular_order,
                    maximum_recoil_correction_fraction=recoil_limit,
                    include_compton_recoil=recoil, require_full_spectrum=False,
                )
                cross_section = float(physical["effective_differential_cross_section_m2_sr"])
                captured = float(physical["captured_spectral_probability"])
                component_weight = float(photon_weight)*cross_section*captured
                photon_pdf = np.asarray(physical["spectral_density_per_nm"],dtype=float)
                power_pdf = photon_pdf/scattered_wavelength_nodes
                combined += component_weight*power_pdf
                bin_power = float(np.sum(
                    power_pdf.reshape(x.size,output_weights.size)
                    *output_weights[None,:]*half_width[:,None]
                ))
                total_power_weight += component_weight*bin_power
            if not np.isfinite(total_power_weight) or total_power_weight<=0:
                raise ValueError("source-convolved relativistic Thomson spectrum has zero captured scattering power")
            intrinsic = 0.5*(combined/total_power_weight).reshape(
                x.size,output_weights.size
            )@output_weights
        return (response@(intrinsic*widths))/widths
    initial_shape = shape(p0)
    linear = np.linalg.lstsq(whiten(np.column_stack((initial_shape,basis))),whiten(y),rcond=None)[0]
    linear[0] = max(float(linear[0]), np.finfo(float).eps)
    pinit = np.r_[p0, linear]
    lower = np.r_[lo, 0.0, np.full(basis.shape[1], -np.inf)]
    upper = np.r_[hi, np.inf, np.full(basis.shape[1], np.inf)]
    def predict(p):
        return p[nphys]*shape(p[:nphys])+basis@p[nphys+1:]
    def residual(p):
        return whiten(predict(p)-y)
    fit = least_squares(residual,pinit,bounds=(lower,upper),x_scale="jac",method="trf",max_nfev=int(max_nfev))
    if not fit.success or np.any(~np.isfinite(fit.x)):
        raise ValueError("joint kinetic Thomson/background optimizer failed: "+str(fit.message))
    jac = np.asarray(fit.jac,dtype=float)
    column_norms = np.linalg.norm(jac, axis=0)
    scaled_jac = np.divide(jac, column_norms[None, :],
                           out=np.zeros_like(jac),
                           where=column_norms[None, :] > np.finfo(float).tiny)
    singular = np.linalg.svd(scaled_jac,compute_uv=False)
    tol = np.finfo(float).eps*max(scaled_jac.shape)*(singular[0] if singular.size else 0.0)
    rank = int(np.count_nonzero(singular>tol))
    cond = float(singular[0]/singular[-1]) if singular.size and singular[-1]>0 else float("inf")
    if rank < fit.x.size or not np.isfinite(cond) or cond > 1e12:
        raise ValueError(f"joint physical/background fit is non-identifiable (rank {rank}/{fit.x.size}, condition={cond})")
    dof = max(1,y.size-fit.x.size)
    joint_cov = np.linalg.pinv(jac.T@jac,rcond=1e-12)
    if noise == "unweighted_no_measurement_uncertainty_supplied":
        joint_cov *= float(fit.fun@fit.fun/dof)
    background = basis@fit.x[nphys+1:]
    fitted = predict(fit.x)
    if model == "kappa":
        theta_e = float(fit.x[0] / _E_REST_EV)
        beta_flow = float(abs(fit.x[1]) / _C)
        if theta_e >= 0.01 or beta_flow >= 0.1:
            raise ValueError("non-relativistic Kappa model rejected by its declared theta_e < 0.01 and |v|/c < 0.1 screening policy")
    else:
        theta_e = float(fit.x[0] / _E_REST_EV)
        beta_flow = float(abs(fit.x[1]) / _C)
    return {
        "physical_model": model, "physical_parameters": fit.x[:nphys].copy(),
        "physical_parameter_names": ["electron_temperature_eV","electron_velocity_projection_m_s"]+(["kappa_index"] if model=="kappa" else []),
        "amplitude": float(fit.x[nphys]), "background_model": bg_model,
        "background_coefficients": fit.x[nphys+1:].copy(),
        "fitted_thomson_spectrum": fitted-background, "fitted_background": background,
        "fitted_spectrum": fitted, "residual": y-fitted,
        "joint_parameter_covariance": joint_cov,
        "physical_parameter_covariance": joint_cov[:nphys,:nphys],
        "physical_background_cross_covariance": joint_cov[:nphys,nphys+1:],
        "joint_parameter_order": ["electron_temperature_eV","electron_velocity_projection_m_s"]+(["kappa_index"] if model=="kappa" else [])+["spectral_amplitude"]+[f"background_coefficient_{i}" for i in range(basis.shape[1])],
        "jacobian_rank": rank, "jacobian_parameter_count": int(fit.x.size),
        "jacobian_condition_number": cond, "optimizer_success": bool(fit.success),
        "noise_model": noise,
        "model_discrepancy_covariance_included": model_discrepancy_covariance is not None,
        "model_discrepancy_covariance_semantics": "researcher_supplied_independent_additive_spectral_covariance; cross-covariance with measurement noise is assumed zero" if model_discrepancy_covariance is not None else "not_supplied",
        "covariance_status": "residual_scaled_unweighted_joint_covariance_not_measurement_uncertainty" if total_covariance is None else "local_joint_GLS_covariance_conditional_on_combined_measurement_and_model_discrepancy_covariance",
        "absolute_density_inferred": False, "theta_e": theta_e, "bulk_flow_beta": beta_flow,
        "recoil_included": bool(recoil) if model=="relativistic_maxwell_juttner" else False,
        "cross_section_model": ("polarized_single_scattering_Klein_Nishina" if recoil else "polarized_elastic_Thomson") if model=="relativistic_maxwell_juttner" else "isotropic_finite_variance_Kappa_projection",
        "laser_source_profile_used": source_nodes is not None,
        "laser_source_profile_convolution": (
            "piecewise_linear_spectral_power_to_photon_flux_times_scattered_photon_energy_with_wavelength_resolved_recoil_and_Klein_Nishina_cross_section"
            if source_nodes is not None else "monochromatic_incident_laser"
        ),
        "laser_source_quadrature_nodes": 0 if source_nodes is None else int(source_nodes.size),
        "laser_source_quadrature_wavelength_nm": [] if source_nodes is None else source_nodes.tolist(),
        "experimental_validation": "not_performed"
    }


# Public canonical name resolves to the full joint-covariance implementation.
fit_noncollective_kinetic_thomson_with_background = fit_noncollective_kinetic_thomson_with_joint_background
