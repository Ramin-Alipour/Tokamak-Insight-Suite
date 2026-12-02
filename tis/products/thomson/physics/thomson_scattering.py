"""Physical Thomson-scattering primitives used by measured-spectrum inference.

The analysis input is measured diagnostic spectra supplied in user-prepared
calibrated wavelength/intensity coordinates. This module contains physical
cross-section and absolute-density relations; it does not accept pre-derived
electron-density or electron-temperature profile samples.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid

def _covariance_is_positive_semidefinite(covariance, *, rtol=1e-10):
    """Check PSD after scaling to a dimensionless correlation matrix.

    Raw covariance eigenvalues are unsafe when a joint matrix mixes quantities
    with very different units, such as density in m^-3 and temperature in eV.
    """
    matrix = np.asarray(covariance, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.all(np.isfinite(matrix)):
        return False
    # Covariance matrices must be symmetric. eigvalsh assumes Hermitian input
    # and can otherwise accept an asymmetric matrix by reading one triangle.
    matrix_scale = float(np.max(np.abs(matrix)))
    if matrix_scale > 0.0 and float(np.max(np.abs(matrix - matrix.T))) > float(rtol) * matrix_scale:
        return False
    diagonal = np.diag(matrix)
    if np.any(diagonal < 0.0):
        return False
    standard = np.sqrt(diagonal)
    positive = np.flatnonzero(standard > 0.0)
    zero = np.flatnonzero(standard == 0.0)
    if zero.size and np.any(matrix[zero, :] != 0.0):
        return False
    correlation = np.zeros_like(matrix)
    if positive.size:
        scale = np.outer(standard[positive], standard[positive])
        correlation[np.ix_(positive, positive)] = matrix[np.ix_(positive, positive)] / scale
    eigenvalues = np.linalg.eigvalsh(correlation)
    return bool(float(np.min(eigenvalues)) >= -float(rtol))

# Exact SI constants used by the stationary-electron Compton recoil diagnostic.
_PLANCK_CONSTANT_J_S = 6.62607015e-34
_SPEED_OF_LIGHT_M_S = 299792458.0
_ELECTRON_REST_ENERGY_EV = 510998.95069
_COMPTON_WAVELENGTH_NM = (
    _PLANCK_CONSTANT_J_S * _SPEED_OF_LIGHT_M_S
    / (_ELECTRON_REST_ENERGY_EV * 1.602176634e-19) * 1e9
)


def thomson_compton_recoil_diagnostic(laser_wavelength_nm, scattering_angle_rad):
    """Quantify the stationary-electron Compton recoil scale for an optical TS geometry.

    The exact Compton relation is Δλ = λ_C (1 - cos θ).  The dimensionless
    recoil parameter x = Δλ/λ_0 also equals (E_γ/m_e c²)(1-cos θ), and the
    scattered-photon energy ratio for a stationary electron is E'/E = 1/(1+x).
    This is a regime diagnostic only: it is not a moving-electron spectral
    kernel and must not be used to add recoil to a thermal Thomson fit.
    """
    wavelength = _positive_finite_scalar(laser_wavelength_nm, "laser_wavelength_nm")
    angle = _positive_finite_scalar(scattering_angle_rad, "scattering_angle_rad")
    if angle >= np.pi:
        raise ValueError("scattering_angle_rad must lie strictly between 0 and pi")
    one_minus_cosine = 1.0 - float(np.cos(angle))
    shift_nm = _COMPTON_WAVELENGTH_NM * one_minus_cosine
    recoil_parameter = shift_nm / wavelength
    photon_energy_ev = (_PLANCK_CONSTANT_J_S * _SPEED_OF_LIGHT_M_S
                        / (wavelength * 1e-9) / 1.602176634e-19)
    return {
        "laser_wavelength_nm": wavelength,
        "scattering_angle_rad": angle,
        "photon_energy_eV": float(photon_energy_ev),
        "compton_wavelength_shift_nm_stationary_electron": float(shift_nm),
        "dimensionless_recoil_parameter": float(recoil_parameter),
        "stationary_electron_scattered_to_incident_photon_energy_ratio": float(1.0 / (1.0 + recoil_parameter)),
        "physical_scope": "stationary_free_electron_kinematic_reference_only_not_a_thermal_or_bulk_velocity_spectrum",
        "equation": "Delta_lambda = h/(m_e*c) * (1 - cos(theta)); x = Delta_lambda/lambda_0; E_prime/E = 1/(1+x)",
    }


# Classical Thomson-scattering differential cross-section and calibrated-power density inversion.
_ELECTRON_CLASSICAL_RADIUS_M = 2.8179403262e-15


def _positive_finite_scalar(value, name: str, *, allow_zero: bool = False) -> float:
    """Validate a finite real scalar, rejecting booleans and numeric strings."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result) or (result < 0 if allow_zero else result <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return result


def thomson_differential_cross_section_m2_sr(scattering_angle_rad: float, *, incident_polarization_vector=None, incident_direction_vector=None, scattered_direction_vector=None) -> float:
    """Thomson differential cross-section in m^2 sr^-1.

    Without vectors, use the unpolarized result. With both vectors, calculate
    the polarization-dependent result summed over unanalysed outgoing states.
    """
    theta = _positive_finite_scalar(scattering_angle_rad, "scattering_angle_rad")
    if theta >= np.pi:
        raise ValueError("scattering_angle_rad must lie strictly between 0 and pi")
    if incident_polarization_vector is None and incident_direction_vector is None and scattered_direction_vector is None:
        return float(0.5 * _ELECTRON_CLASSICAL_RADIUS_M**2 * (1.0 + np.cos(theta)**2))
    if any(v is None for v in (incident_polarization_vector, incident_direction_vector, scattered_direction_vector)):
        raise ValueError("incident polarization, incident direction and scattered direction vectors must be supplied together")
    eps = np.asarray(incident_polarization_vector, dtype=float)
    incident = np.asarray(incident_direction_vector, dtype=float)
    direction = np.asarray(scattered_direction_vector, dtype=float)
    if any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (eps,incident,direction)):
        raise ValueError("polarization and beam-direction inputs must be finite 3-vectors")
    eps_norm = float(np.linalg.norm(eps)); incident_norm=float(np.linalg.norm(incident)); direction_norm = float(np.linalg.norm(direction))
    if eps_norm <= 0 or incident_norm <= 0 or direction_norm <= 0:
        raise ValueError("polarization and beam-direction vectors must be nonzero")
    eps = eps/eps_norm; incident=incident/incident_norm; direction = direction/direction_norm
    if abs(float(np.dot(eps,incident))) > 1e-6:
        raise ValueError("incident polarization must be perpendicular to the incident beam direction")
    geometric_angle=float(np.arccos(np.clip(np.dot(incident,direction),-1.0,1.0)))
    if abs(geometric_angle-theta)>1e-5:
        raise ValueError("scattering_angle_rad is inconsistent with the supplied beam-direction vectors")
    factor = max(0.0, 1.0-float(np.dot(direction, eps))**2)
    return float(_ELECTRON_CLASSICAL_RADIUS_M**2*factor)


def density_from_thomson_scattered_power(
    scattered_power_W,
    incident_power_W,
    interaction_length_m,
    scattering_angle_rad,
    collection_solid_angle_sr,
    *,
    optical_efficiency=None,
    scattered_power_uncertainty_W=None,
    incident_power_uncertainty_W=None,
    interaction_length_uncertainty_m=None,
    scattering_angle_uncertainty_rad=None,
    collection_solid_angle_uncertainty_sr=None,
    optical_efficiency_uncertainty=None,
    incident_polarization_vector=None,
    incident_direction_vector=None,
    scattered_direction_vector=None,
    polarization_factor_uncertainty=None,
    relative_input_covariance=None,
    effective_differential_cross_section_m2_sr=None,
    effective_differential_cross_section_uncertainty_m2_sr=None,
    power_cross_section_relative_covariance=None,
):
    """Infer path-averaged density from absolutely calibrated collected power.

    scattered_power_W is the wavelength-integrated Thomson power at the same
    calibrated measurement plane to which optical_efficiency refers.
    incident_power_W is the laser power in the plasma interaction volume;
    interaction_length_m is the effective illuminated plasma path length;
    collection_solid_angle_sr is the solid angle subtended by the collection
    optics at the scattering volume; and optical_efficiency is the end-to-end
    fraction of power scattered into that solid angle that reaches the
    calibrated measurement plane. Do not include the same throughput loss
    both in scattered_power_W and again in optical_efficiency.

    P_s = n_e P_i L (d sigma_eff/d Omega) DeltaOmega eta. The result is the
    interaction-length-averaged effective density, not a local density unless
    the density and collection kernel are uniform along the sightline. The
    cross-section is either the stationary-electron polarized Thomson value
    or a model-supplied velocity-averaged relativistic value.
    """
    ps = _positive_finite_scalar(scattered_power_W, "scattered_power_W", allow_zero=True)
    pi = _positive_finite_scalar(incident_power_W, "incident_power_W")
    length = _positive_finite_scalar(interaction_length_m, "interaction_length_m")
    theta = _positive_finite_scalar(scattering_angle_rad, "scattering_angle_rad")
    if theta >= np.pi:
        raise ValueError("scattering_angle_rad must lie strictly between 0 and pi")
    omega = _positive_finite_scalar(collection_solid_angle_sr, "collection_solid_angle_sr")
    if optical_efficiency is None:
        raise ValueError(
            "optical_efficiency must be supplied explicitly; perfect collection efficiency is not assumed"
        )
    eta = _positive_finite_scalar(optical_efficiency, "optical_efficiency")
    if eta > 1.0:
        raise ValueError("optical_efficiency must not exceed 1")
    if effective_differential_cross_section_m2_sr is None:
        if power_cross_section_relative_covariance is not None:
            raise ValueError("power_cross_section_relative_covariance requires an effective differential cross-section")
        if effective_differential_cross_section_uncertainty_m2_sr is not None:
            raise ValueError(
                "effective_differential_cross_section_uncertainty_m2_sr requires an effective cross-section value"
            )
        dsigma = thomson_differential_cross_section_m2_sr(
            theta, incident_polarization_vector=incident_polarization_vector,
            incident_direction_vector=incident_direction_vector,
            scattered_direction_vector=scattered_direction_vector,
        )
    else:
        dsigma = _positive_finite_scalar(
            effective_differential_cross_section_m2_sr,
            "effective_differential_cross_section_m2_sr",
        )
        if scattering_angle_uncertainty_rad is not None or polarization_factor_uncertainty is not None:
            raise ValueError(
                "For a supplied effective relativistic cross-section, propagate angle/polarization "
                "uncertainty through effective_differential_cross_section_uncertainty_m2_sr instead."
            )
    if dsigma <= 0:
        raise ValueError("The supplied polarization/collection geometry has zero Thomson differential cross-section")
    density = ps / (pi * length * dsigma * omega * eta)
    model_power = density * pi * length * dsigma * omega * eta

    rel_variance = 0.0
    uncertainty_supplied = False
    scattering_angle_relative_sensitivity = None
    if relative_input_covariance is not None:
        covariance_raw = np.asarray(relative_input_covariance)
        if covariance_raw.dtype.kind not in "iuf":
            raise ValueError("relative_input_covariance must contain real numeric values, not booleans or strings")
        covariance = covariance_raw.astype(float, copy=False)
        if covariance.shape != (6, 6) or not np.all(np.isfinite(covariance)):
            raise ValueError("relative_input_covariance must be a finite 6x6 matrix")
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=0.0):
            raise ValueError("relative_input_covariance must be symmetric")
        if not _covariance_is_positive_semidefinite(covariance):
            raise ValueError("relative_input_covariance must be positive semidefinite")
        if any(v is not None for v in (incident_power_uncertainty_W,
                interaction_length_uncertainty_m, collection_solid_angle_uncertainty_sr,
                optical_efficiency_uncertainty, polarization_factor_uncertainty)):
            raise ValueError("Use relative_input_covariance instead of separate scalar optical-factor uncertainties; do not double-count uncertainty inputs")
        gradient = np.array([1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
        covariance = covariance.copy()
        cross_covariance = (
            None if power_cross_section_relative_covariance is None
            else float(power_cross_section_relative_covariance)
        )
        if cross_covariance is not None and not np.isfinite(cross_covariance):
            raise ValueError("power_cross_section_relative_covariance must be finite")
        if cross_covariance is not None and abs(cross_covariance) > 0.0 and ps <= 0.0:
            raise ValueError("power_cross_section_relative_covariance requires positive fitted scattered power")
        if cross_covariance is not None and abs(cross_covariance) > 0.0 and scattered_power_uncertainty_W is not None:
            if not np.allclose(covariance[0, :], 0.0, rtol=0.0, atol=1e-14) or not np.allclose(
                covariance[:, 0], 0.0, rtol=0.0, atol=1e-14
            ):
                raise ValueError(
                    "A separate scattered_power_uncertainty_W can be combined with fitted "
                    "power/cross-section covariance only when the supplied covariance has a zero power row and column."
                )
            sigma_power = _positive_finite_scalar(
                scattered_power_uncertainty_W, "scattered_power_uncertainty_W", allow_zero=True
            )
            if ps <= 0.0 and sigma_power > 0.0:
                raise ValueError("relative scattered-power covariance requires positive scattered_power_W")
            if ps > 0.0:
                covariance[0, 0] += (sigma_power / ps) ** 2
            scattered_power_uncertainty_W = None
        if cross_covariance is not None:
            covariance[0, 5] += cross_covariance
            covariance[5, 0] += cross_covariance
        if effective_differential_cross_section_uncertainty_m2_sr is not None:
            sigma_cross_section = _positive_finite_scalar(
                effective_differential_cross_section_uncertainty_m2_sr,
                "effective_differential_cross_section_uncertainty_m2_sr",
                allow_zero=True,
            )
            covariance[5, 5] += (sigma_cross_section / dsigma) ** 2
            uncertainty_supplied = True
        if cross_covariance is not None and abs(cross_covariance) > 0.0 and covariance[0, 0] <= 0.0:
            raise ValueError(
                "power/cross-section covariance requires a nonzero power variance in the supplied or fitted density covariance."
            )
        if not _covariance_is_positive_semidefinite(covariance):
            raise ValueError("combined density covariance is not positive semidefinite after adding fitted power/cross-section covariance")
        rel_variance = float(gradient @ covariance @ gradient)
        if scattered_power_uncertainty_W is not None:
            # A zero first row/column declares that measured-power uncertainty
            # is supplied separately (e.g. by joint spectral GLS or response MC).
            if not np.allclose(covariance[0, :], 0.0, rtol=0.0, atol=1e-14) or not np.allclose(
                covariance[:, 0], 0.0, rtol=0.0, atol=1e-14
            ):
                raise ValueError(
                    "scattered_power_uncertainty_W may accompany relative_input_covariance "
                    "only when its first row and column are zero; otherwise power uncertainty "
                    "would be double-counted."
                )
            sigma_power = _positive_finite_scalar(
                scattered_power_uncertainty_W, "scattered_power_uncertainty_W", allow_zero=True
            )
            if ps > 0.0:
                rel_variance += (sigma_power / ps) ** 2
        if rel_variance < -1e-12:
            raise ValueError("relative_input_covariance produced a negative propagated variance")
        rel_variance = max(0.0, rel_variance)
        uncertainty_supplied = True
    inputs = (
        ("scattered_power_uncertainty_W", scattered_power_uncertainty_W, ps),
        ("incident_power_uncertainty_W", incident_power_uncertainty_W, pi),
        ("interaction_length_uncertainty_m", interaction_length_uncertainty_m, length),
        ("collection_solid_angle_uncertainty_sr", collection_solid_angle_uncertainty_sr, omega),
        ("optical_efficiency_uncertainty", optical_efficiency_uncertainty, eta),
    )
    for name, uncertainty, nominal in inputs:
        if uncertainty is None:
            continue
        sigma = _positive_finite_scalar(uncertainty, name, allow_zero=True)
        uncertainty_supplied = True
        if nominal == 0.0:
            if sigma > 0.0:
                raise ValueError(f"{name} cannot be propagated relative to a zero nominal value")
        else:
            rel_variance += (sigma / nominal) ** 2
    if power_cross_section_relative_covariance is not None and relative_input_covariance is None:
        covariance_term = float(power_cross_section_relative_covariance)
        if not np.isfinite(covariance_term):
            raise ValueError("power_cross_section_relative_covariance must be finite")
        rel_variance -= 2.0 * covariance_term
        uncertainty_supplied = True
    if effective_differential_cross_section_uncertainty_m2_sr is not None and relative_input_covariance is None:
        sigma_cross_section = _positive_finite_scalar(
            effective_differential_cross_section_uncertainty_m2_sr,
            "effective_differential_cross_section_uncertainty_m2_sr",
            allow_zero=True,
        )
        uncertainty_supplied = True
        rel_variance += (sigma_cross_section / dsigma) ** 2
    if polarization_factor_uncertainty is not None:
        sigma_pol = _positive_finite_scalar(polarization_factor_uncertainty, "polarization_factor_uncertainty", allow_zero=True)
        if incident_polarization_vector is None or dsigma <= 0:
            raise ValueError("polarization-factor uncertainty requires a nonzero polarization-dependent cross-section")
        polarization_factor = dsigma/(_ELECTRON_CLASSICAL_RADIUS_M**2)
        if polarization_factor <= 0:
            raise ValueError("polarization factor must be positive to propagate its uncertainty")
        uncertainty_supplied = True
        rel_variance += (sigma_pol/polarization_factor)**2
    if scattering_angle_uncertainty_rad is not None:
        sigma_theta = _positive_finite_scalar(
            scattering_angle_uncertainty_rad, "scattering_angle_uncertainty_rad", allow_zero=True
        )
        uncertainty_supplied = True
        if incident_polarization_vector is None:
            scattering_angle_relative_sensitivity = (
                2.0 * np.sin(theta) * np.cos(theta) / (1.0 + np.cos(theta) ** 2)
            )
        else:
            # A scalar angle uncertainty at fixed incident beam and polarization
            # corresponds to rotating the scattered direction in its nominal
            # scattering plane. Differentiate the polarized Thomson factor
            # F = 1 - (k_s . epsilon_i)^2 along that angular coordinate.
            eps = np.asarray(incident_polarization_vector, dtype=float)
            incident = np.asarray(incident_direction_vector, dtype=float)
            scattered = np.asarray(scattered_direction_vector, dtype=float)
            eps = eps / np.linalg.norm(eps)
            incident = incident / np.linalg.norm(incident)
            scattered = scattered / np.linalg.norm(scattered)
            cosine = float(np.clip(np.dot(incident, scattered), -1.0, 1.0))
            sine = float(np.sqrt(max(0.0, 1.0 - cosine * cosine)))
            factor = dsigma / (_ELECTRON_CLASSICAL_RADIUS_M ** 2)
            if sine <= 1e-12:
                scattering_angle_relative_sensitivity = 0.0
            else:
                tangent = (scattered - cosine * incident) / sine
                direction_derivative = -sine * incident + cosine * tangent
                polarization_projection = float(np.dot(scattered, eps))
                projection_derivative = float(np.dot(direction_derivative, eps))
                factor_derivative = -2.0 * polarization_projection * projection_derivative
                scattering_angle_relative_sensitivity = -factor_derivative / factor
        rel_variance += (scattering_angle_relative_sensitivity * sigma_theta) ** 2

    if rel_variance < -1e-12:
        raise ValueError("density uncertainty propagation produced a negative relative variance")
    rel_variance = max(0.0, rel_variance)

    return {
        "electron_density_m3": float(density),
        "electron_density_uncertainty_m3": float(density * np.sqrt(rel_variance)) if uncertainty_supplied else None,
        "model_scattered_power_W": float(model_power),
        "differential_cross_section_m2_sr": float(dsigma),
        "scattering_angle_relative_sensitivity": (
            None if scattering_angle_relative_sensitivity is None
            else float(scattering_angle_relative_sensitivity)
        ),
        "assumptions": [
            "Absolutely calibrated scattered and incident laser power.",
            "Optically thin, single-scattering Thomson relation; polarization dependence is included through supplied incident-polarization geometry or a model-supplied effective cross-section. The unpolarized stationary-electron cross-section is used only when neither is supplied.",
            "The returned density is the interaction-length-averaged effective density; it equals a local density only when density is uniform along the scattering path.",
            "A model-supplied effective differential cross-section may be used when relativistic electron kinematics and polarization are integrated over the electron distribution.",
            "Collection solid angle and optical efficiency describe the actual collection path.",
        ],
        "density_interpretation": "interaction_length_averaged_effective_density",
        "uncertainty_model": ("First-order propagation with a supplied 6x6 relative covariance matrix for scattered power, incident power, interaction length, collection solid angle, optical efficiency and differential-cross-section factor; independent effective-cross-section model uncertainty and fitted power/cross-section covariance are added internally." if relative_input_covariance is not None else "Optional first-order independent-input propagation, including effective differential-cross-section model uncertainty and fitted power/cross-section covariance when supplied; unprovided covariance and model discrepancy are not included."),
    }


def infer_thomson_channel_path_averaged_densities(
    scattered_power_W,
    path_coordinate_m,
    incident_power_profile_W,
    differential_cross_section_profile_m2_sr,
    collection_solid_angle_profile_sr,
    optical_efficiency_profile,
    *,
    joint_input_covariance=None,
):
    """Infer channel-resolved optical-kernel-weighted Thomson densities.

    Each channel j obeys P_s,j = integral n_e,j(s) K_j(s) ds, where
    K_j=P_i,j (d sigma_j/d Omega) DeltaOmega_j eta_j. One integrated
    power returns one weighted path average per channel, not a pointwise
    density profile. The optional joint covariance is ordered as all channel
    powers followed by channel-major blocks of the four path profiles
    (incident power, differential cross-section, solid angle, efficiency).
    It therefore retains cross-channel, cross-position and cross-factor terms.
    """
    raw_power = np.asarray(scattered_power_W)
    if raw_power.dtype.kind not in "iuf" or raw_power.ndim != 1 or raw_power.size < 1:
        raise ValueError("scattered_power_W must be a non-empty real channel vector")
    power = raw_power.astype(float, copy=False)
    if not np.all(np.isfinite(power)) or np.any(power < 0.0):
        raise ValueError("scattered_power_W must be finite and non-negative")
    n_channels = power.size

    path = np.asarray(path_coordinate_m, dtype=float)
    if path.ndim == 1:
        if path.size < 2 or not np.all(np.isfinite(path)) or np.any(np.diff(path) <= 0.0):
            raise ValueError("path_coordinate_m must be strictly increasing with at least two nodes")
        path = np.broadcast_to(path, (n_channels, path.size))
    elif path.ndim == 2:
        if path.shape[0] != n_channels or path.shape[1] < 2 or not np.all(np.isfinite(path)):
            raise ValueError("2-D path_coordinate_m must have shape (n_channels, n_path) and be finite")
        if np.any(np.diff(path, axis=1) <= 0.0):
            raise ValueError("each channel path coordinate must increase strictly")
    else:
        raise ValueError("path_coordinate_m must be a shared 1-D path or a channel-by-path matrix")
    n_path = path.shape[1]

    profile_values = []
    profile_names = (
        "incident_power_profile_W",
        "differential_cross_section_profile_m2_sr",
        "collection_solid_angle_profile_sr",
        "optical_efficiency_profile",
    )
    for name, value in zip(profile_names, (
        incident_power_profile_W,
        differential_cross_section_profile_m2_sr,
        collection_solid_angle_profile_sr,
        optical_efficiency_profile,
    )):
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw)):
            raise ValueError(f"{name} must contain finite real values")
        array = raw.astype(float, copy=False)
        if array.ndim == 1 and array.shape == (n_path,):
            array = np.broadcast_to(array, (n_channels, n_path))
        elif array.shape != (n_channels, n_path):
            raise ValueError(f"{name} must have shape (n_path,) or (n_channels, n_path)")
        profile_values.append(array)
    incident, cross_section, solid_angle, efficiency = profile_values
    if (np.any(incident <= 0.0) or np.any(cross_section <= 0.0)
            or np.any(solid_angle <= 0.0) or np.any(efficiency <= 0.0)
            or np.any(efficiency > 1.0)):
        raise ValueError("all optical sensitivity profiles must be positive and efficiency must not exceed one")

    kernel = incident * cross_section * solid_angle * efficiency
    weights = np.empty_like(path)
    weights[:, 0] = 0.5 * (path[:, 1] - path[:, 0])
    weights[:, -1] = 0.5 * (path[:, -1] - path[:, -2])
    if n_path > 2:
        weights[:, 1:-1] = 0.5 * (path[:, 2:] - path[:, :-2])
    denominator = np.sum(weights * kernel, axis=1)
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0.0):
        raise ValueError("every channel must have positive finite path-integrated optical sensitivity")
    density = power / denominator

    covariance = None
    density_covariance = None
    density_uncertainty = None
    jacobian = np.zeros((n_channels, n_channels + 4 * n_channels * n_path))
    jacobian[np.arange(n_channels), np.arange(n_channels)] = 1.0 / denominator
    for channel in range(n_channels):
        factors = (incident[channel], cross_section[channel], solid_angle[channel], efficiency[channel])
        for factor_index, _factor in enumerate(factors):
            other_product = np.ones(n_path)
            for other_index, other in enumerate(factors):
                if other_index != factor_index:
                    other_product *= other
            start = n_channels + (channel * 4 + factor_index) * n_path
            jacobian[channel, start:start+n_path] = (
                -power[channel] / denominator[channel]**2
                * weights[channel] * other_product
            )

    if joint_input_covariance is not None:
        raw_covariance = np.asarray(joint_input_covariance)
        expected = n_channels + 4 * n_channels * n_path
        if raw_covariance.dtype.kind not in "iuf" or raw_covariance.shape != (expected, expected):
            raise ValueError(f"joint_input_covariance must be a real matrix with shape ({expected}, {expected})")
        covariance = raw_covariance.astype(float, copy=False)
        if not np.all(np.isfinite(covariance)):
            raise ValueError("joint_input_covariance must be finite")
        scale = max(float(np.max(np.abs(covariance))), np.finfo(float).tiny)
        if not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-12*scale):
            raise ValueError("joint_input_covariance must be symmetric")
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if float(eigenvalues.min()) < -1e-10 * max(float(np.max(np.abs(eigenvalues))), np.finfo(float).tiny):
            raise ValueError("joint_input_covariance must be positive semidefinite")
        density_covariance = jacobian @ covariance @ jacobian.T
        density_covariance = 0.5 * (density_covariance + density_covariance.T)
        if not np.all(np.isfinite(density_covariance)):
            raise ValueError("propagated channel-density covariance is not finite")
        density_uncertainty = np.sqrt(np.maximum(np.diag(density_covariance), 0.0))

    return {
        "electron_density_path_averaged_m3": density,
        "electron_density_path_averaged_uncertainty_m3": density_uncertainty,
        "electron_density_covariance_m6": density_covariance,
        "channel_count": int(n_channels),
        "path_coordinate_m": path.copy(),
        "path_integrated_sensitivity_W_m3": denominator,
        "normalized_path_weight": kernel / denominator[:, None],
        "density_interpretation": "one_measurement_kernel_weighted_path_average_per_channel; not_a_local_density_profile",
        "identifiability": {
            "status": "one_weighted_path_average_per_independent_channel_identifiable",
            "not_identifiable": ["unconstrained_pointwise_density_along_each_sightline"],
            "reason": "Each channel supplies one integrated power constraint. Multiple channels do not become independent radial samples unless their spatial response operators and geometry support that inversion.",
        },
        "equations": {
            "channel_power": "P_s,j = integral n_e,j(s) P_i,j(s) (d sigma_j/d Omega) DeltaOmega_j(s) eta_j(s) ds",
            "channel_density": "n_bar_e,j = P_s,j / integral[P_i,j(s) (d sigma_j/d Omega) DeltaOmega_j(s) eta_j(s)] ds",
            "covariance": "C_n = J C_input J^T, with J = partial(n_bar_e,channels)/partial(P_s,channels,optical_profiles)",
        },
        "covariance_order": (
            ["scattered_power_W[channel]", "then channel-major blocks of incident_power_profile_W, differential_cross_section_profile_m2_sr, collection_solid_angle_profile_sr, optical_efficiency_profile"]
            if covariance is not None else None
        ),
        "uncertainty_model": (
            "Full first-order joint-covariance propagation including cross-channel, cross-position and cross-optical-factor correlations."
            if covariance is not None else "No joint input covariance supplied; channel density covariance is unavailable."
        ),
    }


def infer_thomson_path_averaged_density(
    scattered_power_W,
    path_coordinate_m,
    incident_power_profile_W,
    differential_cross_section_profile_m2_sr,
    collection_solid_angle_profile_sr,
    optical_efficiency_profile,
    *,
    scattered_power_uncertainty_W=None,
    optical_profile_covariance=None,
    scattered_power_optical_profile_cross_covariance=None,
    joint_input_covariance=None,
):
    """Infer the measurement-kernel-weighted electron density along a sightline.

    This is the path-integrated single-scattering relation
        P_s = integral[n_e(s) P_i(s) (d sigma/d Omega)(s)
                       DeltaOmega(s) eta(s) ds].
    A scalar measured P_s identifies one weighted path average. A 1-D channel
    vector dispatches to the channel-resolved joint-Jacobian implementation.
    Neither mode identifies an arbitrary pointwise spatial density profile.
    The supplied path-dependent factors
    are fixed, already-characterized inputs; this routine does not calibrate
    an instrument or infer missing geometry/optical factors.

    All profile arrays are sampled at the same strictly increasing path
    coordinate. Cross-section units are m^2 sr^-1, solid angle is sr,
    path is m, and incident/scattered powers are W.
    """
    raw_scattered_power = np.asarray(scattered_power_W)
    if raw_scattered_power.ndim == 1:
        return infer_thomson_channel_path_averaged_densities(
            scattered_power_W, path_coordinate_m, incident_power_profile_W,
            differential_cross_section_profile_m2_sr, collection_solid_angle_profile_sr,
            optical_efficiency_profile, joint_input_covariance=joint_input_covariance,
        )
    if joint_input_covariance is not None:
        raise ValueError("joint_input_covariance is supported only for channel-vector scattered_power_W")
    ps = _positive_finite_scalar(scattered_power_W, "scattered_power_W", allow_zero=True)
    s = np.asarray(path_coordinate_m, dtype=float)
    if s.ndim != 1 or s.size < 2 or not np.all(np.isfinite(s)) or np.any(np.diff(s) <= 0):
        raise ValueError("path_coordinate_m must be a finite strictly increasing vector with at least two samples")
    profiles = {}
    for name, value in (
        ("incident_power_profile_W", incident_power_profile_W),
        ("differential_cross_section_profile_m2_sr", differential_cross_section_profile_m2_sr),
        ("collection_solid_angle_profile_sr", collection_solid_angle_profile_sr),
        ("optical_efficiency_profile", optical_efficiency_profile),
    ):
        arr = np.asarray(value, dtype=float)
        if arr.shape != s.shape or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite and match path_coordinate_m")
        profiles[name] = arr
    pi = profiles["incident_power_profile_W"]
    dsigma = profiles["differential_cross_section_profile_m2_sr"]
    omega = profiles["collection_solid_angle_profile_sr"]
    eta = profiles["optical_efficiency_profile"]
    if np.any(pi <= 0) or np.any(dsigma <= 0) or np.any(omega <= 0) or np.any(eta <= 0) or np.any(eta > 1):
        raise ValueError("incident power, cross-section, solid angle and efficiency must be positive; efficiency must not exceed one")
    kernel = pi * dsigma * omega * eta
    integrate = getattr(np, "trapezoid", None)
    if integrate is None:  # NumPy < 2.0
        integrate = trapezoid
    denominator = float(integrate(kernel, s))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("path-integrated optical sensitivity must be positive and finite")
    density = ps / denominator
    sigma_ps = None
    if scattered_power_uncertainty_W is not None:
        sigma_ps = _positive_finite_scalar(
            scattered_power_uncertainty_W, "scattered_power_uncertainty_W", allow_zero=True
        )
    profile_sigma = None
    profile_gradient = None
    profile_covariance = None
    if optical_profile_covariance is not None:
        n = s.size
        cov = np.asarray(optical_profile_covariance, dtype=float)
        if cov.shape != (4*n, 4*n) or not np.all(np.isfinite(cov)):
            raise ValueError("optical_profile_covariance must be finite and 4N x 4N")
        scale = max(float(np.max(np.abs(cov))), np.finfo(float).tiny)
        if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12*scale):
            raise ValueError("optical_profile_covariance must be symmetric")
        cov = 0.5*(cov+cov.T)
        sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
        if np.any(np.abs(cov[sd == 0.0, :]) > 1e-12*scale):
            raise ValueError("zero-variance profile entries cannot have covariance")
        corr = np.zeros_like(cov)
        ix = np.flatnonzero(sd > 0.0)
        if ix.size:
            corr[np.ix_(ix, ix)] = cov[np.ix_(ix, ix)] / np.outer(sd[ix], sd[ix])
        if np.linalg.eigvalsh(corr)[0] < -1e-10:
            raise ValueError("optical_profile_covariance must be positive semidefinite")
        dx = np.diff(s)
        w = np.r_[0.5*dx[0], 0.5*(dx[:-1]+dx[1:]), 0.5*dx[-1]]
        dden = np.concatenate([w*kernel/x for x in (pi, dsigma, omega, eta)])
        profile_gradient = -(density/denominator)*dden
        profile_covariance = cov
        profile_variance = float(profile_gradient @ cov @ profile_gradient)
        if profile_variance < -1e-10*density**2:
            raise ValueError("optical_profile_covariance gives negative variance")
        profile_sigma = float(np.sqrt(max(profile_variance, 0.0)))

    power_profile_cross = None
    if scattered_power_optical_profile_cross_covariance is not None:
        if sigma_ps is None or profile_covariance is None:
            raise ValueError(
                "scattered_power_optical_profile_cross_covariance requires both "
                "scattered_power_uncertainty_W and optical_profile_covariance"
            )
        power_profile_cross = np.asarray(
            scattered_power_optical_profile_cross_covariance, dtype=float
        )
        if power_profile_cross.shape != (4*s.size,) or not np.all(np.isfinite(power_profile_cross)):
            raise ValueError("scattered_power_optical_profile_cross_covariance must be a finite vector of length 4N")
        joint_covariance = np.block([
            [np.asarray([[sigma_ps**2]]), power_profile_cross[None, :]],
            [power_profile_cross[:, None], profile_covariance],
        ])
        joint_covariance = 0.5*(joint_covariance+joint_covariance.T)
        joint_eigenvalues = np.linalg.eigvalsh(joint_covariance)
        joint_scale = max(float(np.max(np.abs(joint_eigenvalues))), np.finfo(float).tiny)
        if joint_eigenvalues[0] < -1e-10*joint_scale:
            raise ValueError(
                "joint scattered-power/optical-profile covariance must be positive semidefinite"
            )

    variance = 0.0 if profile_sigma is None else profile_sigma**2
    if sigma_ps is not None:
        variance += (sigma_ps/denominator)**2
    if power_profile_cross is not None:
        variance += 2.0*(1.0/denominator)*float(profile_gradient @ power_profile_cross)
    if variance < -1e-10*density**2:
        raise ValueError("combined scattered-power/optical-profile covariance gives negative density variance")
    variance = max(variance, 0.0)
    uncertainty = np.sqrt(variance) if (sigma_ps is not None or profile_sigma is not None) else None
    return {
        "electron_density_path_averaged_m3": float(density),
        "electron_density_path_averaged_uncertainty_m3": (
            None if uncertainty is None else float(uncertainty)
        ),
        "electron_density_optical_profile_uncertainty_m3": profile_sigma,
        "path_integrated_sensitivity_W_m3": denominator,
        "path_coordinate_m": s.copy(),
        "normalized_path_weight": kernel / denominator,
        "path_weighting_model": "incident_power_times_differential_cross_section_times_collection_solid_angle_times_optical_efficiency",
        "density_interpretation": "measurement_kernel_weighted_path_average",
        "identifiability": {
            "status": "weighted_path_average_identifiable",
            "not_identifiable": ["arbitrary pointwise electron_density_profile_m3"],
            "reason": "One integrated power measurement constrains one weighted path integral; it cannot uniquely recover an unconstrained spatial density function.",
            "profile_reconstruction_requires": [
                "multiple independent spatially resolved scattering measurements or an explicitly parameterized density profile",
                "the corresponding spatial response/kernel and any cross-channel covariance",
            ],
        },
        "assumptions": [
            "Input scattered power and all path-dependent optical/geometry profiles are measured or independently characterized and already calibrated.",
            "Optically thin single scattering; no multiple-scattering contribution.",
            "The supplied path-dependent factors are fixed and are not calibrated or corrected by this function.",
        ],
        "optical_profile_covariance_order": (
            ["incident_power_profile_W", "differential_cross_section_profile_m2_sr",
             "collection_solid_angle_profile_sr", "optical_efficiency_profile"]
            if profile_sigma is not None else None
        ),
        "scattered_power_optical_profile_cross_covariance_supplied": power_profile_cross is not None,
        "uncertainty_model": (
            "First-order Jacobian propagation of full 4N x 4N optical-profile covariance, including cross-position and cross-factor correlations; scattered-power/profile cross-covariance is included when supplied."
            if profile_sigma is not None else
            "First-order propagation of scattered-power uncertainty only; optical-profile covariance is not included."
            if sigma_ps is not None else "No uncertainty supplied."
        ),
    }
