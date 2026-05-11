"""
FSO Attenuation models.

Primary model: Kim (2001) — wavelength-dependent q exponent.
Kruse model also provided as an alias.
"""


def _q_kim(visibility_km: float) -> float:
    """Kim (2001) size-distribution coefficient q."""
    if visibility_km > 50:
        return 1.6
    elif visibility_km > 6:
        return 1.3
    elif visibility_km > 1:
        return 0.16 * visibility_km + 0.34
    elif visibility_km > 0.5:
        return visibility_km - 0.5
    else:
        return 0.0


def kim_attenuation(visibility_km: float, wavelength_nm: float = 1550) -> float:
    """
    Atmospheric attenuation [dB/km] using the Kim model.

    γ = (3.91 / V) · (λ / 550) ^ (−q)

    Args:
        visibility_km:  Meteorological visibility in kilometres.
        wavelength_nm:  Operating wavelength in nanometres (default 1550 nm).

    Returns:
        Attenuation in dB/km. Returns inf when visibility ≤ 0.
    """
    if visibility_km <= 0:
        return float("inf")
    q = _q_kim(visibility_km)
    gamma = (3.91 / visibility_km) * ((wavelength_nm / 550) ** (-q))
    return gamma


def kruse_model(visibility_km: float, wavelength_nm: float = 1550) -> float:
    """Alias for kim_attenuation (backward compatibility)."""
    return kim_attenuation(visibility_km, wavelength_nm)


def kim_model(visibility_km: float, wavelength_nm: float = 1550) -> float:
    """Alias for kim_attenuation."""
    return kim_attenuation(visibility_km, wavelength_nm)