"""Physical, photometric, and commercial pricing models for cmdp-scope."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class TelescopeTier:
    """A commercial remote telescope aperture tier."""

    name: str
    aperture_m: float
    hourly_usd_dark: float
    qe_optics: float = 0.55
    obstruction_transmission: float = 0.85


DEFAULT_TIERS: Tuple[TelescopeTier, ...] = (
    TelescopeTier("idle", 0.00, 0.0),
    TelescopeTier("S", 0.15, 25.0),
    TelescopeTier("M", 0.43, 55.0),
    TelescopeTier("L", 0.61, 105.0),
)

DEFAULT_TAUS_MIN: Tuple[int, ...] = (10, 20, 30, 45, 60)


@dataclass(frozen=True)
class SchedulerConfig:
    """Complete physical, weather, MPC-linkage, and pricing configuration."""

    horizon: int = 28
    l_max: int = 5
    v_tgt: float = 22.0
    mu_dark: float = 21.6
    dmu_moon: float = 3.2
    efficiency: float = 0.65
    gamma_moon: float = 0.50
    p_unmasked: float = 0.92
    snr_thresh: float = 5.0
    snr_sigma: float = 1.2
    phi0: float = 2.4e9
    omega_ap_arcsec2: float = 9.7
    subframe_s: float = 120.0
    n_pix: float = 12.0
    read_noise_e: float = 5.0
    dark_current_e_s: float = 0.02
    p_clr: float = 0.72
    p_11: float = 0.80
    tiers: Sequence[TelescopeTier] = field(default_factory=lambda: DEFAULT_TIERS)
    taus_min: Sequence[int] = field(default_factory=lambda: DEFAULT_TAUS_MIN)

    def __post_init__(self) -> None:
        if not (0.0 < self.p_clr < 1.0):
            raise ValueError(f"p_clr must lie in (0, 1), got {self.p_clr}")
        if not (0.0 <= self.p_11 <= 1.0):
            raise ValueError(f"p_11 must lie in [0, 1], got {self.p_11}")
        p_00 = 1.0 - (self.p_clr * (1.0 - self.p_11)) / (1.0 - self.p_clr)
        if not (0.0 <= p_00 <= 1.0):
            raise ValueError(
                f"Infeasible Markov persistence: p_clr={self.p_clr}, p_11={self.p_11} -> p_00={p_00:.4f}"
            )
        if self.l_max < 1:
            raise ValueError("l_max must be >= 1")
        if self.horizon < 2:
            raise ValueError("horizon must be >= 2")

    @property
    def p_00(self) -> float:
        return 1.0 - (self.p_clr * (1.0 - self.p_11)) / (1.0 - self.p_clr)

    @property
    def weather_matrix(self) -> np.ndarray:
        p00 = self.p_00
        return np.array([[p00, 1.0 - p00], [1.0 - self.p_11, self.p_11]], dtype=np.float64)

    @property
    def actions(self) -> Tuple[Tuple[int, int], ...]:
        acts = [(0, 0)]
        for ti, tier in enumerate(self.tiers):
            if ti == 0 or tier.aperture_m <= 0.0:
                continue
            for tau in self.taus_min:
                if tau > 0:
                    acts.append((ti, int(tau)))
        return tuple(acts)


def moon_illum(t: int, period: int = 28) -> float:
    """Lunar illumination fraction f in [0, 1], with t=0 at new moon."""
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * t / period))


def action_cost(cfg: SchedulerConfig, tier_idx: int, tau_min: int, t: int) -> float:
    """Nightly commercial rental fee in USD."""
    if tier_idx == 0 or tau_min <= 0:
        return 0.0
    hourly = cfg.tiers[tier_idx].hourly_usd_dark
    f = moon_illum(t, cfg.horizon)
    discount = 1.0 - cfg.gamma_moon * f
    return hourly * discount * ((tau_min / 60.0) / cfg.efficiency)


def snr_ccd(cfg: SchedulerConfig, tier_idx: int, tau_min: int, t: int, v_tgt: float | None = None) -> float:
    """Shift-and-stack CCD radiometric SNR."""
    if tier_idx == 0 or tau_min <= 0:
        return 0.0
    v = cfg.v_tgt if v_tgt is None else v_tgt
    tier = cfg.tiers[tier_idx]
    area_m2 = math.pi * (0.5 * tier.aperture_m) ** 2
    area_eff = area_m2 * tier.qe_optics * tier.obstruction_transmission
    tau_s = tau_min * 60.0
    f = moon_illum(t, cfg.horizon)
    mu_sky = cfg.mu_dark - cfg.dmu_moon * f
    sig_rate = cfg.phi0 * area_eff * (10.0 ** (-0.4 * v))
    sky_rate = cfg.phi0 * area_eff * cfg.omega_ap_arcsec2 * (10.0 ** (-0.4 * mu_sky))
    n_sub = max(1.0, tau_s / cfg.subframe_s)
    rd_var = n_sub * cfg.n_pix * (cfg.read_noise_e ** 2 + cfg.dark_current_e_s * cfg.subframe_s)
    sig_e = sig_rate * tau_s
    sky_e = sky_rate * tau_s
    return sig_e / math.sqrt(max(1e-9, sig_e + sky_e + rd_var))


def p_det_night(cfg: SchedulerConfig, tier_idx: int, tau_min: int, t: int, v_tgt: float | None = None) -> float:
    """Single-night detection probability including seeing jitter and masking."""
    if tier_idx == 0 or tau_min <= 0:
        return 0.0
    s = snr_ccd(cfg, tier_idx, tau_min, t, v_tgt=v_tgt)
    prob_snr = 0.5 * (1.0 + math.erf((s - cfg.snr_thresh) / (math.sqrt(2.0) * cfg.snr_sigma)))
    return float(cfg.p_unmasked * prob_snr)


def hg_vmag(h_mag: float, delta_au: float, r_au: float = 1.0, alpha_deg: float = 60.0, g_slope: float = 0.15) -> float:
    """Bowell HG apparent visual magnitude estimate for minor planets."""
    a = math.radians(alpha_deg)
    tan_h = math.tan(0.5 * a)
    phi1 = math.exp(-3.33 * (tan_h ** 0.63))
    phi2 = math.exp(-1.87 * (tan_h ** 1.22))
    return h_mag + 5.0 * math.log10(r_au * delta_au) - 2.5 * math.log10((1.0 - g_slope) * phi1 + g_slope * phi2)
