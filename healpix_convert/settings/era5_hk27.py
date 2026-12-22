"""
ERA5 variable table for the HK27 Tier 1 data request.

Request: https://hk27.km-scale.org/data/data-request/ (draft of 2026-12-11).
It asks for HEALPix on the ellipsoid at refinement level 8 or finer, 3D
atmospheric fields on 25 pressure levels, instantaneous output every 3 hours
or less for a few fields, and time means for all of them.

This module is data only. It says, for every variable of the request:

- which ERA5 parameters it comes from (MARS ``param``, ``levtype``, ``type``)
  and in which representation they are archived (``gg``: N320 reduced Gaussian
  grid, ``sh``: T639 spherical harmonics);
- how it is derived from them (``formula``, evaluated on the source grid);
- how it is put on HEALPix (``method``), with its bounds;
- at which time scales the request asks for it (``tau_i`` instantaneous,
  ``tau_m`` mean) and whether it is written every hour (``written_tau_i``:
  every ERA5 variable is, 2D and 3D, which is more than the request asks);
- which dataset it comes from (``source``; ``None`` when no source is chosen).

A formula is evaluated on the N320 grid, so all its sources are grid fields
(``repr`` ``gg``); it names them by their ``name`` (the short name unless that
is not an identifier). ``p`` is the pressure of the level, in Pa.

Resampling methods
------------------
``sht``
    Global scalar field without mask. Spherical harmonic analysis on the source
    Gaussian rings with Gauss-Legendre weights (or the archived coefficients
    when ``repr`` is ``sh``), truncated at ``ERA5_LMAX``, then synthesis at the
    centres of the WGS84 HEALPix cells. Level 8 holds ``3 * nside - 1 = 767``,
    above the T639 truncation of ERA5, so nothing is lost and nothing aliased.
``sht_spin1``
    The two components of a tangent vector, converted together through the
    spin-1 transform (divergent and rotational parts). A pair is identified by
    ``vector``: ``(name of the pair, "u" or "v")``. On pressure levels the
    source is vorticity and divergence, archived as spherical harmonics
    (``vector_source`` ``"vo_d"``): the wind is synthesised from them.
``psf``
    Local least-squares PSF fit, bounded inside the solve (``clip``). For
    fields with a mask (ocean, sea ice, soil) or with sharp bounded structure,
    where a global harmonic transform would ring.
``psf_conservative``
    The same fit with the integral of the field kept (``conservative=True``),
    for fluxes and precipitation.
``psf_scale``
    The bounded fit scaled towards its bound so that the integral is kept
    (``conservative="scale"``), for sparse fields: the cloud variables on
    pressure levels, whose mean the bound at 0 raises (#182).

Sign conventions
----------------
ERA5 vertical fluxes are positive downward. The request follows CMIP: upward
fluxes (``hfls``, ``hfss``, ``rlus``, ``rsus``, ``rlut``, ``rsut``,
``evspsbl``) are positive upward. The formulas below make the change.

Time
----
Analysed fields (``type`` ``an``) are instantaneous, every hour. Fluxes and
precipitation (``type`` ``fc``) are means over the hour that ends at the
validity time, from the short forecasts started at 06 and 18 UTC; they stand
for the instantaneous value where the request asks for one (``pr``, ``rlut``,
``rsut``): ERA5 has no instantaneous flux.

Status
------
``ok``           direct or derived from ERA5 without approximation worth noting
``approximate``  derived with an assumption written in ``note``
``unavailable``  ERA5 has no such field (ocean state, sea-ice dynamics, ...);
                 kept in the table so that the gap is explicit
"""

from __future__ import annotations

from typing import Any

# ── Target grid ───────────────────────────────────────────────────────────────
HK27_REFINEMENT_LEVEL = 8  # 786 432 cells, about 25 km
HK27_HEALPIX = {
    "refinement_level": HK27_REFINEMENT_LEVEL,
    "indexing_scheme": "nested",
    "ellipsoid": {"name": "wgs84"},
}
#: coarser levels of the spatial hierarchy (block means of the level-8 cells)
HK27_PYRAMID_LEVELS = list(range(HK27_REFINEMENT_LEVEL - 1, -1, -1))

# ── Source ────────────────────────────────────────────────────────────────────
ERA5_STREAM = "oper"  # deterministic HRES only; no EDA member
ERA5_GRID = "N320"  # native reduced Gaussian grid of the HRES
ERA5_LMAX = 639  # native spectral truncation (T639)
#: source latitudes are taken as geodetic WGS84 latitudes
ERA5_LATITUDE = "geodetic"

# ── Vertical levels ───────────────────────────────────────────────────────────
#: the 25 pressure levels of the request, hPa (all are ERA5 pressure levels)
HK27_PRESSURE_LEVELS = [
    1, 5, 10, 20, 30, 50, 70, 100, 150, 200, 250, 300, 400, 500, 600, 700,
    750, 800, 850, 875, 900, 925, 950, 975, 1000,
]  # fmt: skip
#: the 33 ocean depths of the request, m (the snippet of the data request)
HK27_DEPTH_LEVELS = [
    0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700,
    800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1750, 2000, 2500, 3000, 3500,
    4000, 4500, 5000, 5500,
]  # fmt: skip
#: ERA5 soil layers (m). The request has 6 land levels; ERA5 has these 4.
ERA5_SOIL_LAYERS = [(0.0, 0.07), (0.07, 0.28), (0.28, 1.0), (1.0, 2.89)]

# ── Time ──────────────────────────────────────────────────────────────────────
HK27_TAU_I = "PT1H"  # instantaneous output interval (request: 3 h or less)
#: every ERA5 variable is written at HK27_TAU_I, also those the request asks
#: as means only (all the 3D fields): the volume was accepted
HK27_WRITE_HOURLY = True
HK27_TAU_M = ["P1D", "P1M", "P1Y"]  # mean intervals of the temporal hierarchy
#: means are taken on the source grid before resampling: one resampling per
#: mean instead of one per hour, and the same result for the linear methods
HK27_MEAN_BEFORE_RESAMPLING = True

# ── Physical constants used by the formulas ───────────────────────────────────
G0 = 9.80665  # m s-2
RD = 287.0597  # J kg-1 K-1, dry air (IFS value)
RV = 461.5250  # J kg-1 K-1, water vapour (IFS value)
RHO_WATER = 1000.0  # kg m-3

METHODS = ("sht", "sht_spin1", "psf", "psf_conservative", "psf_scale")
STATUSES = ("ok", "approximate", "unavailable")
REALMS = ("atmosphere", "ocean", "seaice", "land")
SOURCES = ("era5",)
VECTOR_SOURCES = ("vo_d",)  # vorticity and divergence coefficients
#: names a formula may use besides its sources
FORMULA_NAMES = frozenset(
    {"G0", "RD", "RV", "RHO_WATER", "p", "minimum", "maximum", "esat_water"}
)

_NONNEG = (0.0, None)
_FRACTION = (0.0, 1.0)


def _src(
    param: str, short: str, *, levtype="sfc", type="an", repr="gg", name=None
) -> dict:
    """One ERA5 parameter: MARS param id, ecCodes shortName, level type,
    type (``an`` analysis, ``fc`` short forecast), archived representation and
    the name it has in a formula (the short name by default)."""
    return {
        "param": param,
        "short_name": short,
        "name": short if name is None else name,
        "levtype": levtype,
        "type": type,
        "repr": repr,
        # accumulated fields: value per second = scale * hourly accumulation
        "accumulated": False,
        "scale": 1.0,
    }


def _var(
    long_name: str,
    units: str,
    realm: str,
    *,
    sources: tuple[dict, ...] = (),
    formula: str | None = None,
    method: str | None = None,
    clip: tuple[float | None, float | None] | None = None,
    vector: tuple[str, str] | None = None,
    vector_source: str | None = None,
    fallback_sources: tuple[dict, ...] | None = None,
    levels: str | None = None,
    tau_i: bool = False,
    tau_m: bool = True,
    status: str = "ok",
    note: str = "",
) -> dict[str, Any]:
    return {
        "long_name": long_name,
        "units": units,
        "realm": realm,
        "sources": tuple(sources),
        "formula": formula,
        "method": method,
        "lmax": ERA5_LMAX if method in ("sht", "sht_spin1") else None,
        "clip": clip,
        "vector": vector,
        "vector_source": vector_source,
        # grid-point sources used instead of vector_source when the archived
        # coefficients cannot be used (vectors: one component each)
        "fallback_sources": fallback_sources,
        "levels": levels,
        "tau_i": tau_i,
        "tau_m": tau_m,
        "written_tau_i": HK27_WRITE_HOURLY and status != "unavailable",
        "source": None if status == "unavailable" else "era5",
        "status": status,
        "note": note,
    }


def _missing(long_name: str, units: str, realm: str, note: str, **kw) -> dict:
    return _var(long_name, units, realm, status="unavailable", note=note, **kw)


def _fc(param: str, short: str) -> dict:
    return _src(param, short, type="fc")


def _pl(param: str, short: str, repr: str = "gg") -> dict:
    return _src(param, short, levtype="pl", repr=repr)


_NO_OCEAN = "ERA5 has no ocean model output; an ocean reanalysis is needed"
_NO_ICE = "ERA5 prescribes sea ice concentration only"

# ── 2D fields ─────────────────────────────────────────────────────────────────
HK27_2D_VARIABLES: dict[str, dict[str, Any]] = {
    # atmosphere
    "pr": _var(
        "precipitation",
        "kg m-2 s-1",
        "atmosphere",
        sources=(_fc("235055", "avg_tprate"),),
        method="psf_conservative",
        clip=_NONNEG,
        tau_i=True,
    ),
    "pres_msl": _var(
        "mean sea level pressure",
        "Pa",
        "atmosphere",
        sources=(_src("151.128", "msl"),),
        method="sht",
        tau_i=True,
    ),
    "tas": _var(
        "2m air temperature",
        "K",
        "atmosphere",
        sources=(_src("167.128", "2t"),),
        method="sht",
        tau_i=True,
    ),
    "uas": _var(
        "zonal 10m windspeed",
        "m s-1",
        "atmosphere",
        sources=(_src("165.128", "10u"),),
        method="sht_spin1",
        vector=("wind_10m", "u"),
        tau_i=True,
    ),
    "vas": _var(
        "meridional 10m windspeed",
        "m s-1",
        "atmosphere",
        sources=(_src("166.128", "10v"),),
        method="sht_spin1",
        vector=("wind_10m", "v"),
        tau_i=True,
    ),
    "huss": _var(
        "2m specific humidity",
        "kg kg-1",
        "atmosphere",
        sources=(_src("168.128", "2d", name="d2m"), _src("134.128", "sp")),
        formula="e = esat_water(d2m); eps = RD / RV; eps * e / (sp - (1 - eps) * e)",
        method="psf",
        clip=_NONNEG,
        status="approximate",
        note="saturation over water at the 2 m dewpoint (Tetens, IFS constants)",
    ),
    "hfls": _var(
        "surface latent heat flux",
        "W m-2",
        "atmosphere",
        sources=(_fc("235034", "avg_slhtf"),),
        formula="-avg_slhtf",
        method="psf_conservative",
    ),
    "hfss": _var(
        "surface sensible heat flux",
        "W m-2",
        "atmosphere",
        sources=(_fc("235033", "avg_ishf"),),
        formula="-avg_ishf",
        method="psf_conservative",
    ),
    "evspsbl": _var(
        "evaporation including sublimation and transpiration",
        "kg m-2 s-1",
        "atmosphere",
        sources=(_fc("235043", "avg_ie"),),
        formula="-avg_ie",
        method="psf_conservative",
    ),
    "prlr": _var(
        "large-scale precipitation flux (water)",
        "kg m-2 s-1",
        "atmosphere",
        sources=(_fc("235029", "avg_lsprate"),),
        method="psf_conservative",
        clip=_NONNEG,
        status="approximate",
        note="ERA5 large-scale precipitation is rain plus snow",
    ),
    "prw": _var(
        "vertically integrated water vapor",
        "kg m-2",
        "atmosphere",
        sources=(_src("137.128", "tcwv"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "clt": _var(
        "cloud amount",
        "1",
        "atmosphere",
        sources=(_src("164.128", "tcc"),),
        method="psf",
        clip=_FRACTION,
    ),
    "clivi": _var(
        "vertically integrated cloud ice",
        "kg m-2",
        "atmosphere",
        sources=(_src("79.128", "tciw"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "cllvi": _var(
        "vertically integrated cloud liquid water",
        "kg m-2",
        "atmosphere",
        sources=(_src("78.128", "tclw"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "qrvi": _var(
        "vertically integrated liquid precipitate",
        "kg m-2",
        "atmosphere",
        sources=(_src("228089", "tcrw"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "qsvi": _var(
        "vertically integrated solid precipitate",
        "kg m-2",
        "atmosphere",
        sources=(_src("228090", "tcsw"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rlds": _var(
        "downward longwave radiation at the surface",
        "W m-2",
        "atmosphere",
        sources=(_fc("235036", "avg_sdlwrf"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rlus": _var(
        "upward longwave radiation at the surface",
        "W m-2",
        "atmosphere",
        sources=(_fc("235036", "avg_sdlwrf"), _fc("235038", "avg_snlwrf")),
        formula="avg_sdlwrf - avg_snlwrf",
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rlut": _var(
        "upward longwave radiation at the top of the atmosphere",
        "W m-2",
        "atmosphere",
        sources=(_fc("235040", "avg_tnlwrf"),),
        formula="-avg_tnlwrf",
        method="psf_conservative",
        clip=_NONNEG,
        tau_i=True,
    ),
    "rsdt": _var(
        "downward shortwave radiation at the top of the atmosphere",
        "W m-2",
        "atmosphere",
        sources=(_fc("235053", "avg_tdswrf"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rsds": _var(
        "downward shortwave radiation at the surface",
        "W m-2",
        "atmosphere",
        sources=(_fc("235035", "avg_sdswrf"),),
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rsus": _var(
        "upward shortwave radiation at the surface",
        "W m-2",
        "atmosphere",
        sources=(_fc("235035", "avg_sdswrf"), _fc("235037", "avg_snswrf")),
        formula="avg_sdswrf - avg_snswrf",
        method="psf_conservative",
        clip=_NONNEG,
    ),
    "rsut": _var(
        "upward shortwave radiation at the top of the atmosphere",
        "W m-2",
        "atmosphere",
        sources=(_fc("235053", "avg_tdswrf"), _fc("235039", "avg_tnswrf")),
        formula="avg_tdswrf - avg_tnswrf",
        method="psf_conservative",
        clip=_NONNEG,
        tau_i=True,
    ),
    "sic": _var(
        "sea ice concentration",
        "1",
        "seaice",
        sources=(_src("31.128", "ci"),),
        method="psf",
        clip=_FRACTION,
        note="masked over land",
    ),
    "sit": _var(
        "sea ice temperature",
        "K",
        "seaice",
        sources=(_src("35.128", "istl1"),),
        method="psf",
        status="approximate",
        note="ice temperature of layer 1 (0-7 cm); masked where there is no sea ice",
    ),
    "tauu": _var(
        "zonal surface stress",
        "N m-2",
        "atmosphere",
        sources=(_fc("235041", "avg_iews"),),
        method="sht_spin1",
        vector=("surface_stress", "u"),
        note="sign as in ERA5 (stress on the surface); to be checked against the request",
    ),
    "tauv": _var(
        "meridional surface stress",
        "N m-2",
        "atmosphere",
        sources=(_fc("235042", "avg_inss"),),
        method="sht_spin1",
        vector=("surface_stress", "v"),
        note="sign as in ERA5 (stress on the surface); to be checked against the request",
    ),
    "ts": _var(
        "surface temperature",
        "K",
        "atmosphere",
        sources=(_src("235.128", "skt"),),
        method="sht",
        note="sharp at coasts: compare with psf before production",
    ),
    "o3vi": _var(
        "vertically integrated ozone",
        "kg m-2",
        "atmosphere",
        sources=(_src("206.128", "tco3"),),
        method="sht",
    ),
    "qtop": _missing("heat flux at ice surface", "W m-2", "seaice", _NO_ICE),
    "qbot": _missing("heat flux at ice bottom", "W m-2", "seaice", _NO_ICE),
    # ocean
    "ssh": _missing(
        "sea surface height", "m", "ocean", _NO_OCEAN, tau_i=True, tau_m=False
    ),
    "mlotst10": _missing(
        "ocean mixed-layer thickness (sigma T, 10 m)",
        "m",
        "ocean",
        _NO_OCEAN,
        tau_i=True,
        tau_m=False,
    ),
    "to_surface": _var(
        "sea surface temperature",
        "K",
        "ocean",
        sources=(_src("34.128", "sst"),),
        method="psf",
        tau_i=True,
        tau_m=False,
        note="masked over land and sea ice; prescribed from OSTIA in ERA5",
    ),
    "so_surface": _missing(
        "sea surface salinity", "1e-3", "ocean", _NO_OCEAN, tau_i=True, tau_m=False
    ),
    "u_surface": _missing(
        "surface zonal current",
        "m s-1",
        "ocean",
        _NO_OCEAN,
        vector=("surface_current", "u"),
        tau_i=True,
        tau_m=False,
    ),
    "v_surface": _missing(
        "surface meridional current",
        "m s-1",
        "ocean",
        _NO_OCEAN,
        vector=("surface_current", "v"),
        tau_i=True,
        tau_m=False,
    ),
    "conc": _missing(
        "ice concentration in each ice class",
        "1",
        "seaice",
        _NO_ICE + " (one class: see sic)",
        tau_i=True,
        tau_m=False,
    ),
    "psi_b": _missing("barotropic streamfunction", "m3 s-1", "ocean", _NO_OCEAN),
    "hi": _missing("ice thickness", "m", "seaice", _NO_ICE),
    "hs": _missing("snow thickness on sea ice", "m", "seaice", _NO_ICE),
    "ice_u": _missing(
        "sea ice zonal velocity",
        "m s-1",
        "seaice",
        _NO_ICE,
        vector=("ice_velocity", "u"),
    ),
    "ice_v": _missing(
        "sea ice meridional velocity",
        "m s-1",
        "seaice",
        _NO_ICE,
        vector=("ice_velocity", "v"),
    ),
    "newice": _missing("new ice growth in open water", "m s-1", "seaice", _NO_ICE),
    "bottom_pressure": _missing("bottom pressure", "Pa", "ocean", _NO_OCEAN),
    "FrshFlux_Runoff": _missing(
        "river runoff into the ocean", "kg m-2 s-1", "ocean", _NO_OCEAN
    ),
    "heat_content_total": _missing(
        "total ocean heat content", "J m-2", "ocean", _NO_OCEAN
    ),
    # land
    "hydro_wtr_rootzone_box": _var(
        "root zone soil moisture",
        "kg m-2",
        "land",
        sources=(
            _src("39.128", "swvl1"),
            _src("40.128", "swvl2"),
            _src("41.128", "swvl3"),
        ),
        formula="RHO_WATER * (0.07 * swvl1 + 0.21 * swvl2 + 0.72 * swvl3)",
        method="psf",
        clip=_NONNEG,
        tau_i=True,
        tau_m=False,
        status="approximate",
        note="root zone taken as the upper metre (ERA5 soil layers 1 to 3); masked over sea",
    ),
    "hydro_runoff_box": _var(
        "surface runoff",
        "kg m-2 s-1",
        "land",
        sources=(_fc("235020", "avg_surfror"),),
        method="psf_conservative",
        clip=_NONNEG,
        note="masked over sea",
    ),
    "hydro_drainage_box": _var(
        "subsurface runoff",
        "kg m-2 s-1",
        "land",
        sources=(_fc("235021", "avg_ssurfror"),),
        method="psf_conservative",
        clip=_NONNEG,
        note="masked over sea",
    ),
    "hydro_weq_snow_box": _var(
        "water content of snow reservoir",
        "kg m-2",
        "land",
        sources=(_src("141.128", "sd"),),
        formula="RHO_WATER * sd",
        method="psf_conservative",
        clip=_NONNEG,
        note="masked over sea",
    ),
    "hydro_fract_snow_box": _var(
        "snow fraction",
        "1",
        "land",
        sources=(_src("141.128", "sd"), _src("33.128", "rsn")),
        formula="minimum(1, (RHO_WATER * sd / rsn) / 0.1)",
        method="psf",
        clip=_FRACTION,
        status="approximate",
        note="ERA5 diagnostic: full cover at 10 cm of snow depth; masked over sea. "
        "Snow cover (260038) is not served for ERA5 by MARS (dropped from the "
        "request without error), so it is derived",
    ),
    "hydro_transpiration_box": _missing(
        "transpiration (by plants)",
        "kg m-2 s-1",
        "land",
        "not archived in ERA5 (ERA5-Land has it)",
    ),
    "hydro_wtr_rootzone_rel_box": _missing(
        "root zone water content relative to the maximum",
        "1",
        "land",
        "needs the saturation value of each soil type (slt, 43.128): table to add",
    ),
    "sse_grnd_hflx_box": _missing(
        "ground heat flux",
        "W m-2",
        "land",
        "not archived in ERA5",
    ),
    "pheno_lai_ta_box": _var(
        "leaf area index",
        "m2 m-2",
        "land",
        sources=(
            _src("66.128", "lai_lv"),
            _src("67.128", "lai_hv"),
            _src("27.128", "cvl"),
            _src("28.128", "cvh"),
        ),
        formula="cvl * lai_lv + cvh * lai_hv",
        method="psf",
        clip=_NONNEG,
        status="approximate",
        note="grid-box mean of the low and high vegetation tiles; a prescribed "
        "climatology in ERA5; masked over sea",
    ),
    "pheno_fract_fcp_box": _var(
        "foliage projected cover fraction of grid box",
        "1",
        "land",
        sources=(_src("27.128", "cvl"), _src("28.128", "cvh")),
        formula="cvl + cvh",
        method="psf",
        clip=_FRACTION,
        status="approximate",
        note="vegetation cover of the grid box, not a foliage projection; constant in time in ERA5",
    ),
}

# ── 3D fields ─────────────────────────────────────────────────────────────────
_T = _pl("130.128", "t", "sh")
_T_GRID = _pl("130.128", "t")  # for the formulas, which need grid fields
_Q = _pl("133.128", "q")
_WIND_SOURCES = (_pl("138.128", "vo", "sh"), _pl("155.128", "d", "sh"))
_RHO = "p / (RD * t * (1 + (RV / RD - 1) * q))"

HK27_3D_VARIABLES: dict[str, dict[str, Any]] = {
    # atmosphere, on HK27_PRESSURE_LEVELS
    "ta": _var(
        "air temperature",
        "K",
        "atmosphere",
        sources=(_T,),
        method="sht",
        levels="pressure",
    ),
    "ua": _var(
        "zonal wind",
        "m s-1",
        "atmosphere",
        sources=_WIND_SOURCES,
        method="sht_spin1",
        vector=("wind", "u"),
        vector_source="vo_d",
        fallback_sources=(_pl("131.128", "u"),),
        levels="pressure",
        note="from the archived vorticity and divergence; fallback: u on the grid",
    ),
    "va": _var(
        "meridional wind",
        "m s-1",
        "atmosphere",
        sources=_WIND_SOURCES,
        method="sht_spin1",
        vector=("wind", "v"),
        vector_source="vo_d",
        fallback_sources=(_pl("132.128", "v"),),
        levels="pressure",
        note="from the archived vorticity and divergence; fallback: v on the grid",
    ),
    "w": _var(
        "vertical windspeed",
        "m s-1",
        "atmosphere",
        sources=(_pl("135.128", "w"), _T_GRID, _Q),
        formula=f"rho = {_RHO}; -w / (rho * G0)",
        method="sht",
        levels="pressure",
        status="approximate",
        note="hydrostatic conversion of the pressure velocity",
    ),
    "o3": _var(
        "ozone mass mixing ratio",
        "kg kg-1",
        "atmosphere",
        sources=(_pl("203.128", "o3"),),
        method="psf",
        clip=_NONNEG,
        levels="pressure",
    ),
    "cl": _var(
        "cloud area fraction in atmosphere layer",
        "1",
        "atmosphere",
        sources=(_pl("248.128", "cc"),),
        method="psf_scale",
        clip=_FRACTION,
        levels="pressure",
        note="not in the HK27 request table; asked in the needs note of 2026-12-14",
    ),
    "rho": _var(
        "air density",
        "kg m-3",
        "atmosphere",
        sources=(_T_GRID, _Q),
        formula=_RHO,
        method="sht",
        levels="pressure",
        note="moist air, condensate loading neglected",
    ),
    "hus": _var(
        "specific humidity",
        "kg kg-1",
        "atmosphere",
        sources=(_Q,),
        method="psf",
        clip=_NONNEG,
        levels="pressure",
    ),
    "clw": _var(
        "specific cloud liquid water content",
        "kg kg-1",
        "atmosphere",
        sources=(_pl("246.128", "clwc"),),
        method="psf_scale",
        clip=_NONNEG,
        levels="pressure",
    ),
    "cli": _var(
        "specific cloud ice water content",
        "kg kg-1",
        "atmosphere",
        sources=(_pl("247.128", "ciwc"),),
        method="psf_scale",
        clip=_NONNEG,
        levels="pressure",
    ),
    "qr": _var(
        "specific rain water content",
        "kg kg-1",
        "atmosphere",
        sources=(_pl("75.128", "crwc"),),
        method="psf_scale",
        clip=_NONNEG,
        levels="pressure",
    ),
    "qs": _var(
        "specific snow water content",
        "kg kg-1",
        "atmosphere",
        sources=(_pl("76.128", "cswc"),),
        method="psf_scale",
        clip=_NONNEG,
        levels="pressure",
    ),
    "gpsm": _var(
        "geopotential height above surface",
        "m",
        "atmosphere",
        sources=(_pl("129.128", "z"), _src("129.128", "z", name="z_surface")),
        formula="(z - z_surface) / G0",
        method="sht",
        levels="pressure",
        note="negative where a pressure level is below the ground",
    ),
    # ocean
    "to": _missing(
        "sea water potential temperature", "K", "ocean", _NO_OCEAN, levels="depth"
    ),
    "so": _missing("sea water salinity", "1e-3", "ocean", _NO_OCEAN, levels="depth"),
    "u": _missing(
        "zonal velocity component",
        "m s-1",
        "ocean",
        _NO_OCEAN,
        vector=("current", "u"),
        levels="depth",
    ),
    "v": _missing(
        "meridional velocity component",
        "m s-1",
        "ocean",
        _NO_OCEAN,
        vector=("current", "v"),
        levels="depth",
    ),
    "w_deriv": _missing(
        "vertical velocity component", "m s-1", "ocean", _NO_OCEAN, levels="depth"
    ),
    "tke": _missing(
        "turbulent kinetic energy", "m2 s-2", "ocean", _NO_OCEAN, levels="depth"
    ),
    "A_veloc_v": _missing(
        "ocean vertical momentum diffusivity",
        "m2 s-1",
        "ocean",
        _NO_OCEAN,
        levels="depth",
    ),
    "A_tracer_v_to": _missing(
        "ocean vertical tracer diffusivity",
        "m2 s-1",
        "ocean",
        _NO_OCEAN,
        levels="depth",
    ),
    # land, on ERA5_SOIL_LAYERS
    "sse_t_soil_sl_box": _var(
        "soil temperature",
        "K",
        "land",
        sources=(
            _src("139.128", "stl1"),
            _src("170.128", "stl2"),
            _src("183.128", "stl3"),
            _src("236.128", "stl4"),
        ),
        method="psf",
        levels="soil",
        note="masked over sea",
    ),
    "hydro_wtr_soil_sl_box": _var(
        "soil moisture",
        "m3 m-3",
        "land",
        sources=(
            _src("39.128", "swvl1"),
            _src("40.128", "swvl2"),
            _src("41.128", "swvl3"),
            _src("42.128", "swvl4"),
        ),
        method="psf",
        clip=_NONNEG,
        levels="soil",
        note="liquid plus frozen water; masked over sea",
    ),
    "hydro_ice_soil_sl_box": _missing(
        "soil ice content",
        "m3 m-3",
        "land",
        "not archived: ERA5 soil water is liquid plus frozen",
        levels="soil",
    ),
}

HK27_VARIABLES: dict[str, dict[str, Any]] = {**HK27_2D_VARIABLES, **HK27_3D_VARIABLES}


# ── Helpers ───────────────────────────────────────────────────────────────────
# ── Forecast fields: mean rates or accumulations ──────────────────────────────
#: ``"mean_rate"``: the table's 235xxx parameters (hourly mean rates);
#: ``"accumulated"``: their accumulated equivalents (see with_accumulations).
#: Mean rates are kept until a real request shows whether MARS serves them for
#: ERA5 ``type=fc``; the retrieval test of 2026-12-14 used accumulations.
ERA5_FORECAST_FIELDS = "mean_rate"
_PER_HOUR = 1.0 / 3600.0
_M_PER_HOUR = 1000.0 / 3600.0  # m of water per hour to kg m-2 s-1
#: mean-rate param → (accumulated param, short name, scale to the mean rate)
ACCUMULATED_EQUIVALENTS: dict[str, tuple[str, str, float]] = {
    "235055": ("228.128", "tp", _M_PER_HOUR),
    "235029": ("142.128", "lsp", _M_PER_HOUR),
    "235034": ("147.128", "slhf", _PER_HOUR),
    "235033": ("146.128", "sshf", _PER_HOUR),
    "235043": ("182.128", "e", _M_PER_HOUR),
    "235036": ("175.128", "strd", _PER_HOUR),
    "235038": ("177.128", "str", _PER_HOUR),
    "235040": ("179.128", "ttr", _PER_HOUR),
    "235053": ("212.128", "tisr", _PER_HOUR),
    "235035": ("169.128", "ssrd", _PER_HOUR),
    "235037": ("176.128", "ssr", _PER_HOUR),
    "235039": ("178.128", "tsr", _PER_HOUR),
    "235041": ("180.128", "ewss", _PER_HOUR),
    "235042": ("181.128", "nsss", _PER_HOUR),
    "235020": ("8.128", "sro", _M_PER_HOUR),
    "235021": ("9.128", "ssro", _M_PER_HOUR),
}


def with_accumulations(table: dict[str, dict] | None = None) -> dict[str, dict]:
    """A copy of the table whose forecast sources are the accumulated
    parameters instead of the mean rates.

    Each source keeps its ``name``, so the formulas are unchanged; its
    ``scale`` turns the accumulation over the hour ending at the validity time
    into the mean rate (J m-2 to W m-2, m of water to kg m-2 s-1). The reader
    takes the difference of two steps when the archive accumulates from the
    start of the forecast.
    """
    import copy

    table = copy.deepcopy(HK27_VARIABLES if table is None else table)
    for var in table.values():
        sources = []
        for src in var["sources"]:
            if src["type"] == "fc" and src["param"] in ACCUMULATED_EQUIVALENTS:
                param, short, scale = ACCUMULATED_EQUIVALENTS[src["param"]]
                src = {
                    **src, "param": param, "short_name": short,
                    "accumulated": True, "scale": scale,
                }  # fmt: skip
            sources.append(src)
        var["sources"] = tuple(sources)
    return table


def available(table: dict[str, dict] | None = None) -> dict[str, dict]:
    """The variables ERA5 can provide."""
    table = HK27_VARIABLES if table is None else table
    return {k: v for k, v in table.items() if v["status"] != "unavailable"}


def by_method(method: str, table: dict[str, dict] | None = None) -> dict[str, dict]:
    """The available variables resampled with ``method``."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    return {k: v for k, v in available(table).items() if v["method"] == method}


def vector_pairs(table: dict[str, dict] | None = None) -> dict[str, tuple[str, str]]:
    """``{pair name: (u variable, v variable)}`` of the available variables."""
    found: dict[str, dict[str, str]] = {}
    for name, var in available(table).items():
        if var["vector"] is not None:
            pair, component = var["vector"]
            found.setdefault(pair, {})[component] = name
    return {pair: (c["u"], c["v"]) for pair, c in found.items()}


def source_parameters(
    table: dict[str, dict] | None = None,
) -> dict[tuple[str, str, str], list[str]]:
    """The MARS parameters to request, as ``{(levtype, type, repr): [param]}``.

    One MARS request is sent per key: the grid (``gg``) and the spectral
    (``sh``) fields cannot share a request, nor can analyses and forecasts.
    """
    groups: dict[tuple[str, str, str], list[str]] = {}
    for var in available(table).values():
        for src in var["sources"]:
            params = groups.setdefault((src["levtype"], src["type"], src["repr"]), [])
            if src["param"] not in params:
                params.append(src["param"])
    return groups


def formula_names(formula: str) -> tuple[set[str], set[str]]:
    """``(names read, names assigned)`` by a formula.

    A formula is ``name = expression; ...; expression``: assignments, then the
    expression that gives the value. Only arithmetic, calls and names are
    allowed; anything else raises ``ValueError``.
    """
    import ast

    allowed = (
        ast.Module, ast.Expr, ast.Assign, ast.BinOp, ast.UnaryOp, ast.Call,
        ast.Name, ast.Constant, ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult,
        ast.Div, ast.Pow, ast.USub, ast.UAdd,
    )  # fmt: skip
    try:
        tree = ast.parse("\n".join(part.strip() for part in formula.split(";")))
    except SyntaxError as err:
        raise ValueError(f"formula {formula!r}: {err.msg}") from None
    if not tree.body or not isinstance(tree.body[-1], ast.Expr):
        raise ValueError(f"formula {formula!r}: must end with an expression")
    read: set[str] = set()
    assigned: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(
                f"formula {formula!r}: {type(node).__name__} is not allowed"
            )
        if isinstance(node, ast.Name):
            (assigned if isinstance(node.ctx, ast.Store) else read).add(node.id)
    return read - assigned, assigned


def validate(table: dict[str, dict] | None = None) -> None:
    """Check that the table is consistent; raise ``ValueError`` if not."""
    table = HK27_VARIABLES if table is None else table
    components: dict[str, dict[str, dict]] = {}
    for name, var in table.items():

        def bad(why: str, name=name) -> ValueError:
            return ValueError(f"{name}: {why}")

        if var["status"] not in STATUSES:
            raise bad(f"unknown status {var['status']!r}")
        if var["realm"] not in REALMS:
            raise bad(f"unknown realm {var['realm']!r}")
        if not (var["tau_i"] or var["tau_m"]):
            raise bad("neither tau_i nor tau_m")
        if var["status"] == "unavailable":
            if var["sources"] or var["method"] is not None:
                raise bad("unavailable but has sources or a method")
            if not var["note"]:
                raise bad("unavailable without a note that says why")
            continue
        if var["method"] not in METHODS:
            raise bad(f"unknown method {var['method']!r}")
        if not var["sources"]:
            raise bad("no source")
        if var["source"] not in SOURCES:
            raise bad(f"unknown source {var['source']!r}")
        if var["fallback_sources"] is not None:
            if var["vector_source"] is None:
                raise bad("fallback_sources without vector_source")
            if any(src["repr"] != "gg" for src in var["fallback_sources"]):
                raise bad("fallback sources must be grid fields")
        if var["vector_source"] is not None:
            if var["vector_source"] not in VECTOR_SOURCES:
                raise bad(f"unknown vector_source {var['vector_source']!r}")
            if var["method"] != "sht_spin1" or var["formula"] is not None:
                raise bad("vector_source goes with sht_spin1 and no formula")
        elif len(var["sources"]) > 1 and var["formula"] is None and not var["levels"]:
            raise bad("several sources without a formula")
        names = [src["name"] for src in var["sources"]]
        if len(set(names)) != len(names):
            raise bad("two sources with the same name")
        if var["formula"] is not None:
            if any(src["repr"] != "gg" for src in var["sources"]):
                raise bad("a formula needs grid sources (repr gg)")
            read, _ = formula_names(var["formula"])
            unknown = read - set(names) - FORMULA_NAMES
            if unknown:
                raise bad(f"formula uses unknown names {sorted(unknown)}")
            if "p" in read and var["levels"] != "pressure":
                raise bad("formula uses p outside pressure levels")
        if var["status"] == "approximate" and not var["note"]:
            raise bad("approximate without a note that says how")
        if (var["method"] == "sht_spin1") != (var["vector"] is not None):
            raise bad("sht_spin1 and vector must come together")
        if var["method"].startswith("sht") and var["clip"] is not None:
            raise bad("a harmonic method cannot be bounded")
        if var["method"].startswith("sht") and var["lmax"] != ERA5_LMAX:
            raise bad("lmax missing")
        if var["vector"] is not None:
            pair, component = var["vector"]
            if component not in ("u", "v"):
                raise bad(f"vector component {component!r}")
            components.setdefault(pair, {})[component] = var
    for pair, found in components.items():
        if set(found) != {"u", "v"}:
            raise ValueError(f"vector pair {pair!r}: needs both u and v")
        if found["u"]["levels"] != found["v"]["levels"]:
            raise ValueError(f"vector pair {pair!r}: components on different levels")
    if len(set(HK27_PRESSURE_LEVELS)) != 25:
        raise ValueError("the request has 25 distinct pressure levels")
    if len(set(HK27_DEPTH_LEVELS)) != 33:
        raise ValueError("the request has 33 distinct depth levels")
