"""Atmosphere health checks for long-running integrations.

``check_health`` and ``print_report`` lift the chunked-run watchdog out of
``utils/run_echam_longrun.py`` so any harness (or notebook, or test) can
inspect the ``ModelPredictions.to_xarray()`` output for the usual NaN /
extreme-value failure modes.
"""

from __future__ import annotations

import numpy as np

from jcm.analysis import area_weights


#: Output variables :func:`check_health` reads from the chunk Dataset by name.
#: ``wind_10m_model_level`` is the one fatal criterion that has no
#: instantaneous source (the emission-wind fallback fraction); the rest feed
#: the report only.
_HEALTH_VARIABLES = (
    "wind_10m_model_level",
    "radiation.toa_lw_up", "radiation.surface_lw_down",
    "radiation.toa_sw_down", "radiation.toa_sw_up",
    "convection.precip_conv",
)

#: The prognostics :func:`check_health` falls back to reading from the
#: Dataset when no ``boundary_state`` is given.
_HEALTH_PROGNOSTICS = (
    "temperature", "u_wind", "v_wind", "specific_humidity")

#: Name prefixes of the aerosol budget gauges
#: :func:`aerosol_budget_report` discovers species from and reads.
_BUDGET_PREFIXES = ("budget_", "emi_", "wet_", "dry_")


def _is_surface_temperature(name: str) -> bool:
    """Say whether ``name`` is what :func:`check_health` takes as surface temperature."""
    return "surface_temperature" in name and "tendency" not in name


def runner_read_fields(available, *, dynamics_needed: bool = False) -> set[str]:
    """Output variables the chunked runner reads back from a chunk Dataset.

    ``run_chunked`` hands each chunk's Dataset to :func:`check_health` and
    :func:`aerosol_budget_report`. A run that selects its output
    (``run.output_keep`` / ``run.output_drop``) must not blind them, so the
    runner has the model compute every variable listed here that the model
    has, and strips the ones the user did not select before writing. Keeping
    this beside the functions that read the names keeps the two in step.

    The fatal temperature, wind and humidity criteria are evaluated on the
    chunk-boundary state the runner passes as ``boundary_state``, not on the
    Dataset, so a dropped prognostic never reaches the gate through here;
    ``dynamics_needed`` adds them for a caller that has no such state.

    Args:
        available: The output variable names of the model.
        dynamics_needed: Whether the prognostics are read from the Dataset.

    Returns:
        The subset of ``available`` the runner reads.

    """
    names = set(_HEALTH_VARIABLES)
    if dynamics_needed:
        names |= set(_HEALTH_PROGNOSTICS)
    found = {n for n in available
             if n in names or _is_surface_temperature(n)
             or n.startswith(_BUDGET_PREFIXES)}
    return found


def aerosol_budget_report(ds, dt_seconds: float) -> list[str]:
    """One greppable aerosol-budget line per species, plus an f32 caveat note.

    #713: the gauge fields close ``d(mass)/dt = ptend + dyn`` in-step, so the
    chunk means printed here attribute any drift on the spot — ``dyn`` is the
    transport (SL/filters) creation and ``ptend-ledger`` the unledgered
    physics. A drift that takes months to show in burdens is visible in one
    chunk here. Species are discovered from ``budget_dyn_<sp>`` variables;
    ``[]`` is returned when the run carried no budget gauges.

    All global means are float64 (``dt_seconds`` in s), weighted with
    :func:`jcm.analysis.area_weights` — Gauss-Legendre-exact on the dinosaur
    output grid so a residual whose quadrature integral should cancel reads
    zero, cos(lat) elsewhere.

    Closure floor: the gauge's carried expectation quantizes at the model
    dtype's epsilon of the column mass each step, so a ``|dyn|`` below
    ``eps*mass/dt`` is rounding, not leak. At float64 (eps ~ 2e-16) the floor
    is far below anything physical; at float32 (eps ~ 1.2e-7) it reaches
    O(0.1-1) ng/m2/s at real burdens — those lines are flagged inconclusive
    rather than letting a noise-level residual read as either "closed" or
    "leaking".
    """
    lines: list[str] = []
    budget_species = sorted(
        k[len("budget_dyn_"):] for k in ds.data_vars
        if k.startswith("budget_dyn_"))
    if not budget_species:
        return lines

    # (time, lon, lat) -> weighted global+time mean, all float64.
    w = np.asarray(area_weights(ds).values, dtype=np.float64)

    def _gm(name):
        v = np.asarray(ds[name], dtype=np.float64)
        return float(
            (v * w[None, None, :]).sum(axis=(-1, -2)).mean()
            / (w.sum() * v.shape[-2]))

    eps = float(np.finfo(ds[f"budget_dyn_{budget_species[0]}"].dtype).eps)
    f32_noted = False
    for sp in budget_species:
        mass = _gm(f"budget_mass_{sp}")
        ptend = _gm(f"budget_ptend_{sp}")
        dyn = _gm(f"budget_dyn_{sp}")
        ledger = 0.0
        for fam, sgn in (("emi", 1.0), ("wet", -1.0), ("dry", -1.0)):
            key = f"{fam}_{sp}"
            if key in ds:
                ledger += sgn * _gm(key)
        floor = eps * abs(mass) / dt_seconds
        caveat = ""
        if eps > 1e-10 and abs(dyn) <= floor:
            caveat = f"  [<f32 floor {floor*1e12:.2f} — inconclusive]"
            f32_noted = True
        lines.append(
            f"  budget {sp:4s}: mass={mass*1e6:10.3f} mg/m2  "
            f"ptend={ptend*1e12:+10.2f} dyn={dyn*1e12:+10.2f} "
            f"unledgered={(ptend-ledger)*1e12:+10.2f} ng/m2/s" + caveat)
    if f32_noted:
        lines.append(
            "  budget note: float32 run — dyn below the per-species floor is "
            "precision noise; closure can only be claimed down to that floor "
            "(run float64 to verify further).")
    return lines


def check_health(ds, chunk_idx: int, elapsed_days: float, *,
                 is_bootstrap_chunk: bool | None = None,
                 max_wind_speed: float | None = 250.0,
                 max_temperature: float | None = 400.0,
                 max_q_gkg: float | None = 100.0,
                 boundary_state=None) -> tuple[bool, dict]:
    """Inspect ``ds`` for atmosphere-blowup signatures.

    ``ds`` is the xarray Dataset returned by
    ``ModelPredictions.to_xarray()``. The function looks at the *last*
    timestep in the dataset.

    ``boundary_state`` (Codex review finding on #1145): under
    ``run.output_averages=true`` (every ``run=longrun``/``run=pyses_year``
    chunked run) ``ds``'s fields are INTERVAL MEANS over the save interval,
    not the instantaneous chunk-boundary state -- a wind that alternates
    sign within the interval averages toward zero and passes a speed
    ceiling the instantaneous wind blew straight through, and a transient
    temperature spike is smoothed the same way. Pass the gridpoint
    ``PhysicsState`` at the chunk boundary (``model.dycore.to_physics_state
    (job.run_state.dynamics)`` in ``jcm.runners.run_chunked``) to evaluate
    every extreme-value check -- ``T_min``/``T_max``/``T_nan_frac``,
    ``q_max_gkg``/``q_mean_gkg``/``q_nan_frac``, and the wind-speed ceiling
    -- on that instantaneous snapshot instead of ``ds``. Left ``None`` (any
    caller with no such snapshot, including this module's own tests and
    the non-chunked/prescribed/scm run modes, which already evaluate an
    instantaneous state), those checks fall back to ``ds`` as before. The
    NaN scan and the informational surface-temperature/radiation/precip/
    emission-wind fields are NOT moved: a NaN anywhere in the interval
    propagates forward and so still shows in the mean (checking the mean
    is, if anything, more sensitive, since it also catches a NaN that
    healed before the boundary), and the emission-wind fraction is a
    deliberately interval-based diagnostic (see its own comment below).
    Orientation (physics-internal top-first vs. output surface-first)
    never matters here: every check is a plain min/max/mean over the
    whole field, independent of which end is which.

    ``chunk_idx`` is only the cosmetic ordinal shown in ``report["chunk"]``/
    ``print_report`` -- it is NOT what decides the one-legitimate-fallback
    exemption below. ``is_bootstrap_chunk`` is: pass it explicitly as
    whether this chunk's own simulated interval starts at the run's
    absolute time zero. ``jcm.runners.run_chunked`` does, from
    ``job.elapsed_seconds - job.cur_chunk_seconds == 0`` rather than from
    ``chunk_idx``: under #903, a monthly schedule's leading edge can be
    shorter than ``run.chunk_days``, so a resume from the checkpoint it
    wrote lands ``elapsed_seconds // chunk_seconds == 0`` for the very next
    (body) interval too, even though that interval is not the bootstrap one
    -- ``chunk_idx`` is a stale proxy for "simulation time zero" once chunks
    are not all the same length. Left ``None`` (any other caller, including
    this module's own tests), the exemption falls back to ``chunk_idx ==
    0``, i.e. the pre-#903 meaning, for a caller using ``chunk_idx`` as a
    plain ordinal with no better signal to give.

    ``max_wind_speed`` (m/s), ``max_temperature`` (K) and ``max_q_gkg``
    (g/kg) are the configurable ceilings (#1145 and its humidity sibling): an unforced dry core (no physics, or
    physics that only ever removes energy/momentum such as SSO drag) has no
    equilibrium to relax to and can drift to an arbitrarily extreme state
    without ever producing a NaN or crossing the much larger absolute-blowup
    thresholds below (``T_max > 500``). The 2026-10-16 Lott-Miller
    investigation found a two-year dry T63 core reaching ~520 m/s top-level
    winds (max 672) and ~467 K (L95; ~420 m/s / 351 K at L47) while every
    chunk reported ``OK``. Defaults (250 m/s, 400 K) sit well above every
    validated configuration (Held-Suarez on the same core: 78 m/s, 314 K;
    the T21 smoke configurations and the release-matrix bands are all far
    cooler/calmer) but below that drift, so a healthy run never trips them.
    Either may be set to ``None`` to disable it for a deliberately hot/windy
    experiment. ``max_q_gkg`` (default 100) exists because in a dry
    configuration humidity is a near-passive tracer, so a single spike is
    not a blow-up signature; the maximum is still reported (and printed by
    ``print_report``) when the criterion is raised or disabled. Configured
    via ``run.health.max_wind_speed`` / ``run.health.max_temperature`` /
    ``run.health.max_q_gkg`` (see ``jcm/config/run/default.yaml``).

    Returns
    -------
    (ok, report)
        ``ok`` is ``False`` once any failure threshold is breached. The
        report dict can be passed straight to ``print_report``.

    """
    if is_bootstrap_chunk is None:
        is_bootstrap_chunk = chunk_idx == 0
    report: dict = {"chunk": chunk_idx, "elapsed_days": elapsed_days}

    nan_vars = []
    for v, da in ds.data_vars.items():
        arr = da.data
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f":
            # A float field holds a NaN only if its sum is non-finite, and a
            # sum is one cheap pass where ``isnull`` builds a full boolean
            # mask of the chunk's largest fields; ``isnan`` then tells a NaN
            # from an inf or an overflowed sum.
            if not np.isfinite(arr.sum()) and bool(np.isnan(arr).any()):
                nan_vars.append(v)
        elif da.isnull().any():
            nan_vars.append(v)
    report["n_nan_vars"] = len(nan_vars)
    report["n_total_vars"] = len(ds.data_vars)

    # Every extreme-value check below prefers the instantaneous
    # ``boundary_state`` (see the docstring) over ``ds``, which may be an
    # interval mean.
    if boundary_state is not None:
        T_vals = np.asarray(boundary_state.temperature)
        u_vals = np.asarray(boundary_state.u_wind)
        v_vals = np.asarray(boundary_state.v_wind)
        q_vals_kgkg = np.asarray(boundary_state.specific_humidity)
    else:
        T_vals = (np.asarray(ds["temperature"].isel(time=-1).values)
                 if "temperature" in ds else None)
        u_vals = (np.asarray(ds["u_wind"].isel(time=-1).values)
                 if "u_wind" in ds else None)
        v_vals = (np.asarray(ds["v_wind"].isel(time=-1).values)
                 if "v_wind" in ds else None)
        q_vals_kgkg = (np.asarray(ds["specific_humidity"].isel(time=-1).values)
                      if "specific_humidity" in ds else None)

    if T_vals is not None:
        report["T_min"] = float(np.nanmin(T_vals))
        report["T_max"] = float(np.nanmax(T_vals))
        report["T_mean"] = float(np.nanmean(T_vals))
        report["T_nan_frac"] = float(np.isnan(T_vals).mean())

    if u_vals is not None and v_vals is not None:
        speed = np.hypot(u_vals, v_vals)
        report["wind_speed_max"] = float(np.nanmax(speed))
        report["wind_speed_mean"] = float(np.nanmean(speed))

    if q_vals_kgkg is not None:
        # Public state and serialized output use kg/kg. Convert only the
        # human-facing health metrics to g/kg so their names and thresholds
        # stay intuitive (healthy tropical near-surface q is ~10--25 g/kg).
        report["q_max_gkg"] = float(np.nanmax(q_vals_kgkg)) * 1000.0
        report["q_mean_gkg"] = float(np.nanmean(q_vals_kgkg)) * 1000.0
        report["q_nan_frac"] = float(np.isnan(q_vals_kgkg).mean())

    for key in (
        "radiation.toa_lw_up", "radiation.surface_lw_down",
        "radiation.toa_sw_down", "radiation.toa_sw_up",
    ):
        if key in ds:
            vals = ds[key].isel(time=-1).values
            short = key.split(".")[-1]
            report[f"{short}_mean"] = float(np.nanmean(vals))

    sfc_t_key = next(
        (v for v in ds.data_vars if _is_surface_temperature(v)), None)
    if sfc_t_key:
        sfc = ds[sfc_t_key].isel(time=-1).values
        report["sfc_T_min"] = float(np.nanmin(sfc))
        report["sfc_T_max"] = float(np.nanmax(sfc))
        report["sfc_T_mean"] = float(np.nanmean(sfc))

    if "convection.precip_conv" in ds:
        precip = ds["convection.precip_conv"].isel(time=-1).values
        report["precip_conv_mean_mmday"] = float(np.nanmean(precip)) * 86400
        report["precip_conv_max_mmday"] = float(np.nanmax(precip)) * 86400

    # Emission-wind provenance (#723). Reported always; fatal only for a
    # PERSISTENT fallback (see the failure block). Under ``output_averages``
    # the saved field is an interval mean, so one legitimate bootstrap step is
    # 1/N — which is why "> 0" cannot be the rule.
    if "wind_10m_model_level" in ds:
        # Over the whole chunk, not ``isel(time=-1)``: with more than one save
        # interval per chunk the last interval never contains step 1, so the
        # bootstrap step would vanish from the report (run=pyses_year).
        flag = ds["wind_10m_model_level"].values
        report["emission_wind_model_level_frac"] = float(np.nanmean(flag))

    ok = True
    reasons: list[str] = []
    # Any NaN in temperature is a failure — the integration has either
    # blown up locally or the dycore has produced an out-of-domain state.
    if report.get("T_nan_frac", 0) > 0:
        ok = False
        reasons.append(f"T NaN fraction {report['T_nan_frac']:.1%}")
    if report.get("T_min", 200) < 100:
        ok = False
        reasons.append(f"T_min={report['T_min']:.0f}K (< 100K)")
    if report.get("T_max", 300) > 500:
        ok = False
        reasons.append(f"T_max={report['T_max']:.0f}K (> 500K)")
    if (max_q_gkg is not None
            and report.get("q_max_gkg", 0) > max_q_gkg):
        ok = False
        reasons.append(
            f"q_max={report['q_max_gkg']:.1f} g/kg (> {max_q_gkg:g})")

    # #1145: configurable ceilings that catch an unforced/underdamped core
    # drifting far outside any physical regime well before it reaches the
    # absolute-blowup thresholds above (or produces a NaN at all).
    if (max_wind_speed is not None
            and report.get("wind_speed_max", 0) > max_wind_speed):
        ok = False
        reasons.append(
            f"wind_speed_max={report['wind_speed_max']:.0f} m/s "
            f"(> {max_wind_speed:.0f})")
    if (max_temperature is not None
            and report.get("T_max", 0) > max_temperature):
        ok = False
        reasons.append(
            f"T_max={report['T_max']:.0f}K (> {max_temperature:.0f}K)")

    # A fallback that never stops is a different thing from the bootstrap
    # step: it reads 1.0 in EVERY chunk (no vdiff term, or wind_10m never
    # published), and costs +37-46 % sea salt for the whole run. Caught by
    # bounding the legitimate value rather than by exempting a case:
    # after the first simulated interval the flag can only be zero, and a
    # one-step interval — the one legitimate way to read 1.0 — can only be
    # the first. So this needs no timestep and no notion of a cold start,
    # which is what the earlier exemption needed and crashed on
    # (run.time_step: null). "The first" is ``is_bootstrap_chunk``, not
    # ``chunk_idx > 0`` (see the docstring: #903's variable-length edges
    # make chunk_idx a stale proxy for it after a resume).
    if (not is_bootstrap_chunk
            and report.get("emission_wind_model_level_frac", 0.0) > 0.5):
        ok = False
        reasons.append(
            "emission wind fell back to the lowest model level in "
            f"{report['emission_wind_model_level_frac']:.0%} of this chunk — "
            "the 10 m wind is not being diagnosed, so sea salt is ~40% high"
        )

    report["ok"] = ok
    report["reasons"] = reasons
    return ok, report


def print_report(report: dict) -> None:
    """Pretty-print a single ``check_health`` report to stdout."""
    days = report["elapsed_days"]
    years = days / 365.25
    status = "OK" if report["ok"] else "FAILED: " + "; ".join(report["reasons"])
    print(f"\n{'='*60}")
    print(f"  Chunk {report['chunk']} | Day {days:.0f} ({years:.2f} yr) | {status}")
    print(f"{'='*60}")
    print(f"  NaN vars:    {report['n_nan_vars']}/{report['n_total_vars']}")
    if "T_min" in report:
        print(
            f"  Temperature: {report['T_min']:.1f} - {report['T_max']:.1f} K "
            f"(mean {report['T_mean']:.1f} K, NaN {report.get('T_nan_frac', 0):.1%})"
        )
    if "wind_speed_max" in report:
        print(
            f"  Wind speed:  max {report['wind_speed_max']:.1f} m/s "
            f"(mean {report['wind_speed_mean']:.1f} m/s)"
        )
    if "q_max_gkg" in report:
        print(
            f"  Humidity:    max {report['q_max_gkg']:.2f} g/kg, "
            f"mean {report['q_mean_gkg']:.4f} g/kg "
            f"(NaN {report.get('q_nan_frac', 0):.1%})"
        )
    if "sfc_T_mean" in report:
        print(
            f"  Surface T:   {report['sfc_T_min']:.1f} - "
            f"{report['sfc_T_max']:.1f} K (mean {report['sfc_T_mean']:.1f} K)"
        )
    for key, label in (
        ("toa_lw_up_mean", "TOA LW up"),
        ("surface_lw_down_mean", "SFC LW down"),
        ("toa_sw_up_mean", "TOA SW up"),
    ):
        if key in report:
            print(f"  {label}:   {report[key]:.1f} W/m²")
    if "precip_conv_mean_mmday" in report:
        print(
            f"  Precip conv: mean {report['precip_conv_mean_mmday']:.4f} mm/day, "
            f"max {report['precip_conv_max_mmday']:.2f} mm/day"
        )
    if "emission_wind_model_level_frac" in report:
        # One bootstrap step in an N-step chunk reads 1/N; a run still falling
        # back reads ~1 in every chunk (#723).
        print("  Emis wind:   "
              f"{report['emission_wind_model_level_frac']:.3%} model-level "
              "(bootstrap step only; ~100% means the 10 m wind is missing)")
    print()
