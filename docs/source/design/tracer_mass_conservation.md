# Tracer-mass conservation in the dinosaur backend

The global water budget of a run closes when the dynamics neither creates nor
destroys ``∫ q·dp`` — then ``P − E + dPW/dt = 0``, with ``P`` and ``E`` the
fluxes the physics applies. The physics side closes by construction:
column by column, the applied water tendency is the diagnosed ``E − P`` plus
the ledgered positivity source of {doc}`water_positivity_conservation`. This
page states what the dinosaur backend conserves, how, and why the
semi-Lagrangian (SL) step needs a fixer for every species it transports,
humidity included.

## What each piece conserves

| piece | species | conserved | how |
|---|---|---|---|
| Eulerian transport (IMEX-RK SIL3; SPEEDY) | modal ``specific_humidity`` | ``∫ q·dp`` (measured residual 2e-4 mm/day at T31L8) | spectral flux-consistent transport; no fixer |
| projection of the physics tendency, ``T(P)`` | modal fields | per-level global mean exactly; ``∫ q·dp`` to < 1e-4 mm/day (−3.8e-7 kg/m² per step at T63L47) | the spectral transform keeps the ``(0, 0)`` coefficient |
| hyperdiffusion | modal fields | per-level global mean | the filters do not touch the ``(0, 0)`` coefficient |
| SL transport + the local (Bermejo–Conde) fixer + ``_fix_nodal_tracer_mass`` | nodal tracers (``specific_humidity`` under ``dycore.nodal_humidity``, the default; cloud condensate, number, aerosol, gases) | ``∫ q·dp`` per tracer, to round-off | cubic vertical interpolation and the local fixer inside the transport step, then the proportional global fixer closes the remainder |
| SL transport + ``_fix_humidity_mass`` | modal ``specific_humidity`` (``nodal_humidity: false``) | ``∫ q·dp``, to round-off | cubic vertical interpolation, then the same proportional fixer on the coefficients |
| ``_conserve_global_mean_ps`` | ``ln pₛ`` | the global mean of ``ln pₛ``, not of ``pₛ`` | resets the ``(0, 0)`` coefficient; global-mean ``pₛ`` wanders by ±3 Pa over two weeks with no drift |

Both global-fixer passes restore the global mass to its **post-physics,
pre-transport** value: the reference is ``state + dt·T(P)``, so the physics'
sources and sinks stand and only what the transport and filters added or
removed is taken back. Each is one global factor per species per step
(Diamantakis & Flemming 2014, the proportional fixer), clipped to [2/3, 1.5].
A factor outside that band is not transport error, and the clip lets it
surface in the budget diagnostics rather than be absorbed. A dry or empty
field passes through with factor exactly 1. Humidity is stored on the grid
by default (``dycore.nodal_humidity``, see below) and is then one of the
nodal tracers, local fixer included. A spectral humidity
(``nodal_humidity: false``) has its integral taken over ``to_nodal`` of the
modal coefficients with the nodal tracers' quadrature and ``dp``; the factor
scales the coefficients, and the transform is linear, so the gridpoint field
and its integral scale exactly.

For the nodal tracers, the local (Bermejo–Conde) fixer of
{mod}`jcm.dycore.dinosaur.tracer_mass_fixer` runs first, inside the
transport step itself, and removes almost all of the error at the sharp
features that produced it (see "Why the nodal tracers also need a *local*
fixer" below); ``_fix_nodal_tracer_mass`` then closes whatever that
correction's weights could not absorb, plus the small change in ``dp`` from
the implicit gravity-wave solve that runs after transport. With the local
fixer on this global pass is ordinarily a round-off-to-sub-percent residual
rather than the correction itself.

## Why humidity needs a fixer

SL transport is advective-form, ``q(arrival) = q(departure point)``.
Interpolation at the departure point is not mass-conserving. The nodal
tracers' fixer exists because, with the quasi-monotone limiter, the error is
one-signed wherever sinks leave sharp minima.

Humidity has a one-signed error of its own, in the vertical. Lagrange-linear
interpolation between two levels over-reads a convex profile by about
½·d·(Δσ − d)·∂²q/∂σ², for a displacement ``d`` within a layer of depth
``Δσ``. That is positive whatever the direction of the vertical motion.
Specific humidity falls off roughly as a power of σ, so it is convex through
the troposphere. Every SL step with linear vertical interpolation therefore
adds water: about 1 % of the column per day.

The physics never sees this water arrive, so it shows up only as a budget
residual: steady precipitable water with ``P − E`` positive. Measured at
T63L47 from the Stage-1 ECHAM warm states (one step attributed piece by piece,
and dynamics-only steps), in mm/day:

| configuration | linear vertical | cubic vertical | cubic + humidity fixer | Eulerian |
|---|---|---|---|---|
| 2M, full model (50 steps) | +0.236 | +0.001 | 0 (round-off) | — |
| 2M, dynamics only (20 steps) | +0.258 | −0.008 | — | −0.0006 |
| 1M, dynamics only | +0.246 | −0.011 | — | +0.0002 |
| JAM, dynamics only | +0.252 | −0.023 | — | — |
| SPEEDY T31L8, full model | +0.201 | — | — | +0.0002 |

The saved output of the same configurations carries the matching residual,
``P − E + dPW/dt = +0.22`` to ``+0.24`` mm/day (about 9 % of ``P``), in every
ECHAM package and season. Turning off the limiter, changing the horizontal
interpolation order, adding departure iterations or removing off-centring
changes nothing; only the vertical order matters.

## Humidity on the grid

ECHAM keeps humidity on the grid: ``qm1`` is a gridpoint field moved by
``tpcore`` (``mo_tpcore.f90``), and ``hdiff`` (``mo_hdiff.f90``) diffuses only
vorticity, divergence and temperature. The dinosaur core therefore carries
``specific_humidity`` as a nodal SL tracer by default (``dycore.nodal_humidity``):
the same departure-point interpolation, quasi-monotone limiter, local fixer and
global proportional fixer as the other nodal tracers, no hyperdiffusion, and a
spectral projection only where the dynamics needs it, once per step for the
virtual-temperature coupling (dinosaur's
``_semi_lagrangian_nonadvective_terms``).

Stored as spectral coefficients instead, every gridpoint physics increment of
humidity is projected onto the basis before it is added. At T63L47 in January
that projection drops 58 % (850 hPa) and 48 % (500 hPa) of the variance of the
per-step humidity increment in 30°S–30°N, and the dropped part is the
grid-scale pattern of convective drying: a raining column is not dried
locally, keeps raining, and the precipitation, condensate and cloud fields
carry a stationary grid-scale checkerboard pinned by the gridpoint-only inputs
(the land-sea tiles, the nodal condensate). Measured over a January (days
2–30, monitor warm state, the M7 preset ``t63-echam-jam``), spectral → gridpoint humidity:

| | spectral | gridpoint |
|---|---|---|
| share of zonal precipitation power beyond the truncation (k ≥ 64, 30°S–30°N) | 0.038 | 0.010 |
| warm-pool RMS of precipitation minus its 4-neighbour mean, relative | 0.35 | 0.19 |
| the same, coastal and land cells | 0.67 | 0.33 |
| precipitation pattern correlation / RMSE vs GPCP January | 0.668 / 2.87 mm/day | 0.696 / 2.54 mm/day |

The cloud climate changes with it (shortwave cloud forcing −53 → −63 W/m²,
850 hPa cloud fraction 0.12 → 0.17 in the same January), so the cloud
parameters are calibrated with gridpoint humidity. The run-to-run spread of
the stippling metric, from a second January with doubled hyperdiffusion, is
about ±0.03; hyperdiffusion itself does not affect it.

Checkpoints of either representation restore under the other: the loader
identifies the stored humidity by shape and converts it
(``jcm/checkpoint.py::_migrate_humidity_representation``; a spectral field is
clipped at zero on the grid, where the physics never saw its Gibbs negatives).

## Why the nodal tracers also need a *local* fixer

A single global factor cannot tell a region whose own transport error caused
the correction from a region that merely shares the tracer: it scales every
cell by the same amount regardless of which cells the error came from. With
the quasi-monotone limiter the error is one-signed wherever a sharp,
near-zero minimum sits next to a sink the clipped cubic undershoots at —
exactly the geometry of cirrus, a cold model top, or aerosol near a point
source — so the proportional fixer returns that one-signed creation by
draining mass from wherever the *same tracer* happens to be large and
smooth, even though that smooth region's own transport was essentially
exact. Measured on a short CPU case (two T21 grids, one SL step from the
dycore's own random-seeded rest-atmosphere-plus-noise state;
``jcm/dycore/dinosaur/tracer_mass_fixer_test.py`` carries the unit-level
numbers behind this page's figures): a patchy species' limiter creation
grows to ~2 %/step over a few steps of
wind spin-up — the same order as the 0.44 %/step (``qi``) and 0.22 %/step
(coarse sea salt) measured on a real T63L47 JAM state (#1062) — while a
smooth, large-mass species in the same composition has its own transport
error stay at 0.1 %/step or below.

The fixer here is the IFS's local (Bermejo & Conde 2002, MWR 130, 423;
Diamantakis & Flemming 2014, Eqs. 5-6) correction,
{mod}`jcm.dycore.dinosaur.tracer_mass_fixer`: the mass error of the
high-order (quasi-cubic, quasi-monotone) solution is removed where it
departs from a low-order (linear, unlimited) interpolation of the *same*
input field along the *same* departure points — i.e. at the sharp features
that produced it, not in proportion to the field everywhere. It is applied
inside ``semi_lagrangian_transport`` itself, as a mixin ahead of the
log-pressure vertical interpolation in the MRO so it reads exactly the
departure points and nodes the transport used — a plain post-processing pass
outside the transport step would have to re-derive or duplicate them.
Dinosaur's transport returns the low-order field alongside the high-order one
from the same departure-point stencils, and all tracers are corrected in one
batched pass. Of the two stages of the Crank-Nicolson RK2 step only the
corrector is fixed: its tracers are the step's (tracers have no non-advective
or implicit terms), and the predictor's are discarded. On hybrid grids the
predictor's humidity and condensate do enter the dynamics' virtual-temperature
coupling; leaving them unfixed changes a three-step T21L47 state by 1.8e-4
(temperature) and 8.4e-4 (divergence) relative, against 1.1e-4 and 6.9e-4
for a 1e-7 perturbation of the initial state, and is bit-identical on sigma
grids. On the same short
case, it reduces the patchy species' residual (what is left for the global
pass to close) by roughly 40-50 % at these early, still-growing steps — in
the same direction as, if smaller than, the ~60 % reduction a prototype of
this fixer measured against the real T63L47 JAM state in the #1062
discussion, where the field's patches are more developed. The smooth
species' own residual drops to round-off (|residual| ≲ 1e-5), because its
high- and low-order interpolants already agree almost everywhere: there is
nothing for the weights to act on, so nothing is taken from it on another
species' account.

The correction can only reach ``0 ≤ λ ≤ 1`` of the way from the high- to the
low-order value at each weighted cell (Diamantakis & Flemming 2014's own
bound): a single, highly concentrated feature can need more correction than
its own weighted cells can supply, in which case ``λ`` clips at 1 and the
remainder is left for the global proportional fixer — by construction a
smaller remainder than the fixer would otherwise have to redistribute, and
confined to the feature itself rather than spread over the whole field.
``jcm/dycore/dinosaur/tracer_mass_fixer_test.py`` covers this with a
dedicated locality test: a uniform background tracer far from an isolated,
sharply-advected patch is unchanged to float32 round-off, in contrast to the
global factor, which would still scale it. The fixer is differentiable
(``jax.jit``/``jax.grad`` finite-gradient test, including the guarded
zero-capacity case of a perfectly uniform field) and exact-conserving to the
same round-off the global fixer reaches when its own capacity suffices.

## Why cubic vertical interpolation as well as the fixer

One global factor cannot undo a spatially structured error. Linear
interpolation's gain sits where vertical displacement and curvature are
large. A fixer alone would leave that local moistening in place and remove
the same amount everywhere else in proportion to ``q``.

Cubic vertical interpolation removes the systematic part at its source. It is
4-point Lagrange in reference σ, degraded to linear in the first and last
cells: dinosaur's ``vertical_order="cubic"`` and the IFS rule (Ritchie et
al. 1995; IFS Documentation Cy48r1, Part III). The fixer then closes the
small remainder to round-off. Cubic needs four levels, so a grid with fewer
levels defaults to linear.

The same interpolation transports temperature and winds. Temperature is
concave in σ through the troposphere, so linear interpolation under-reads it.
In the dynamics-only steps the mass-integrated ``c_p·T`` change over the
dynamics step is:

| | linear vertical | cubic vertical | Eulerian |
|---|---|---|---|
| 2M | −14.2 | −2.0 | −4.1 |
| 1M | −13.6 | −3.0 | −2.6 |
| JAM | −13.2 | −2.1 | — |

All in W/m². Kinetic energy behaves alike across the variants, so the total
energy change is ≈ −11 W/m² with linear and ≈ 0 with cubic.

Cost on CPU at T63L47 (32 cores, ECHAM 2M tracer set): the dynamics step
takes 1.34 s with cubic against 0.84 s with linear, and the humidity fixer
adds 0.02 s. A full ECHAM step is about 3 s, so the whole change costs about
20 %. The GPU cost is not measured here.

## The reference

ECHAM6's default transport, ``tpcore`` (``control.f90``: ``iadvec = tpcore``),
is the flux-form semi-Lagrangian scheme of Lin & Rood (1996). It moves ``q``,
``xl``, ``xi`` and the tracers with mass fluxes consistent with the continuity
equation, and corrects the air mass (``scan1.f90``: ``psm1cor``, ``pscor``;
``mo_tpcore.f90::tpcore_tendencies``), so water is conserved by construction.

ECHAM's semi-Lagrangian option applies a mass fixer to the same species
(``mo_semi_lagrangian.f90::mass_fixer``, ``fixer``). That is the Rasch &
Williamson (1990) form, ``q_fix = α·F·q₂·|q₂ − q₁|^β``, with ``F = 1, β = 1.5``
or ``F = η, β = 1``. **That form is not implemented**; the local nodal-tracer
fixer above is the IFS's Bermejo & Conde (2002) weighting instead
(Diamantakis & Flemming 2014's other candidate), chosen because jcm already
needed the same high/low-order comparison machinery for the proportional
fixer the nodal tracers carried before this page's local-fixer section, and
because Diamantakis & Flemming report it performing at least as well as
Rasch & Williamson's form for the IFS's own tracers. Both put the correction
where the transport changed the field relative to a reference solution; they
differ only in which reference (ECHAM's own two-time-level value vs. the
same-step linear interpolant).

## Configuration

- ``dycore.sl_vertical_interpolation``: ``null`` (default; cubic, linear below
  four levels), ``cubic`` or ``linear``. Under ``DinosaurDycore(sl_options=)``
  it is ``vertical_interpolation_order``.
- ``dycore.nodal_humidity``: default ``true`` (humidity on the grid, under the
  nodal tracers' fixers). Under ``sl_options`` it is ``nodal_humidity``.
- ``dycore.humidity_mass_fixer``: default ``true``; acts only on a spectral
  humidity (``nodal_humidity: false``). Under ``sl_options`` it is
  ``humidity_mass_fixer``.
- ``dycore.local_mass_fixer``: default ``true``. Under ``sl_options`` it is
  ``local_mass_fixer``; off runs the nodal tracers through the global
  proportional fixer alone, as before this page's local-fixer section.
- ``dycore.sl_max_lat_shift`` / ``dycore.sl_max_vertical_shift``: the stencil
  windows of the interpolation, in grid cells per step (``max_lat_shift`` /
  ``max_vertical_shift`` under ``sl_options``). Dinosaur limits the
  displacement an interpolation sees to the window: a departure further away
  is evaluated at the window's edge, identically on its gather path (one GPU
  or CPU device) and its matmul path (TPU, and any sharded ``spmd_mesh``), so
  a run transports the same way on every backend. On the matmul path the
  window is also the size of the interpolation matmul: on one TPU v5e chip
  ``t63-echam-rrtmgp-2m`` takes 12.8 s per simulated day with a vertical
  window of 2 and 20.6 s with 6. The defaults are therefore the smallest
  windows the flow cannot reach. Meridionally that is the rows a 350 m/s wind
  crosses in one step, which no model state exceeds (2 at T63 with a
  12-minute step; the largest displacement measured there is 0.37 rows, in
  the winter stratopause jet). Vertically it is one level per 600 s on 47
  levels, scaled with the number of levels: 2 at L47 with a 12-minute step,
  where the largest displacement over 14 January days of
  ``t63-echam-rrtmgp-2m`` from a spun-up state (73 million arrival points,
  sampled every 4 hours) is 0.46 levels, over the Himalaya near 500 hPa, and
  0.11 levels above 100 hPa. No departure or trajectory midpoint in that
  sample would be limited by a vertical window of 1, 2, 3, 4 or 6. Other
  seasons and resolutions were not sampled; a run that doubts the margin
  sets a wider window.
- ``sl_options["mass_fixer"] = False`` switches every fixer off, local and
  global alike (``DinosaurDycore.local_mass_fixer`` and
  ``humidity_mass_fixer`` both AND their own flag with this master switch).
- All three are ignored by the Eulerian core, whose step is unchanged: SPEEDY
  runs are bit-identical with or without them.

## Tracers whose physics imposes a value

``TracerSpec.conserved`` (default ``True``) says whether the dynamics may
restore a tracer's global ``∫ q·dp``. Both fixers assume the pre-transport
mass is the right target, because the physics changes it only through explicit
sources and sinks. A tracer whose physics imposes a *value* breaks that
assumption: an age-of-air clock gains a constant per unit time everywhere, and
a tracer relaxed to a profile is pinned to it, so the pre-transport mass is
simply the previous value and rescaling to it undoes the imposed rate (a clock
run through the global fixer advanced at 0.44 of its rate over a year;
a profile-held tracer drifted by 7 % in two years). A tracer declared
``conserved=False`` is therefore left out of **both** stages — the local
Bermejo–Conde correction (``BermejoCondeTracerTransport.mass_fixed_tracers``)
and the global proportional factor (``_fix_nodal_tracer_mass``) — through one
set, ``DinosaurDycore.mass_fixed_tracers``. It is still transported on the
grid and still passes the quasi-monotone limiter; only the mass restoration is
skipped.

Where the flag applies:

- Two terms declaring one tracer must agree on every field including
  ``conserved``; ``ComposablePhysics.required_tracers`` raises on a mismatch.
- The set is part of what the transport bakes in, so assigning
  ``dycore.tracer_specs`` with a changed set of non-conserved tracers (a physics
  swap) rebuilds the transport like a changed tracer set does.
- ``specific_humidity`` is the prognostic water species, not a
  physics-declared tracer: nodal humidity is always in the fixed set and a
  modal humidity is always handled by ``_fix_humidity_mass``, controlled only
  by ``humidity_mass_fixer``. Declaring it ``conserved=False`` raises.
- The Eulerian core runs no fixer, and the pySES backend carries every tracer
  as a passive pySES tracer with no jcm-side mass fixer, so the flag has no
  effect on either. ``budget_dyn_<sp>`` (the transport-leak gauge) is computed
  from the saved state independently of the fixers, so a non-conserved tracer
  that has a gauge will show its imposed-value change there as dynamics
  leakage; do not read it for such a tracer.

To check a run, take the global means of the saved daily output:
``S = P − E + dPW/dt``, with ``P`` = ``surface_exchange.precipitation``,
``E`` = ``surface_exchange.evaporation``, and ``PW`` from ``specific_humidity``
plus the prognostic condensate with Δp from ``pressure_half``. ``S`` should be
zero to the precision of the daily means.

## References

- Bermejo, R. & Conde, J. (2002). A conservative quasi-monotone
  semi-Lagrangian scheme. *Mon. Wea. Rev.* 130, 423–430.
- Diamantakis, M. & Flemming, J. (2014). Global mass fixer algorithms for
  conservative tracer transport in the ECMWF model. *Geosci. Model Dev.* 7,
  965–979.
- Lin, S.-J. & Rood, R. B. (1996). Multidimensional flux-form semi-Lagrangian
  transport schemes. *Mon. Wea. Rev.* 124, 2046–2070.
- Rasch, P. J. & Williamson, D. L. (1990). Computational aspects of moisture
  transport in global models of the atmosphere. *Q. J. R. Meteorol. Soc.* 116,
  1071–1090.
- Ritchie, H., Temperton, C., Simmons, A., Hortal, M., Davies, T., Dent, D. &
  Hamrud, M. (1995). Implementation of the semi-Lagrangian method in a
  high-resolution version of the ECMWF forecast model. *Mon. Wea. Rev.* 123,
  489–514.
- ECMWF (2023). IFS Documentation Cy48r1, Part III: Dynamics and numerical
  procedures.
