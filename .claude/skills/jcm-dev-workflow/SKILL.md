---
name: jcm-dev-workflow
description: End-to-end development workflow for jcm — atomic commits, the local test/lint gate, opening a PR linked to its issue, monitoring CI *and* the automatic Codex review, addressing feedback, and handing back for human review only once everything is green. Use for any code change destined for a PR.
---

# Development workflow

The loop, in order. Each step exists because skipping it costs a CI cycle, a
review round, or a wrong result.

```
size the effect (climate-impact fixes only) → branch → atomic commits
   → test + lint locally → adversarial self-review → push
   → PR (linked to issue) → monitor CI *and* Codex → fix/respond
   → re-review if substantial → ping human
```

## 0. Size the effect first — climate-impact fixes only

If the defect's only consequence is a shift in simulated means (not a crash,
NaN, conservation, gradient or API bug, and not something a Fortran-reference
unit test pins) and the fix will be more than ~200 lines or touch shared
numerics, **measure it before writing the PR** (rule in `CLAUDE.md`, "Size the
effect before building a climate-impact fix"):

```bash
# control, fix and a 1-ppm noise twin of the control, each on one GPU (~40 min T63L47 JAM)
python -m jcm.main +configuration=<host preset> init=from_state init.file=<jan warm state> \
  run.start_time=2000-12-31 run.total_time=30days run.chunk_days=5 run.save_interval=5 \
  run.output_averages=true run.monthly_means=false run.save_chunks=true \
  run.output_prefix=<dir>/mon  [+constants.grav=9.81000981]     # the noise twin only
```

The noise twin perturbs a **physical constant** (`+constants.grav`, 1 ppm above
the 9.81 default) because `constants` is applied before the model is built and
is read by every host, so it seeds divergence identically in JAM, 2M, 1M and
SPEEDY configurations; a `++physics.<term>.<lever>` key is silently unused by a
term-list preset and would give a bit-identical twin. 1 ppm of gravity is far
below any threshold here, so the twin measures only the chaotic drift.

`run.monthly_means=false run.save_chunks=true` are required, not optional: the
T63 presets inherit `run=longrun`, whose monthly streaming rejects a 5-day save
interval that starts on 31 December and would not write the day 5–10 chunks.

Compare global area-weighted means of burdens, AOD, LWP/IWP, precipitation and
TOA fluxes for the days 5–10 chunks (before the trajectories diverge) and the
30-day mean. Proceed only if something moves ≥ 1 % (TOA ≥ 0.5 W m⁻²) **and**
≥ 3× the noise twin's drift; otherwise close the issue as an accepted
limitation with the numbers on the design page. The devbox warm states and the
A/B launcher are in the `devbox-jcm-runs` skill.

## 1. Work locally, committing atomically

Branch off `dev` (not `main` — clean releases are merged to `main` and
tagged). Never commit directly to `dev` or `main`.

One logical change per commit, each self-contained and passing tests on its
own. A commit message says **why**, not what the diff already shows: the
reference formulation being matched, the failure that motivated a guard, the
alternative rejected and the reason. When a change encodes a scientific
decision, that reasoning belongs in the commit *and* in a comment — see the
"Think Before Coding" and documentation rules in `CLAUDE.md`.

Stacking several subtasks on one PR is fine and often easier to review than a
chain of dependent PRs — say so in the PR body so the reviewer knows the
commits are separable.

## 2. The local gate — run this before every push

```bash
ruff check .                          # MUST be clean; it is the only linter
JAX_PLATFORMS=cpu pytest -n 12        # full suite, ~2 min
JAX_PLATFORMS=cpu pytest -n 12 -m "not slow"   # fast subset while iterating
```

**`JAX_PLATFORMS=cpu` is required** on this GPU host. Without it every xdist
worker grabs the same GPU and you get `CUDA_ERROR_OUT_OF_MEMORY` /
`dnn_support != nullptr` `RET_CHECK` failures from XLA. The unit tests are
small column-mode integrations that run faster on CPU than they would
round-tripping through the device.

- `-n 12` is the local default; `-n auto` picks from visible CPUs; `-n 0` (or
  omitting `-n`) forces one process when you need ordered output or are
  chasing a flake.
- Coverage: `JAX_PLATFORMS=cpu pytest -n 12 --cov=jcm --cov-fail-under=90`,
  then `coverage report --fail-under=90`. The second command is the one that
  reliably fails: `fail_under` is judged at the reported precision, which is
  why both rcfiles set `[report] precision = 2` (#786).
- Tests are `*_test.py`, co-located with the module, `unittest.TestCase` run
  under pytest. Root `conftest.py` clears `jcm` imports between tests to stop
  state leaking.
- Mark tests over ~1 min `@pytest.mark.slow`.

**Slow-test budget.** The slow suite only grows; nothing retires a test once
added, so an oversized one is permanent cost on every PR forever (#1143: the
`rest` shard passed 90 minutes). Before adding a test to the slow suite —
and when touching an existing one — check `pytest --durations=25 <file>`
(one test per process, so compile is counted the way CI counts it) and size
it down before it lands, not after:

- Use the smallest grid/level count that still exercises the invariant
  (T21 or T21L8 for a generic physics path; a bare column where the
  physics doesn't need a grid at all) and the fewest steps/days — most
  physics invariants show up in the first step or two, not after a
  multi-day integration. Compile, not simulated time, dominates wall clock
  for most of these tests, so cutting steps alone rarely helps; cutting
  the number of *distinct* jitted configurations does.
- Build one compiled model per class (a module/class-level fixture, or a
  shared object reused across assertions) instead of one per test method.
  `jax.jit` on a bound method with `self` as a static arg (the common
  pattern in `jcm/model.py`) gives a free dispatch-cache hit on a second
  call with the same object and the same static args (`save_interval`,
  `total_time`, ...) — reusing the object, not just the config, is what
  cashes that in.
- Never run the same integration twice to assert on it twice. If two test
  methods both need "a model that ran N steps", run it once (in a shared
  fixture or by merging the methods) and check both invariants against
  the one result.
- A single slow test should stay **well under a minute** locally. If it
  cannot without weakening an assertion or testing a different invariant
  than its name claims, that is a legitimate stopping point — document
  *why* in the test's docstring (what it actually needs the size for) so
  the next pass doesn't re-measure the same conclusion from scratch.

**CI thresholds**: ruff gates the run, then the fast tests at **90%**
coverage and the slow tests at **80%** (pull requests only) run in parallel
behind it — the slow suite as three path shards (`slow-tests-radiation`,
`slow-tests-physics`, `slow-tests-rest`, defined in `tools/ci/slow_shards.py`)
whose coverage the
`slow-coverage` job combines before enforcing the floor. A separate
`extras-tests` job installs every optional extra and runs the tests they gate
(`JCM_REQUIRE_EXTRAS=1 pytest -m requires_extra`, no coverage floor), on
every PR and push to `main`/`dev`; gate a test on an extra only with
`@pytest.mark.requires_extra(...)`, since every job fails any other gate. On
a PR, if the fast suite goes red the run is cancelled, taking
the slow suite and `extras-tests` with it, and `fast-tests` itself reports as cancelled rather
than failed (the failing step is still red inside it). A cancelled slow result
therefore never means *passing* — and never means *the fast suite failed*
either, since `cancel-in-progress` cancels it the same way when your next push
supersedes the run. Open `fast-tests` before concluding anything. `push` triggers the workflow on
`main`/`dev` alone, so a feature branch gets no CI until its PR exists: run
the full suite locally before opening one, or the PR is the first thing that
has ever tested it.

A test that reaches an external host at test time gets
`@pytest.mark.requires_network` (registered in `pyproject.toml`) instead of
letting a remote outage fail the run: `jcm/data/mirror/conftest.py` probes
the host once per session and skips every marked test with a reason naming
it when unreachable (#1152's stopgap for the six `svn-ccsm-inputdata`
CAM6-SOA tests; the real fix there — a packaged fixture that never touches
the network — is still open).

**Lint before every push, always.** `ruff check .` takes seconds; a lint
failure in CI burns a full cycle on something reported instantly locally.
Treat it as part of the definition of done.

Beyond the suite: a change to physics or numerics needs a **representative
run**, not just green tests. Verify conservation/physical correctness, and for
anything performance-related use `jcm-benchmark` — never quote the cumulative
`sim days/hr` line.

## 3. Adversarial self-review — before the first push, and before any re-push that changes code

Codex reviews every push and its credits are finite. A finding Codex makes
that a local reviewer would have made is a credit burnt and a review round
lost (hours, with CI in the loop). So before `git push`, on the branch:

```
/code-review high        # multi-angle finders + one verifier per finding, diff vs upstream
```

**Only from an Opus or Sonnet session.** `/code-review` forks the invoking
session on the same model with its full context, and fans out the same way;
from a Fable session it spends Fable tokens at full context and has exhausted
a session limit. On a Fable session run the same review as an explicit
`model: opus` general-purpose agent that posts one `gh pr review --comment`
(recipe in `jcm-local-ci`, "Local Claude review").

Treat the output exactly like a Codex review (step 6): fix every CONFIRMED
finding, sweep for the same mistake elsewhere, and for anything you decide
not to change record *why* in the commit or PR body — a finding refuted once
locally is not re-argued with Codex later. Every fix the review produces
goes back through step 2 — `ruff check .` and the tests — before the push:
a review-suggested change is untested code until it does. If the fixes
were more than trivial, run the review again too. Only then push. If a
diff must go up before the review is clean (to share it, to reach GPU CI),
open the PR as a **draft** and say so in the body; the rule still applies
to the next push.

Scope: any change to executable code, wherever it lives — `jcm/`, `tools/`,
`utils/`, `validation/`, `docs/generate_docs.py`, `.claude/skills/*/scripts`,
workflows, root scripts such as `run_benchmarks.sh`; the list is
illustrative, not a boundary. Docs-only and comment-only changes are exempt.

## 4. Push and open the PR

```bash
git push -u origin <branch>
gh pr create --base dev --title "..." --body "..."
```

**Link the issue** so it closes on merge: `Closes #NNN` (or `Refs #NNN` for
partial work) in the body. If the PR covers a subtask of a tracking issue, say
which.

Write the body for the reviewer: what changed, **why this approach over the
alternatives**, the decision anyone would second-guess, measured cost for
anything performance-affecting, and what you verified. Implementation-specific
detail and gotchas go here; general design goes in `docs/source/design/` per
`CLAUDE.md`.

## 5. Monitor CI *and* Codex — both, from one watcher

A Codex review arrives **automatically** on push; it is not triggered by you.
Watch for both, because green CI with unaddressed Codex findings is not done.

```bash
# CI checks
gh pr checks <PR> --watch

# Codex posts as a REVIEW with inline comments, not as an issue comment --
# `gh pr view --json comments` will NOT show it.
gh api repos/climate-analytics-lab/jax-gcm/pulls/<PR>/reviews \
  -q '.[] | "\(.user.login) | \(.state) | \(.submitted_at)"'
gh api repos/climate-analytics-lab/jax-gcm/pulls/<PR>/comments \
  -q '.[] | "### \(.path):\(.line)\n\(.body)\n"'
```

Arm a persistent `Monitor` that polls both and emits a line per new check
result or new review comment, exiting when checks are complete *and* a review
has landed. Make the filter cover **failure signatures too** — a watcher that
matches only success is silent through a crash, which looks exactly like
"still running".

## 6. Fix CI, respond to Codex

Fix every CI failure. Do not re-push hoping it was a flake; if you believe it
is one, say why.

For each Codex finding: **verify it against the code before acting.** They are
usually right and often catch real defects, but not always — confirm the
failure it describes is reachable. Verify against the *code*, not against
your notes or memory: a finding that contradicts something you believe is
the highest-value kind, because one of the two is stale and it may not be
the finding. Then either fix it, or reply explaining
concretely why it does not apply. Never silently ignore one.

Findings are labelled P1/P2/P3. P1s block. Reply on the PR summarising what
you changed for each, so the human reviewer can see the loop closed without
re-deriving it.

**Fix the class, not the instance.** Before calling a finding done, grep for
the same mistake elsewhere — a reviewer reports the instance they happened to
look at, not every occurrence. This is the single most common way a review
round gets repeated: in one session the *same* review loop re-reported a
NaN-check hole fixed in one file and left in another, and an
`sys.executable`-vs-run-interpreter assumption fixed in one script and left
in its sibling. Both were avoidable with one grep.

**Enumerate the category; do not grep for the forms you were shown.** This
is the part that is easy to get wrong, and getting it wrong looks exactly
like having done the sweep. Grepping for the specific strings in the review
comment finds only what you already knew about.

The same session ran three rounds of one defect — diagnostics reading
step-start state under operator splitting — because each sweep searched the
reported spellings (`state.tracers`, then `clouds.qc`) instead of asking
"which prognostic fields does any diagnostic read?". The third round finally
enumerated *every* `state.<field>` access in *every* diagnostics-category
term and produced a table with a verdict per site. That table is the
deliverable; a grep hit-count is not.

So: name the invariant ("a diagnostic must report the state as saved"), list
every place that invariant could be violated, and check each — including the
ones that turn out fine, because "already correct" is a result worth
recording. If your fix added a mechanism, check you consumed *all* of it: in
that session the new accumulator already carried the wind and humidity
tendencies that the next round's findings were about.

**Check the invariant at each USE, not at each textual read.** The same
session's fourth round was a value that arrived as a *parameter*, three lines
from a call site fixed two commits earlier — no grep over `state.<field>`
could have found it, because the source text at that point said
`temperature`. Enumerating reads finds direct accesses; it misses anything
passed in, aliased, or defaulted. When the invariant is about *provenance*
("is this value the post-physics one?"), follow the values, not the
spellings.

## 7. Re-request review when the response is substantial

If the fixes were more than trivial, ask for another pass with a comment
containing exactly:

```
@codex review
```

Then monitor again (step 5). Repeat until a review comes back with nothing
material.

## 8. Hand back to the human only when green

Ping the user for review once **all** of:

- CI checks pass
- Codex has no outstanding material findings
- `ruff check .` is clean and the full suite passes locally
- docs updated in the same PR if user-facing behaviour changed (`CLAUDE.md`:
  documentation lives with the change)
- every issue in the PR's `Closes` list has its science-register citations
  cleared (`python docs/tracked_gaps.py cites NNN` lists the citing pages via
  the register parser; rewrite each entry in the present tense, drop the
  token) — the close-hook files a follow-up issue otherwise (`CLAUDE.md`:
  closing an issue clears its register citations)

Then summarise: what landed, what was measured, what you decided and why, and
anything you are still unsure about. Flag open questions explicitly rather
than letting them pass as settled — an unflagged uncertainty is worse than a
known gap.

## Related skills

- `jcm-run` — driving the model (config groups, Hydra traps)
- `jcm-benchmark` — measuring throughput without fooling yourself
- `devbox-jcm-runs` / `derecho-jcm-runs` / `kubernetes-jcm-runs` —
  machine-specific execution
