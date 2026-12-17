# Run backends: machine-specific run loops outside jcm

`Model` integrates with one jitted `lax.scan` on every platform. On some machines the same
physics can run many times faster with kernels written for the hardware, at the price of a
second implementation of large parts of the model. `jcm.run_backends` is how such an
implementation plugs in from its own package. jcm contains none of it and needs to know
nothing about the machine.

[`jcm-metal`](https://github.com/climate-analytics-lab/jcm-metal), for Apple Silicon, is the
first one and the working example.

## Using one

```bash
pip install git+https://github.com/climate-analytics-lab/jcm-metal
python -m jcm.main +configuration=t63-echam-jam        # uses it if it can
python -m jcm.main ... run.backend=jax                 # never uses it
python -m jcm.main ... run.backend=metal               # uses it or fails, saying why
```

In Python the choice is `Model(..., run_backend="auto")`. The name of the backend that ran is
recorded in the output's provenance (`run_backend`).

## Writing one

A package registers an object under the `jcm.run_backends` entry-point group with a `name` and
two methods (`jcm.run_backends.RunBackend`):

- `unsupported_reason(model, request)` returns `None`, or in words why it cannot run this model
  on this machine. With `auto`, jcm then asks the next backend and finally uses its own loop.
- `run(model, request)` returns what `Model._run_from_state` returns, for the same arguments,
  which arrive as one `RunRequest`.

A third method, `prepare_chunk_io`, is optional. Chunked runs write each chunk's output on a
second thread while the next chunk integrates ([](chunked_run_io_overlap.md)); a backend whose
device cannot serve two threads uses it to hand over host copies instead.

A backend can be as small as "replace these two terms with faster ones, then call
`model._run_from_state`", or as large as a complete loop.

## Why the hook is here

- **The whole loop is the unit, not a term.** A backend that only swaps terms already has
  `ComposablePhysics.replace`. What it cannot do from there is keep arrays in its own memory
  between terms and steps, and on a machine where each hand-over to JAX is expensive that is
  most of the gain.
- **jcm keeps what surrounds the loop.** Argument checks, observers' tables, output
  conversion, health checks, checkpoints and provenance are the same code on every backend, so a
  backend cannot get them subtly wrong.
- **Derivatives always use jcm's loop.** A run whose inputs are traced is never offered to a
  backend, so `jax.grad` means the same thing everywhere.
- **A request is one object,** so adding an argument to the run does not break installed
  backends.

## Who guarantees that the results are the same

The backend does. jcm's loop and physics are the definition, and they change without regard to
the copies. A backend necessarily reaches into names that carry no compatibility promise, so it
should test itself against jcm's development branch, and it should notice by itself when the jcm
it finds is not the one it was compared with. `jcm-metal` fingerprints the jcm functions behind
each kernel and stops using a kernel whose functions have changed; its design page describes
the scheme, which is not specific to Metal.
