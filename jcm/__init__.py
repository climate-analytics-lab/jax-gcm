# First, before anything can create a jax backend: on jaxlib [0.10, 0.12.1)
# XLA:CPU's YNNPACK fusion returns wrong results without an error, and the
# flag that turns it off is read only when the first backend is created.
from jcm._xla_cpu_ynn import disable_faulty_ynn_fusion

disable_faulty_ynn_fusion()

# Second, before anything is traced: jax older than 0.12.1 differentiates a
# quotient through ``y**-2``, which is ``inf`` in float32 for ordinary small
# and large denominators (jcm/_jax_division_rule.py).
from jcm._jax_division_rule import install_division_rule  # noqa: E402

install_division_rule()

from jcm.model import Model, ModelPredictions, RunState  # noqa: E402
from jcm.prescribed_state_model import (  # noqa: E402
    PrescribedStateModel,
    PrescribedStatePredictions,
)
from jcm.single_column_model import SCMPredictions, SingleColumnModel  # noqa: E402
from jcm.utils import (  # noqa: E402
    create_initial_tracers,
    create_single_column_state,
    load_states_from_xarray,
)

# No logging configuration here, deliberately. A library emits records and
# leaves handlers and levels to whoever assembles the process; the
# ``basicConfig`` that used to sit here set a format on the *root* logger for
# every importer. It could not even have served the CLI, which is the one
# place jcm is the application: Hydra's ``job_logging`` runs ``dictConfig``
# with a ``root:`` section, which replaces root's handlers outright. The CLI's
# knob lives in ``runners._apply_log_level`` instead. Enforced by
# ``model_test.TestModelLogging``.

__version__ = "3.1.0"

__all__ = [
    "Model",
    "ModelPredictions",
    "RunState",
    "PrescribedStateModel",
    "PrescribedStatePredictions",
    "SCMPredictions",
    "SingleColumnModel",
    "create_initial_tracers",
    "create_single_column_state",
    "load_states_from_xarray",
]
