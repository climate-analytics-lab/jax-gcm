API
===

.. autosummary::
   :toctree: generated
   :recursive:

   jcm.model
   jcm.model.Model
   jcm.model.Model.date_from_sim_time
   jcm.predictions.ModelPredictions
   jcm.predictions.physics_output_fields
   jcm.predictions.gridded_trajectory_dataset
   jcm.dycore
   jcm.dycore.base.DynamicalCore
   jcm.dycore.dinosaur.DinosaurDycore
   jcm.dycore.pyses.PysesCamSEDycore
   jcm.physics_interface
   jcm.physics_interface.PhysicsState
   jcm.physics_interface.PhysicsTendency
   jcm.physics_interface.Physics
   jcm.checkpoint
   jcm.profiling

Initial conditions, forcing and post-processing
-----------------------------------------------

Library homes for the science the Hydra runner only adapts (see :mod:`jcm.runners`).

.. autosummary::
   :toctree: generated
   :recursive:

   jcm.configurations
   jcm.initial_states
   jcm.analysis
   jcm.forcing
   jcm.nudging
   jcm.diagnostics
   jcm.single_column_model
   jcm.sensitivity
   jcm.sensitivity_check
   jcm.diffusion.DiffusionFilter

Numerics for scheme authors
---------------------------

Singular operations whose derivative stays finite at an empty reservoir
(see :doc:`design/finite_derivatives`).

.. autosummary::
   :toctree: generated
   :recursive:

   jcm.guarded_math
