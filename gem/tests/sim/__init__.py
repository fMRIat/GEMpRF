"""Ground-truth simulation harness for GEM-pRF (plan Phase T, `.claude/plans/multiparam-models-plan.md`).

`reference` is an independent NumPy implementation of the pRF forward models. It deliberately imports
nothing from `gem`, so GEM is tested against a separate implementation of the published equations,
not against itself. It follows GEM's conventions for coordinates, HRF, timing and nuisance regressors
so that noise-free data generated here is fitted exactly by a correct GEM.

`scenarios` builds parameter sets and noisy datasets from seeds; `fixtures` writes them as NIfTI plus
a ready GEM config for runs on the GPU server; `evaluate` scores GEM estimates against the truth.
"""
