"""Backend-agnostic GEM algorithm pieces (plan §9, `.claude/plans/multiparam-models-plan.md`).

Everything in ``gem.core`` works on NumPy or CuPy arrays alike (the array namespace is taken from the
inputs), does no I/O, reads no config and contains no CUDA. Only operations that also exist in
``keras.ops`` are used (matmul, svd/pinv/solve, argmax, where, take), so the package can later be ported
into prfmodel (popylar-org/prfmodel) as a fitter without re-deriving the numerics.

Modules
-------
quadratic_refine  GEM's non-iterative fine fit for any number of parameters, and its trust region
coverage          per-vertex stimulus coverage of a pRF
two_amplitudes    GEM's score for models with two linear amplitudes (DoG, DN), with a sign rule for the second
"""
