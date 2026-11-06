"""Backend-agnostic GEM algorithm pieces (plan §9, `.claude/plans/multiparam-models-plan.md`).

Everything in ``gem.core`` works on NumPy or CuPy arrays alike (the array namespace is taken from the
inputs), does no I/O, reads no config and contains no CUDA. Only operations that also exist in
``keras.ops`` are used (matmul, svd/pinv/solve, argmax, where, take), so the package can later be ported
into prfmodel (popylar-org/prfmodel) as a fitter without re-deriving the numerics.

Modules
-------
axis_grid         cartesian parameter grid with a validity mask, index stencils (cube / star), periodic axes
quadratic_refine  GEM's non-iterative fine fit: least-squares quadratic from values + gradients, any d
varpro            scores for k linear amplitudes (variable projection), sign constraints, ridge
nuisance          DCT nuisance basis and projector
"""
