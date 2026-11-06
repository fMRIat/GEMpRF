"""Backend-agnostic GEM algorithm pieces (plan §9, `.claude/plans/multiparam-models-plan.md`).

Everything in ``gem.core`` works on NumPy or CuPy arrays alike (the array namespace is taken from the
inputs), does no I/O, reads no config and contains no CUDA. Only operations that also exist in
``keras.ops`` are used (matmul, svd/pinv/solve, argmax, where, take), so the package can later be ported
into prfmodel (popylar-org/prfmodel) as a fitter without re-deriving the numerics.

Modules
-------
axis_grid         cartesian parameter grid with a validity mask, index stencils (cube / star), periodic axes
quadratic_refine  GEM's non-iterative fine fit for any d, and the refine trust region (used by GEM)
coverage          per-vertex stimulus coverage of a pRF (used by GEM)

axis_grid and quadratic_refine.solve are groundwork for the multi-parameter refine (not wired in yet; pinned
against GEM's current d = 3 refine by the tests). k-regressor scoring (varpro) and a nuisance module existed
in commit ab190d1 and were removed until the DoG/DN step needs them.
"""
