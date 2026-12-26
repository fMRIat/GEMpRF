"""The runs one fit sees: one for an individual run, several for a concatenated block.

A run is a stimulus and its orthogonalization matrix O (drift terms and mean, per run). A model signal of the block is
every run's signal -- synthesized from that run's own stimulus (the HRF never crosses a run boundary) -- stacked in
time, projected with the block-diagonal O of the runs' Os (each run's own mean and drift removed, no jump across a
boundary) and normalized to unit length over the whole block. That is the general linear model of the stacked data
with one amplitude (DoG, DN: one pair) for all runs and each run's own nuisance terms: runs of any length and stimulus,
each weighted by the signal it carries, and noise-free data fitted exactly. The grid search, the fine fit, the fallback
test and R^2 work on the stacked signals and data exactly as for one run; for one run everything is the individual
run's computation.
"""
import numpy as np
import cupy as cp

from gem.signals.signal_synthesizer import SignalSynthesizer
from gem.utils.gem_gpu_manager import GemGpuManager as ggm


class Runs:
    def __init__(self, stimuli, Os, name="", shared=True):
        """``name``: tells the signal stores of different run combinations apart (gem.utils.host_store: shared by name
        between the workers), e.g. the runs' task names; "" for an individual run. ``shared``: every worker builds the
        signals of these runs, so that they can fill one store together; not so when the inputs differ in stimulus."""
        self.stimuli, self.Os, self.name, self.shared = list(stimuli), list(Os), name, shared
        self.lengths = [int(O.shape[0]) for O in self.Os]
        self.bounds = np.cumsum([0] + self.lengths)
        self.T = int(self.bounds[-1])
        if len(self.Os) == 1:
            self.O = self.Os[0]
        else:
            with cp.cuda.Device(ggm.get_instance().default_gpu_id):
                self.O = cp.zeros((self.T, self.T))
                for a, b, O in zip(self.bounds[:-1], self.bounds[1:], self.Os):
                    self.O[a:b, a:b] = cp.asarray(O)

    @classmethod
    def single(cls, stimulus, O):
        return cls([stimulus], [O])

    def __len__(self):
        return len(self.Os)

    def raw_signals(self, points, model, cfg, outputs=(None,)):
        """Per output (as SignalSynthesizer.compute_signals_batches: None for the signal, k for its derivative w.r.t.
        parameter k) the row-major (n, T) batches, one per GPU, of the runs' signals at ``points`` stacked in time.
        ``model``: one, or a list -- the regressors of one model that share its Gaussians' drives (DN), synthesized in
        one pass: then per (regressor, output), regressor by regressor."""
        per_run = [SignalSynthesizer.compute_signals_batches(points, None, model, stimulus, cfg=cfg, outputs=list(outputs))
                   for stimulus in self.stimuli]
        if len(per_run) == 1:
            return per_run[0]
        stacked = []
        for k in range(len(per_run[0])):
            batches = []
            for b in range(len(per_run[0][k])):
                with cp.cuda.Device(per_run[0][k][b].device.id):
                    batches.append(cp.concatenate([run[k][b] for run in per_run], axis=1))
                for run in per_run:
                    run[k][b] = None                                  # each run's part released as it is stacked
            stacked.append(batches)
        return stacked

    def raw_signals_cpu(self, points, model, cfg):
        """(V, T) the runs' signals at ``points`` stacked in time, on the host."""
        parts = []
        for batch in self.raw_signals(points, model, cfg)[0]:          # the batches can sit on different GPUs
            with cp.cuda.Device(batch.device.id):
                parts.append(cp.asnumpy(batch))
        return np.concatenate(parts, axis=0)

    def orthonormalized(self, points, model, cfg, outputs=(None,), release_inputs=False):
        """[S', dS'_1, ...]: per output (``outputs`` as raw_signals) the column-major (T, n) batches, one per GPU, of the
        orthonormalized signals at ``points``. Derivatives need the signal: ``outputs`` then starts with None.
        ``model`` a list (raw_signals): one such list per regressor."""
        raw, n, done = self.raw_signals(points, model, cfg, outputs), len(outputs), []
        for i in range(0, len(raw), n):
            S, *dS = raw[i:i + n]
            S_prime, dS_prime = SignalSynthesizer.orthonormalize_modelled_signals(self.O, S, dS, release_inputs=release_inputs)
            done.append([S_prime] + list(dS_prime or []))
        return done if isinstance(model, (list, tuple)) else done[0]
