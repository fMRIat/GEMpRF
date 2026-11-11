"""The runs one fit sees: one for an individual run, several for a concatenated block.

A run is a stimulus and its orthogonalization matrix O (drift terms and mean, per run). A model signal of the block is
every run's orthonormalized signal -- synthesized from that run's own stimulus (the HRF never crosses a run boundary),
projected with that run's own O (no offset, drift or jump across a boundary) and normalized to unit length on its own
-- stacked in time and divided by sqrt(R). So it is a unit vector again, and its dot product with the runs' data
stacked in time is GEM's concatenated score sum_r y_r . s'_r, divided by sqrt(R) for every grid point alike: the
grid search, the fine fit (its scores and derivatives are such sums too) and the fallback test work on the stacked
signals unchanged. For one run everything is exactly the individual run's computation.

R^2 stays per run, each run with its own amplitude, summed over the runs (GEM's concatenated R^2).
"""
import numpy as np
import cupy as cp

from gem.signals.signal_synthesizer import SignalSynthesizer


class Runs:
    def __init__(self, stimuli, Os, name=""):
        """``name``: tells the signal stores of different run combinations apart (gem.utils.host_store: shared by name
        between the workers), e.g. the runs' task names; "" for an individual run."""
        self.stimuli, self.Os, self.name = list(stimuli), list(Os), name
        self.lengths = [int(O.shape[0]) for O in self.Os]
        self.bounds = np.cumsum([0] + self.lengths)
        self.T = int(self.bounds[-1])

    @classmethod
    def single(cls, stimulus, O):
        return cls([stimulus], [O])

    def __len__(self):
        return len(self.Os)

    def split(self, Y):
        """Each run's rows of the stacked (T, ...) array ``Y``."""
        return [Y[a:b] for a, b in zip(self.bounds[:-1], self.bounds[1:])]

    def orthonormalized(self, points, model, cfg, outputs=(None,), release_inputs=False):
        """[S', dS'_1, ...]: per output (``outputs`` as SignalSynthesizer.compute_signals_batches: None for the signal,
        k for its derivative w.r.t. parameter k) the column-major (T, n) batches, one per GPU, of the stacked
        orthonormalized signals at ``points``. Derivatives need the signal: ``outputs`` then starts with None."""
        parts = []
        for stimulus, O in zip(self.stimuli, self.Os):
            S, *dS = SignalSynthesizer.compute_signals_batches(points, None, model, stimulus, cfg=cfg, outputs=list(outputs))
            S_prime, dS_prime = SignalSynthesizer.orthonormalize_modelled_signals(O, S, dS, release_inputs=release_inputs)
            parts.append([S_prime] + list(dS_prime or []))
        if len(parts) == 1:
            return parts[0]
        scale = 1.0 / np.sqrt(len(parts))
        stacked = []
        for k in range(len(parts[0])):
            batches = []
            for b in range(len(parts[0][k])):
                with cp.cuda.Device(parts[0][k][b].device.id):
                    batches.append(cp.concatenate([p[k][b] for p in parts], axis=0) * scale)
                for p in parts:
                    p[k][b] = None                                    # each run's part released as it is stacked
            stacked.append(batches)
        return stacked
