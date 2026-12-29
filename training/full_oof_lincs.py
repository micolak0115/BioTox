from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class FrozenComBat:
    """Training estimates from the archived no-covariate pyComBat recipe."""

    training_counts: dict
    correctable_genes: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    gamma: dict
    delta: dict

    @classmethod
    def fit(cls, expression, batches):
        from combat import pycombat as backend

        counts = pd.Series(batches[batches != ""]).value_counts(sort=False).to_dict()
        eligible = {batch for batch, count in counts.items() if count >= 2}
        features = np.zeros(expression.shape[1], dtype=bool)
        if len(eligible) < 2:
            return cls(counts, features, np.empty(0), np.empty(0), {}, {})

        keep = np.isin(batches, sorted(eligible))
        fit_batches = batches[keep].tolist()
        matrix = expression[keep].T
        batchmod = backend.define_batchmod(fit_batches)
        n_batch, groups, sizes, n_profiles = backend.treat_batches(fit_batches)
        design = backend.treat_covariates(batchmod, [], None, n_batch)
        coefficients, mean, variance = backend.calculate_mean_var(
            design, groups, None, matrix, False, sizes, n_batch, n_profiles,
        )
        # Preserve a zero-within-batch-variance landmark at its measured value.
        features = variance > 0
        if not features.any():
            return cls(counts, features, np.empty(0), np.empty(0), {}, {})
        mean = mean[features]
        variance = variance[features]
        standardized_mean = backend.calculate_stand_mean(
            mean, n_profiles, design, n_batch, coefficients[:, features],
        )
        standardized = backend.standardise_data(
            matrix[features], standardized_mean, variance, n_profiles,
        )
        # The legacy convergence calculation divides by the previous location,
        # which can be zero. The final estimates are checked explicitly.
        with np.errstate(divide="ignore", invalid="ignore"):
            gamma, delta, _ = backend.fit_model(
                design, n_batch, standardized, groups, False, True, None, None, False,
            )
        if not (np.isfinite(gamma).all() and np.isfinite(delta).all() and np.all(delta > 0)):
            raise ValueError("Non-finite or non-positive training ComBat estimates")
        ordered = sorted(eligible)
        return cls(counts, features, mean, np.sqrt(variance),
                   dict(zip(ordered, gamma)), dict(zip(ordered, delta)))

    def apply(self, expression, batches):
        """Apply training-estimated batch parameters row by row."""
        result = expression.copy()
        for batch, gamma in self.gamma.items():
            target = np.ix_(batches == batch, self.correctable_genes)
            current = expression[target]
            result[target] = (current - self.mean - self.sd * gamma) / np.sqrt(self.delta[batch]) + self.mean
        return result

    def coverage(self, batches, keys):
        training_sizes = pd.Series(batches).map(self.training_counts).fillna(0).to_numpy()
        adjusted = np.isin(batches, list(self.gamma))
        missing = batches == ""
        singleton = training_sizes == 1
        unseen = (~missing) & (training_sizes == 0)
        ineligible = (~adjusted) & (~missing) & (~singleton) & (~unseen)
        return {
            "profiles": len(keys),
            "compounds": int(len(np.unique(keys))),
            "adjusted_profiles": int(adjusted.sum()),
            "unseen_batch_profiles": int(unseen.sum()),
            "singleton_training_batch_profiles": int(singleton.sum()),
            "missing_batch_profiles": int(missing.sum()),
            "other_unadjusted_profiles": int(ineligible.sum()),
            "compounds_with_adjusted_profile": int(len(np.unique(keys[adjusted]))),
            "compounds_with_unadjusted_profile": int(len(np.unique(keys[~adjusted]))),
            "compounds_without_adjusted_profile": int(len(set(keys) - set(keys[adjusted]))),
        }
