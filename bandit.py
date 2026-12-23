import math

import numpy as np
import torch


PRIMITIVES = ("Explore", "Balance", "Exploit")

PRIMITIVE_AF_FAMILIES = {
    "Explore": ("UCB", "PosSTD", "qPES", "qMES"),
    "Balance": ("TS", "qKG", "qJES"),
    "Exploit": ("EI", "LogEI", "PI", "LogPI", "PosMean"),
}


def _clamp(value, low=0.0, high=1.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


def _to_float(value, ndigits=6):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()
    if isinstance(value, np.ndarray):
        value = value.item()
    return round(float(value), ndigits)


class HierarchicalBanditState:
    def __init__(
        self,
        portfolio_acq_types,
        primitive_af_families=None,
        base_alpha=1.0,
        llm_pseudo_count=3.0,
    ):
        self.portfolio_acq_types = list(portfolio_acq_types)
        self.primitive_af_families = primitive_af_families or PRIMITIVE_AF_FAMILIES
        self.base_alpha = float(base_alpha)
        self.llm_pseudo_count = float(llm_pseudo_count)
        self.af_families = {
            primitive: self._active_family(primitive)
            for primitive in PRIMITIVES
        }
        self.active_primitives = tuple(
            primitive for primitive in PRIMITIVES if self.af_families[primitive]
        )
        if not self.active_primitives:
            raise ValueError("At least one acquisition function must be available.")
        self.primitive_alpha = {
            primitive: self.base_alpha for primitive in PRIMITIVES
        }
        self.primitive_beta = {
            primitive: self.base_alpha for primitive in PRIMITIVES
        }
        self.af_alpha = {
            primitive: {
                af: self.base_alpha for af in self.af_families[primitive]
            }
            for primitive in PRIMITIVES
        }
        self.af_beta = {
            primitive: {
                af: self.base_alpha for af in self.af_families[primitive]
            }
            for primitive in PRIMITIVES
        }

    def select(self, primitive_ranking, af_rankings, rng):
        active_alpha = {
            primitive: self.primitive_alpha[primitive]
            for primitive in self.active_primitives
        }
        active_beta = {
            primitive: self.primitive_beta[primitive]
            for primitive in self.active_primitives
        }
        primitive_effective = self._effective_alpha(active_alpha, primitive_ranking)
        primitive_sample = self._beta_sample(
            rng,
            self.active_primitives,
            primitive_effective,
            active_beta,
        )
        selected_primitive = max(
            self.active_primitives,
            key=lambda name: primitive_sample[name],
        )

        af_family = self.af_families[selected_primitive]
        selected_af_ranking = af_rankings.get(selected_primitive, af_family)
        af_effective = self._effective_alpha(
            self.af_alpha[selected_primitive],
            selected_af_ranking,
        )
        af_sample = self._beta_sample(
            rng,
            af_family,
            af_effective,
            self.af_beta[selected_primitive],
        )
        af_order = sorted(af_family, key=lambda name: af_sample[name], reverse=True)
        selected_af = af_order[0]

        return {
            "selected_primitive": selected_primitive,
            "selected_af": selected_af,
            "af_order": af_order,
        }

    def update(self, selected_primitive, selected_af, best_before, best_after):
        improvement = max(0.0, float(best_before) - float(best_after))
        scale = max(abs(float(best_before)), 1e-12)
        has_improvement = improvement > 0.0
        reward = _clamp(improvement / scale) if has_improvement else 0.0
        failure = 0.0 if has_improvement else 0.15
        self.primitive_alpha[selected_primitive] += reward
        self.primitive_beta[selected_primitive] += failure
        self.af_alpha[selected_primitive][selected_af] += reward
        self.af_beta[selected_primitive][selected_af] += failure
        return {
            "reward": _to_float(reward),
            "failure": _to_float(failure),
            "improvement": _to_float(improvement),
            "selected_primitive": selected_primitive,
            "selected_af": selected_af,
            "primitive_alpha_after": self._copy_primitive_alpha(),
            "primitive_beta_after": self._copy_primitive_beta(),
            "af_alpha_after": self._copy_af_alpha(),
            "af_beta_after": self._copy_af_beta(),
        }

    def _active_family(self, primitive):
        return [
            af for af in self.primitive_af_families.get(primitive, ())
            if af in self.portfolio_acq_types
        ]

    def _effective_alpha(self, alpha, ranking):
        ranking = [name for name in ranking if name in alpha]
        effective = {name: float(value) for name, value in alpha.items()}
        n = len(ranking)
        if n <= 0:
            return effective
        for rank, name in enumerate(ranking):
            effective[name] += self.llm_pseudo_count * (n - rank) / n
        return effective

    def _beta_sample(self, rng, names, alpha, beta):
        alpha_params = np.array([max(1e-12, float(alpha[name])) for name in names], dtype=float)
        beta_params = np.array([max(1e-12, float(beta[name])) for name in names], dtype=float)
        sample = rng.beta(alpha_params, beta_params)
        return {name: float(sample[idx]) for idx, name in enumerate(names)}

    def _copy_primitive_alpha(self):
        return {
            name: _to_float(value) for name, value in self.primitive_alpha.items()
        }

    def _copy_primitive_beta(self):
        return {
            name: _to_float(value) for name, value in self.primitive_beta.items()
        }

    def _copy_af_alpha(self):
        return {
            primitive: {
                af: _to_float(value)
                for af, value in self.af_alpha[primitive].items()
            }
            for primitive in PRIMITIVES
        }

    def _copy_af_beta(self):
        return {
            primitive: {
                af: _to_float(value)
                for af, value in self.af_beta[primitive].items()
            }
            for primitive in PRIMITIVES
        }
