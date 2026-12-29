"""Abstract strategy base for interchangeable analysis methods.

Every tool that implements a stage (SoupX/DecontX/CellBender for ambient
correction; LIANA/CellPhoneDB for communication; ...) subclasses
``AnalysisMethod``. The base owns the shared control flow — skip-guards,
input-contract validation — so concrete methods only implement their contract
and their computation. This is the Strategy pattern: the stage holds a method,
and the method is chosen by config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import anndata as ad

from cellquorum.core.contracts import DataContract
from cellquorum.core.stage import StageResult

if TYPE_CHECKING:
    from cellquorum.core.context import PipelineContext


@dataclass(frozen=True)
class MethodSkip:
    """
    Explain why a method declined to run (a recorded, non-silent skip).

    Args:
        reason: Human-readable skip reason.
        details: Structured details for provenance and reports.
    """

    reason: str

    details: dict[str, object] = field(default_factory=dict)


class AnalysisMethod(ABC):
    """
    Abstract base for one interchangeable analysis method (a strategy).

    Subclasses set the class attributes ``name`` (snake_case), ``stage_category``
    (which stage they implement), and ``backend`` (execution backend), and
    implement ``input_contract`` and ``_run``. The concrete ``run`` template
    method wires in skip-guards and contract validation.
    """

    # Stable method name (snake_case); set by subclasses.
    name: str

    # Stage category this method implements (e.g. 'ambient_correction').
    stage_category: str

    # Execution backend name (python/r/rscript/gpu/rapids).
    backend: str

    @abstractmethod
    def input_contract(self, config: dict) -> DataContract:
        """Return the DataContract this method requires on its input."""

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """Name data this method uses when present and skips over when absent.

        Separate from ``input_contract`` because the two mean opposite things at
        run time. A contract is a gate: ``run`` validates it before ``_run`` and
        raises on a violation. Several methods are deliberately tolerant instead --
        the embeddings methods catch a missing representation or neighbours graph
        and return a recorded MethodSkip naming it, so an optional figure cannot
        take a pipeline down. Declaring those as contract requirements would turn
        every one of those skips into a hard failure.

        So this declares them without enforcing them. Nothing validates the result;
        the planner reports it, which is what was missing -- a plan could not say
        that an embeddings stage wants ``X_pca_harmony`` when the method's own
        handling of its absence was the only place that knew.

        Args:
            config: The stage's resolved config sub-block, because what a method
                reaches for is usually named there.

        Returns:
            Entries in the planner's form, such as ``obsm:X_umap`` or
            ``obs:cell_type``. Empty when the method tolerates nothing in
            particular, which is the default.
        """

        return ()

    @abstractmethod
    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        """Execute the method. Implementations assume the contract has passed."""

    def min_donors(self) -> int:
        """Minimum distinct donors required; 0 means no donor guard."""

        # Default: no donor requirement.
        return 0

    def configured_layers(self, config: dict) -> list[str]:
        """Layers used for eligibility when a method allows configurable inputs."""
        return self.requires_layers()

    def requires_layers(self) -> list[str]:
        """Layers that must exist for the method to run; [] means none."""

        # Default: no extra layer requirement beyond the contract.
        return []

    def requires_obs(self, config: dict) -> list[str]:
        """obs columns that must exist for the method to run; [] means none."""

        # Default: no required obs columns beyond the contract.
        return []

    def _skip(self, reason: str, **details: object) -> MethodSkip:
        """Build a recorded, non-silent MethodSkip with the method name stamped in."""
        return MethodSkip(
            reason=f"{self.name} skipped: {reason}",
            details={"method": self.name, **details},
        )

    def run(
        self,
        adata: ad.AnnData,
        config: dict,
        context: PipelineContext,
        *,
        donor_col: str | None = None,
    ) -> StageResult | MethodSkip:
        """
        Template method: evaluate skip-guards, validate contract, then run.

        Args:
            adata: Input AnnData.
            config: Resolved method configuration.
            context: Pipeline context (opaque here; passed through to ``_run``).
            donor_col: obs column identifying donors, for the min_donors guard.

        Returns:
            A StageResult on success, or a MethodSkip when a guard trips.

        Raises:
            CellQuorumContractError: If the input contract is violated.
        """

        # ---- Skip-guard: minimum donors ---- #
        min_d = self.min_donors()
        if min_d > 0:
            if donor_col is None or donor_col not in adata.obs.columns:
                return MethodSkip(
                    reason=f"min_donors={min_d} requested but donor column is unavailable",
                    details={"method": self.name, "donor_col": donor_col},
                )
            n_donors = int(adata.obs[donor_col].nunique())
            if n_donors < min_d:
                return MethodSkip(
                    reason=(
                        f"method '{self.name}' skipped: n_donors={n_donors} < min_donors={min_d}"
                    ),
                    details={"method": self.name, "n_donors": n_donors, "min_donors": min_d},
                )

        # ---- Skip-guard: required layers ---- #
        missing = [ly for ly in self.configured_layers(config) if ly not in adata.layers]
        if missing:
            return MethodSkip(
                reason=f"method '{self.name}' skipped: required layers absent {missing}",
                details={"method": self.name, "missing_layers": missing},
            )

        # ---- Skip-guard: required obs columns ---- #
        missing_obs = [col for col in self.requires_obs(config) if col not in adata.obs.columns]
        if missing_obs:
            return MethodSkip(
                reason=f"method '{self.name}' skipped: required obs column(s) absent {missing_obs}",
                details={"method": self.name, "missing_obs": missing_obs},
            )

        # ---- Contract validation (raises on violation) ---- #
        self.input_contract(config).validate(adata)

        # ---- Execute the concrete method ---- #
        return self._run(adata, config, context)


__all__ = ["AnalysisMethod", "MethodSkip"]
