"""Embeddings analysis methods: UMAP, PHATE, PAGA compute + rendering."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np

from cellquorum.core.anndata_access import dense_matrix
from cellquorum.core.contracts import DataContract
from cellquorum.core.stage import StageResult
from cellquorum.methods.base import AnalysisMethod, MethodSkip
from cellquorum.stages.integration.embeddings import compute, overlay, plots
from cellquorum.stages.integration.embeddings.config import MagicConfig, OverlayConfig
from cellquorum.stages.integration.embeddings.plots import figure_artifacts, save_figure
from cellquorum.visualization.figstyle import apply_theme

if TYPE_CHECKING:
    from cellquorum.core.context import PipelineContext

# Per-cell neighbourhood-mixing metrics, written to obs when high-mixing exclusion is on.
_NEIGHBORHOOD_ENTROPY_COLUMN = "neighborhood_label_entropy"
_EFFECTIVE_LABELS_COLUMN = "neighborhood_effective_labels"


def _seed(config: dict, context: PipelineContext) -> int:
    """Prefer config random_state, else context.random_seed, else 1337."""
    if config.get("random_state") is not None:
        return int(config["random_state"])
    return int(getattr(context, "random_seed", 1337))


def _basis_requested(config: dict, tag: str) -> bool:
    """Whether `config.embeddings` asks for the `tag` basis at all.

    ``embeddings`` is the ONE switch for which bases exist. It used to gate only
    which bases got FIGURES, while the compute methods ran unconditionally from the
    stage's default method list — which is not reachable from config, so there was no
    way to decline an embedding. `embeddings: [umap]` therefore still paid for PHATE
    over every cell and merely never drew it; the atlas object carried ``X_phate``
    while the config said ``[umap]``. On a 202,000-cell cohort that is the expensive
    one, and the cost was invisible because nothing in the output contradicted the
    config. An absent key keeps the historical default (compute it).
    """
    requested = config.get("embeddings")
    if requested is None:
        return True
    return tag in {str(t) for t in requested}


def _view_percentile(config: dict) -> tuple[float, float] | None:
    """The configured plotted-range window as a tuple, or None for the full range."""
    window = config.get("view_percentile")
    return (float(window[0]), float(window[1])) if window else None


def _tag_obsm(config: dict) -> tuple[str, ...]:
    """Name the obsm each configured embedding tag is drawn from."""

    tags = config.get("embeddings") or ["umap", "phate"]
    found = set()
    for tag in tags:
        spec = plots.EMBEDDING_REGISTRY.get(tag)
        if spec and spec.get("obsm"):
            found.add(f"obsm:{spec['obsm']}")
    return tuple(sorted(found))


class UmapMethod(AnalysisMethod):
    """Compute UMAP coordinates from the neighbors graph."""

    name = "umap"
    stage_category = "embeddings"
    backend = "python"

    def input_contract(self, config: dict) -> DataContract:
        return DataContract()

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """What UMAP reads, which depends on how it was told to run.

        A layout file replaces the computation, so nothing is read off the object.
        Naming a representation recomputes neighbours on it; otherwise an existing
        neighbours graph is required.
        """

        if config.get("layout_file"):
            return ()
        use_rep = config.get("use_rep")
        return (f"obsm:{use_rep}",) if use_rep else ("neighbors",)

    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        if not _basis_requested(config, "umap"):
            return self._skip("umap not in config.embeddings")
        layout_file = config.get("layout_file")
        if layout_file:
            try:
                n_placed = compute.load_layout(adata, layout_file)
            except compute.EmbeddingsComputeError as exc:
                return self._skip(f"{exc}")
            return StageResult(
                adata=adata,
                notes=[f"umap: wrote obsm['X_umap'] for {n_placed} cells from {layout_file}"],
                metrics={"method": self.name, "compute": "layout_file", "layout_file": layout_file},
                backend="python",
            )
        use_rep = config.get("use_rep")
        n_neighbors = config.get("n_neighbors")
        try:
            implementation, gpu_note = compute.compute_umap(
                adata,
                min_dist=float(config.get("umap_min_dist", 0.3)),
                random_state=_seed(config, context),
                use_rep=use_rep,
                n_neighbors=int(n_neighbors) if n_neighbors is not None else None,
                context=context,
            )
        except compute.EmbeddingsComputeError as exc:
            return self._skip(f"{exc}")

        note = "umap: wrote obsm['X_umap']"
        if use_rep:
            note += f" from '{use_rep}'"
        return StageResult(
            adata=adata,
            notes=[note, *([gpu_note] if gpu_note else [])],
            metrics={"method": self.name, "use_rep": use_rep, "compute": implementation},
            backend="python",
        )


class PhateMethod(AnalysisMethod):
    """Compute PHATE coordinates from a representation."""

    name = "phate"
    stage_category = "embeddings"
    backend = "python"

    def input_contract(self, config: dict) -> DataContract:
        return DataContract()

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """The representation PHATE embeds, as the config names it."""

        return (f"obsm:{config.get('use_rep') or 'X_pca_harmony'}",)

    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        if not _basis_requested(config, "phate"):
            return self._skip("phate not in config.embeddings")
        try:
            compute.compute_phate(
                adata,
                use_rep=config.get("use_rep", "X_pca_harmony"),
                knn=int(config.get("phate_knn", 15)),
                decay=int(config.get("phate_decay", 40)),
                random_state=_seed(config, context),
            )
        except compute.EmbeddingsComputeError as exc:
            return self._skip(f"{exc}")
        return StageResult(
            adata=adata,
            notes=["phate: wrote obsm['X_phate']"],
            metrics={"method": self.name},
            backend="python",
        )


class PagaMethod(AnalysisMethod):
    """Compute PAGA connectivity over cell-type or cluster groups."""

    name = "paga"
    stage_category = "embeddings"
    backend = "python"

    def input_contract(self, config: dict) -> DataContract:
        return DataContract()

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """The neighbours graph PAGA runs over.

        The grouping column is resolved from cell-type, granular and cluster keys
        in turn, so no single column can be named as the one required.
        """

        return ("neighbors",)

    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        groupby = compute.resolve_paga_groupby(
            adata,
            config.get("paga_groupby"),
            cell_type_key=config.get("cell_type_key", "cell_type"),
            granular_key=config.get("granular_key", "cell_type_granular"),
            cluster_key=config.get("cluster_key", "leiden"),
        )
        if groupby is None:
            return self._skip("no grouping column (cell_type/leiden) present")
        try:
            compute.compute_paga(adata, groupby=groupby)
        except compute.EmbeddingsComputeError as exc:
            return self._skip(f"{exc}")
        return StageResult(
            adata=adata,
            notes=[f"paga: wrote uns['paga'] over '{groupby}'"],
            metrics={"method": self.name, "groupby": groupby},
            backend="python",
        )


class CategoricalEmbeddingMethod(AnalysisMethod):
    """Render per-group scatter + PAGA overlay on each requested embedding."""

    name = "categorical_embedding"
    stage_category = "embeddings"
    backend = "python"

    def input_contract(self, config: dict) -> DataContract:
        return DataContract()

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """Each configured embedding's coordinates.

        The grouping column is not named: it is resolved from several candidates
        and any one of them satisfies the method, so naming one would overstate
        what is needed.
        """

        return _tag_obsm(config)

    def _resolve_color_columns(self, adata: ad.AnnData, config: dict) -> list[str]:
        """Which obs columns to colour the atlas by.

        ``color_by`` is its OWN switch. It used to be absent, and the colour column was
        whatever ``resolve_paga_groupby`` returned — so "what do I colour the atlas by"
        and "what do I compute PAGA over" were one setting. Setting ``paga_groupby`` to
        the reference-mapping column for a topology panel therefore silently repainted
        the atlas figure from the consensus labels to the reference labels, which is not
        a thing anyone asked for and is invisible from either setting's own point of view.

        Empty (the default) FOLLOWS the PAGA resolution rather than restating it, so the
        historical behaviour is unchanged until someone opts in.
        """
        requested = [str(c) for c in (config.get("color_by") or [])]
        if requested:
            return [c for c in requested if c in adata.obs.columns]
        groupby = compute.resolve_paga_groupby(
            adata,
            config.get("paga_groupby"),
            cell_type_key=config.get("cell_type_key", "cell_type"),
            granular_key=config.get("granular_key", "cell_type_granular"),
            cluster_key=config.get("cluster_key", "leiden"),
        )
        return [groupby] if groupby else []

    def _resolve_subsets(
        self, adata: ad.AnnData, config: dict
    ) -> list[tuple[str, np.ndarray | None]]:
        """Cell subsets to render the atlas over, as ``(suffix, mask_or_None)``.

        The QC states granted ``TRANSFORM`` on the manifold (borderline, quarantine) are
        deliberately given embedding coordinates so a figure can show what was excluded
        — see ``stages.qc.eligibility._ELIGIBILITY``. Nothing wired that intent to the
        figures, so the paper's atlas was drawn over every cell, painting QC-flagged
        cells in cell-type colours as though they were core. On the lymphedema cohort
        that is 34,116 cells, 17% of the plot, carrying 3x the core mitochondrial
        fraction on 62% of core complexity — exactly the cells that drift into the gaps
        between clusters and blur the boundaries.

        Empty ``atlas_states`` (the default) keeps the historical all-cells behaviour.

        When ``exclude_multiplets`` is set, probable multiplets are also dropped from the
        restricted panel: a flagged doublet is not one biological cell, so it has no cell
        type and no place in a cell-type atlas. Doublets pool where unrelated lineages
        meet — the salt-and-pepper mixing zone at the centre of a UMAP — so leaving them
        in is what paints that zone. They stay in the ``_allcells`` twin, which exists
        precisely to show what the restriction removed.
        """
        states = [str(s) for s in (config.get("atlas_states") or [])]
        configured_column = config.get("qc_state_column")
        # None (the default) auto-detects: qc_state_final (qc_finalization's own final
        # verdict) when present, else qc_state_initial. A hardcoded default naming the
        # initial column would go silently stale the moment qc_finalization is enabled
        # without separately updating this column too -- see the config docstring.
        if configured_column:
            column = str(configured_column)
        elif "qc_state_final" in adata.obs.columns:
            column = "qc_state_final"
        else:
            column = "qc_state_initial"
        if not states or column not in adata.obs.columns:
            return [("", None)]
        mask = adata.obs[column].astype(str).isin(states).to_numpy()

        suffix = "_".join(states)
        multiplet_col = str(config.get("multiplet_column") or "qc_probable_multiplet")
        if config.get("exclude_multiplets", True) and multiplet_col in adata.obs.columns:
            is_multiplet = adata.obs[multiplet_col].to_numpy(dtype=bool)
            mask = mask & ~is_multiplet
            if is_multiplet.any():
                suffix += "_nodoublet"

        # Detector-independent backstop: drop cells whose manifold neighbourhood mixes
        # too many lineages (see _EFFECTIVE_LABELS_COLUMN). Off by default because it can
        # also catch genuinely intermediate real cells; turned on when doublet detector
        # coverage is weak (e.g. a dead scDblFinder).
        if config.get("exclude_high_mixing", False) and _EFFECTIVE_LABELS_COLUMN in adata.obs:
            max_eff = float(config.get("max_effective_labels", 2.5))
            eff = adata.obs[_EFFECTIVE_LABELS_COLUMN].to_numpy(dtype=float)
            high_mix = np.nan_to_num(eff, nan=0.0) > max_eff
            mask = mask & ~high_mix
            if high_mix.any():
                suffix += "_lowmix"

        if not mask.any():
            return [("", None)]
        # Both: the restricted atlas, and the unrestricted one for comparison.
        return [(f"_{suffix}", mask), ("_allcells", None)]

    def _ensure_mixing_metric(
        self, adata: ad.AnnData, config: dict, color_columns: list[str]
    ) -> None:
        """Write per-cell neighbourhood mixing to obs when exclusion asks for it.

        A detector-independent doublet / low-information signal, computed in the manifold
        (not the UMAP): a cell whose nearest neighbours are a jumble of unrelated lineages
        has no coherent identity. Written once here so ``_resolve_subsets`` can threshold
        it and so it is inspectable afterwards, rather than hidden inside the mask.
        """
        if not config.get("exclude_high_mixing", False):
            return
        if _EFFECTIVE_LABELS_COLUMN in adata.obs:
            return  # already computed (e.g. a prior stage)
        rep = self._resolve_mixing_rep(adata, config)
        if rep is None or not color_columns:
            return
        from cellquorum.stages.qc.projection import neighborhood_label_entropy

        labels = adata.obs[color_columns[0]].astype(str).to_numpy()
        ent, eff = neighborhood_label_entropy(
            np.asarray(adata.obsm[rep]), labels, k=int(config.get("mixing_k", 30))
        )
        adata.obs[_NEIGHBORHOOD_ENTROPY_COLUMN] = ent
        adata.obs[_EFFECTIVE_LABELS_COLUMN] = eff

    def _resolve_mixing_rep(self, adata: ad.AnnData, config: dict) -> str | None:
        requested = config.get("mixing_rep") or config.get("use_rep")
        candidates = (
            (requested, "X_scANVI", "X_scvi", "X_pca_harmony", "X_pca")
            if requested
            else ("X_scANVI", "X_scvi", "X_pca_harmony", "X_pca")
        )
        for key in candidates:
            if key and key in adata.obsm:
                return key
        return None

    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        figures_dir = Path(context.paths.figures) / "embeddings"
        formats = tuple(config.get("figure_formats", ["pdf", "png"]))
        dpi = int(config.get("dpi", 300))
        threshold = float(config.get("paga_threshold", 0.2))
        min_label_frac = float(config.get("min_label_frac", 0.001))
        legend = bool(config.get("legend", True))
        title = str(config.get("figure_title") or "")
        tags = list(config.get("embeddings", ["umap", "phate"]))

        color_columns = self._resolve_color_columns(adata, config)
        if not color_columns:
            return self._skip("no grouping column present")
        self._ensure_mixing_metric(adata, config, color_columns)
        subsets = self._resolve_subsets(adata, config)

        apply_theme("notebook")
        artifacts, warnings, n_figures = [], [], 0
        for tag in tags:
            spec = plots.EMBEDDING_REGISTRY.get(tag)
            if spec is None:
                warnings.append(f"categorical_embedding: unknown embedding tag '{tag}'")
                continue
            if spec["obsm"] not in adata.obsm:
                warnings.append(f"categorical_embedding: {spec['obsm']} absent (tag '{tag}')")
                continue
            for column in color_columns:
                for suffix, mask in subsets:
                    # Two panels per combination. The PAGA scaffold answers "which
                    # populations sit adjacent", a different question from "where is each
                    # population", and drawn over the points it reads as a grey hairball
                    # across the middle of the figure that goes in the paper. The overlay
                    # is only meaningful on the column PAGA was actually computed over.
                    overlays: list[tuple[bool, str]] = [(False, "")]
                    paga_over = adata.uns.get("paga", {}).get("groups")
                    if "paga" in adata.uns and (paga_over is None or paga_over == column):
                        overlays.append((True, "_paga"))
                    for overlay_on, overlay_suffix in overlays:
                        stem = f"categorical_{tag}_{column}{suffix}{overlay_suffix}"
                        try:
                            fig = plots.categorical_embedding(
                                adata,
                                column,
                                basis=spec["obsm"],
                                axis_labels=spec["axis"],
                                paga_threshold=threshold,
                                paga_overlay=overlay_on,
                                min_label_frac=min_label_frac,
                                legend=legend,
                                title=title,
                                cell_mask=mask,
                                cluster_labels=config.get("cluster_labels") or {},
                                view_percentile=_view_percentile(config),
                            )
                            paths = save_figure(fig, figures_dir, stem, formats=formats, dpi=dpi)
                            artifacts += figure_artifacts(
                                paths,
                                name="embedding_figure",
                                description=(
                                    f"{tag} categorical embedding coloured by '{column}'"
                                    f"{' with PAGA overlay' if overlay_on else ''}"
                                    f"{' (' + suffix.lstrip('_') + ')' if suffix else ''}."
                                ),
                            )
                            n_figures += 1
                        except Exception as exc:  # noqa: BLE001
                            warnings.append(
                                f"categorical_embedding: {stem} failed: {str(exc)[:200]}"
                            )

        if n_figures == 0:
            return self._skip("no embeddings available to render", warnings=warnings)
        return StageResult(
            adata=adata,
            artifacts=artifacts,
            notes=[
                f"categorical_embedding rendered {n_figures} figures "
                f"over {len(color_columns)} colour column(s): {', '.join(color_columns)}."
            ],
            warnings=warnings,
            metrics={
                "method": self.name,
                "n_figures": n_figures,
                "color_by": color_columns,
                "subsets": [s or "allcells" for s, _ in subsets],
            },
            backend="python",
        )


def _as_overlay(value: object) -> OverlayConfig:
    """Coerce the overlay config (model or dict) into an OverlayConfig."""
    if isinstance(value, OverlayConfig):
        return value
    if isinstance(value, dict):
        return OverlayConfig(**value)
    return OverlayConfig()


def _overlay_with_declared_panels(
    overlay_cfg: OverlayConfig, context: PipelineContext
) -> tuple[OverlayConfig, list[str]]:
    """Let ``config.markers.panels`` supply the overlay programs when it can.

    Both blocks score a program with ``score_genes`` and write ``obs[name]``, so a
    manifest that declares the same panel in each has two gene lists competing for
    one column and the object ends up carrying a score whose definition is not
    recoverable from it. This resolves that two ways: an overlay block that names no
    programs inherits the declared panels (declare-once, as the cohort keys and the
    focus lineage already do), and a name declared in both with *different* genes is
    reported rather than silently resolved in favour of whichever ran last.

    Returns the config to use and any warnings.
    """
    panels = getattr(getattr(context, "config", None), "markers", None)
    declared = dict(getattr(panels, "panels", {}) or {})
    if not declared:
        return overlay_cfg, []

    if not overlay_cfg.programs:
        return overlay_cfg.model_copy(update={"programs": declared}), [
            f"continuous_overlay: overlay declared no programs; scoring the "
            f"{len(declared)} panel(s) from config.markers.panels"
        ]

    disagree = sorted(
        name
        for name, genes in overlay_cfg.programs.items()
        if name in declared and list(genes) != list(declared[name])
    )
    if disagree:
        return overlay_cfg, [
            "continuous_overlay: program(s) "
            f"{', '.join(disagree)} are declared in BOTH embeddings.overlay.programs and "
            "config.markers.panels with different gene lists; the overlay's list is used "
            "and obs holds that score. Declare each panel once."
        ]
    return overlay_cfg, []


def _as_magic(value: object) -> MagicConfig:
    """Coerce the magic config (model or dict) into a MagicConfig."""
    if isinstance(value, MagicConfig):
        return value
    if isinstance(value, dict):
        return MagicConfig(**value)
    return MagicConfig()


class ContinuousOverlayMethod(AnalysisMethod):
    """Color each requested embedding by each requested feature; opt-in MAGIC."""

    name = "continuous_overlay"
    stage_category = "embeddings"
    backend = "python"

    def input_contract(self, config: dict) -> DataContract:
        return DataContract()

    def optional_inputs(self, config: dict) -> tuple[str, ...]:
        """Each configured embedding's coordinates; a tag whose obsm is absent is skipped."""

        return _tag_obsm(config)

    def _run(
        self, adata: ad.AnnData, config: dict, context: PipelineContext
    ) -> StageResult | MethodSkip:
        figures_dir = Path(context.paths.figures) / "embeddings"
        formats = tuple(config.get("figure_formats", ["pdf", "png"]))
        dpi = int(config.get("dpi", 300))
        tags = list(config.get("embeddings", ["umap", "phate"]))
        overlay_cfg = _as_overlay(config.get("overlay"))
        magic_cfg = _as_magic(config.get("magic"))
        seed = _seed(config, context)

        warnings: list[str] = []
        overlay_cfg, panel_warnings = _overlay_with_declared_panels(overlay_cfg, context)
        warnings += panel_warnings

        # Opt-in MAGIC: impute only the overlay genes, then read from that layer.
        gene_layer = None
        if magic_cfg.enabled and overlay_cfg.genes:
            try:
                imputed = overlay.impute_magic_scoped(
                    adata,
                    overlay_cfg.genes,
                    knn=magic_cfg.knn,
                    solver=magic_cfg.solver,
                    random_state=magic_cfg.random_state,
                    layer_in=overlay_cfg.layer,
                )
                if imputed:
                    gene_layer = "magic"
            except overlay.MagicUnavailable as exc:
                warnings.append(f"continuous_overlay: MAGIC unavailable ({exc}); using raw X")

        features, feat_warnings = overlay.resolve_features(
            adata, overlay_cfg, random_state=seed, layer=gene_layer
        )
        warnings += feat_warnings
        if not features:
            return self._skip("no resolvable overlay features", warnings=warnings)

        apply_theme("notebook")
        artifacts, n_figures = [], 0
        for tag in tags:
            spec = plots.EMBEDDING_REGISTRY.get(tag)
            if spec is None or spec["obsm"] not in adata.obsm:
                warnings.append(f"continuous_overlay: embedding '{tag}' unavailable")
                continue
            coords = dense_matrix(adata.obsm[spec["obsm"]])
            expr_cmap = str(overlay_cfg.expression_cmap)
            score_cmap = str(overlay_cfg.score_cmap)
            # Track used stems per embedding to detect and de-duplicate collisions.
            used_stems: dict[str, int] = {}
            for feat in features:
                try:
                    # Expression (genes) is unsigned -> a sequential heat map (magma).
                    # Scores (programs, cell-cycle) are signed around 0 -> a diverging map
                    # centred at 0, so blue is genuinely below-average and red above, the
                    # way the published cell-cycle figure reads. Colouring a signed score
                    # with a sequential ramp hides the sign, which is the whole point of it.
                    signed = feat.kind in ("program", "cell_cycle")
                    if signed:
                        finite = feat.values[np.isfinite(feat.values)]
                        vlim = float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0
                        vlim = vlim or 1.0
                        cmap, vmin, vmax = score_cmap, -vlim, vlim
                    else:
                        cmap, vmin, vmax = expr_cmap, None, None
                    fig = plots.continuous_overlay(
                        coords,
                        feat.values,
                        title=feat.label,
                        axis_labels=spec["axis"],
                        cmap=cmap,
                        vmin=vmin,
                        vmax=vmax,
                        view_percentile=_view_percentile(config),
                        cbar_label=overlay.colour_label(
                            feat.kind, layer=gene_layer or overlay_cfg.layer
                        )
                        or None,
                    )
                    safe = re.sub(r"[^0-9A-Za-z_.-]", "_", feat.label)
                    # De-duplicate stem collisions: append counter if already used.
                    if safe in used_stems:
                        used_stems[safe] += 1
                        disambiguated = f"{safe}_{feat.kind}_{used_stems[safe]}"
                        warnings.append(
                            f"continuous_overlay: filename collision for '{feat.label}' "
                            f"(sanitized='{safe}'), disambiguated to '{disambiguated}'"
                        )
                        safe = disambiguated
                    else:
                        used_stems[safe] = 0
                    paths = save_figure(
                        fig, figures_dir, f"overlay_{tag}_{safe}", formats=formats, dpi=dpi
                    )
                    artifacts += figure_artifacts(
                        paths,
                        name="embedding_figure",
                        description=f"{tag} overlay of {feat.kind} '{feat.label}'.",
                    )
                    n_figures += 1
                except Exception as exc:  # noqa: BLE001
                    warnings.append(
                        f"continuous_overlay: {tag}/{feat.label} failed: {str(exc)[:200]}"
                    )

        if n_figures == 0:
            return self._skip("no figures rendered", warnings=warnings)
        return StageResult(
            adata=adata,
            artifacts=artifacts,
            notes=[f"continuous_overlay rendered {n_figures} figures."],
            warnings=warnings,
            metrics={
                "method": self.name,
                "n_figures": n_figures,
                "magic_used": gene_layer is not None,
            },
            backend="python",
        )


__all__ = [
    "CategoricalEmbeddingMethod",
    "ContinuousOverlayMethod",
    "PagaMethod",
    "PhateMethod",
    "UmapMethod",
]
