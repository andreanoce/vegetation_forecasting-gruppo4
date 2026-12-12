from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

import matplotlib

# Usa backend non interattivo negli script CLI, senza interferire con Jupyter Notebook
if "matplotlib.pyplot" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.evaluation.evaluator import _sanitize_prefix, build_comparison_table, load_evaluation_report
from src.evaluation.report_schema import METRIC_SCHEMA, report_schema, metric_inputs
from src.evaluation.report_metrics import (
    CLIMATE_CLASSES,
    QUANTILES,
    TARGET_NAMES,
    _short_target_name,
    _validate_quantiles,
)

METRIC_LABELS: dict[str, str] = {
    "rmse": "RMSE",
    "mae": "MAE",
    "wmape": "WMAPE",
    "mase": "MASE (teacher)",
    "relmae_persistence": "RelMAE vs Persistence",
    "pinball_loss": "Pinball Loss",
    "crps": "CRPS (trapezoidal)",
    "wis": "WIS (candidate support)",
    "coverage": "Coverage",
    "interval_width": "Interval Width",
    "picp": "PICP (Coverage)",
    "calibration_error": "Calibration Error",
    "mpiw": "MPIW (Interval Width)",
    "quantile_crossing_rate": "Quantile Crossing Rate",
    "quantile_calibration_error": "Quantile Calibration Error (ECE)",
}

def _safe_float(val: Any) -> float:
    """Converte scalari o None in float (restituendo NaN se mancante/non numerico)."""
    if val is None:
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _to_numpy(arr: Any, dtype: Any | None = None) -> np.ndarray:
    """Converte in sicurezza PyTorch Tensor, ndarray o liste in np.ndarray."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)


def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.upper())


def _finalize_figure(
    fig: plt.Figure,
    save_path: Union[str, Path, None],
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """Salva la figura su disco (se save_path è valorizzato) e libera la memoria."""
    saved: Path | None = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=dpi, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return saved


def _as_comparison_df(
    data: Union[pd.DataFrame, Sequence[Union[str, Path, Mapping[str, Any]]]],
    metrics: Sequence[str],
) -> pd.DataFrame:
    """Normalizza in DataFrame sia una tabella già pronta sia una sequenza di report/JSON."""
    if "crps_quantile_approx" in metrics:
        raise ValueError("Alias storico rimosso; scegliere wis oppure crps.")
    if isinstance(data, pd.DataFrame):
        if "metric_schema" not in data or not (data["metric_schema"] == METRIC_SCHEMA).all():
            raise ValueError("Grafici di confronto richiedono una tabella E.3.2 versionata.")
        return data.copy()
    table = build_comparison_table(reports=data, section="overall", metrics=metrics)
    if "metric_schema" not in table or not (table["metric_schema"] == METRIC_SCHEMA).all():
        raise ValueError("Grafici di confronto richiedono report E.3.2 versionati.")
    return table


def _plot_grouped_bars(
    ax: plt.Axes,
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    ref_line: tuple[float, str] | None = None,
) -> None:
    """Disegna barre raggruppate per (split x model) in puro Matplotlib senza warning di Seaborn."""
    if df.duplicated(["split", "model"]).any():
        raise ValueError("Confronto ambiguo: piu' report per modello e split. Selezionare un run.")
    splits = list(dict.fromkeys(df["split"].astype(str).tolist()))
    models = list(dict.fromkeys(df["model"].astype(str).tolist()))
    n_splits = len(splits)
    n_models = len(models)

    x = np.arange(n_splits, dtype=np.float64)
    total_width = 0.78
    bar_width = total_width / max(n_models, 1)
    palette = sns.color_palette("colorblind", n_colors=max(n_models, 3))

    for m_idx, model_name in enumerate(models):
        heights = []
        for split_name in splits:
            sub = df[(df["model"].astype(str) == model_name) & (df["split"].astype(str) == split_name)]
            heights.append(_safe_float(sub[metric].iloc[0]) if len(sub) > 0 else float("nan"))

        offsets = x - total_width / 2.0 + (m_idx + 0.5) * bar_width
        plot_vals = [h if math.isfinite(h) else float("nan") for h in heights]
        bars = ax.bar(
            offsets,
            plot_vals,
            width=bar_width * 0.92,
            label=model_name,
            color=palette[m_idx],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )

        for bar, h in zip(bars, heights):
            if not math.isfinite(h):
                ax.annotate("N/A", xy=(bar.get_x() + bar.get_width() / 2.0, 0),
                            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            else:
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    if ref_line is not None:
        ref_val, ref_label = ref_line
        ax.axhline(
            ref_val,
            color="#c0392b",
            linestyle="--",
            linewidth=1.3,
            label=ref_label,
            zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.margins(y=0.15)
    ax.legend(frameon=True, fontsize=8.5, loc="best")


def plot_model_comparison(
    data: Union[pd.DataFrame, Sequence[Union[str, Path, Mapping[str, Any]]]],
    metric: str = "rmse",
    save_path: Union[str, Path, None] = None,
    title: str | None = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Grafico a barre raggruppate per confrontare più modelli sugli split (es. val_id, ood_s, ood_t)
    su una singola metrica (es. 'rmse', 'mase', 'crps', 'pinball_loss').
    """
    df = _as_comparison_df(data, metrics=(metric,))
    if df.empty or metric not in df.columns:
        raise ValueError(f"Impossibile generare il confronto: metrica '{metric}' assente o DataFrame vuoto.")

    ref_line: tuple[float, str] | None = None
    if metric == "relmae_persistence":
        ref_line = (1.0, "Persistence (RelMAE = 1.0)")
    elif metric == "mase":
        ref_line = (1.0, "MASE = 1 (ratio reference)")
    elif metric in ("picp", "coverage"):
        ref_line = (0.80, "Nominal Coverage (0.80)")

    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(max(6.5, 2.2 * df["split"].nunique()), 4.6))
        _plot_grouped_bars(
            ax=ax,
            df=df,
            metric=metric,
            ylabel=_metric_label(metric),
            title=title or f"Model Comparison Across Splits — {_metric_label(metric)}",
            ref_line=ref_line,
        )
        fig.tight_layout()
    return _finalize_figure(fig, save_path, dpi=dpi, close=close)


def plot_horizon_degradation(
    report: Mapping[str, Any],
    metric: str = "rmse",
    save_path: Union[str, Path, None] = None,
    title: str | None = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Mostra l'andamento della metrica da step_1 a step_3 separatamente per ogni indice
    (NDVI, GNDVI, EVI) e per la media complessiva (overall).
    """
    if report_schema(report) != METRIC_SCHEMA:
        raise ValueError("Grafico per orizzonte: report E.3.2 versionato richiesto.")
    if metric not in report.get("overall", {}):
        raise ValueError(f"Metrica non applicabile: {metric}")
    by_step = report.get("by_step", {})
    by_st = report.get("by_step_and_target", {})
    if not by_step or not by_st:
        raise ValueError("Il report non contiene 'by_step' o 'by_step_and_target'.")

    step_keys = sorted(by_step.keys(), key=lambda s: int(s.split("_")[-1]) if "_" in s else 0)
    x = np.arange(1, len(step_keys) + 1)
    target_keys = list(next(iter(by_st.values())).keys())

    meta = report.get("metadata", {})
    model_name = meta.get("model_name", "Model")
    split_name = meta.get("split", "eval")

    palette = sns.color_palette("colorblind", n_colors=max(len(target_keys), 3))
    markers = ("o", "s", "^", "D", "v")

    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(6.8, 4.4))

        for t_idx, t_name in enumerate(target_keys):
            vals = [_safe_float(by_st[sk].get(t_name, {}).get(metric)) for sk in step_keys]
            ax.plot(
                x,
                vals,
                marker=markers[t_idx % len(markers)],
                linewidth=2.0,
                markersize=6,
                color=palette[t_idx],
                label=t_name,
            )
            for xi, yi in zip(x, vals):
                if math.isfinite(yi):
                    ax.annotate(
                        f"{yi:.3f}",
                        xy=(xi, yi),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                        color=palette[t_idx],
                    )

        overall_vals = [_safe_float(by_step[sk].get(metric)) for sk in step_keys]
        ax.plot(
            x,
            overall_vals,
            marker="X",
            linestyle="--",
            linewidth=2.2,
            markersize=7,
            color="#2c3e50",
            label="Overall",
        )

        if metric == "relmae_persistence":
            ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=1.3, label="Persistence (1.0)")
        elif metric == "mase":
            ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=1.3, label="MASE = 1")
        elif metric in ("picp", "coverage"):
            ax.axhline(0.80, color="#c0392b", linestyle=":", linewidth=1.3, label="Nominal (0.80)")

        ax.set_xticks(x)
        ax.set_xticklabels([f"Step {i}" for i in x], fontsize=10)
        ax.set_xlabel("Forecast Horizon (Clear-Sky Steps)", fontsize=10)
        ax.set_ylabel(_metric_label(metric), fontsize=10)

        if title is not None:
            resolved_title = title
        elif metric in ("mase", "relmae_persistence"):
            resolved_title = f"{_metric_label(metric)} — {model_name} [{split_name}]"
        elif metric in ("picp", "coverage"):
            resolved_title = f"Coverage Across Horizons ({_metric_label(metric)}) — {model_name} [{split_name}]"
        else:
            resolved_title = f"Horizon Degradation ({_metric_label(metric)}) — {model_name} [{split_name}]"

        ax.set_title(resolved_title, fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=9, loc="best")
        fig.tight_layout()

    return _finalize_figure(fig, save_path, dpi=dpi, close=close)


def plot_climate_breakdown(
    report: Mapping[str, Any],
    metric: str = "rmse",
    min_samples: int = 1,
    save_path: Union[str, Path, None] = None,
    title: str | None = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Grafico a barre orizzontali ordinato per classe climatica di Köppen, con conteggio campioni
    e linea verticale di riferimento sulla media complessiva (utile per analizzare ood_s).
    """
    if report_schema(report) != METRIC_SCHEMA:
        raise ValueError("Grafico climatico: report E.3.2 versionato richiesto.")
    by_climate = report.get("by_climate", {})
    if not by_climate:
        raise ValueError("Il report non contiene 'by_climate' (passa climate_idx all'evaluator).")

    entries: list[tuple[str, float, int]] = []
    for cls_name, m_dict in by_climate.items():
        n_cls = int(m_dict.get("n_samples", m_dict.get("n_valid", 0)))
        val = _safe_float(m_dict.get(metric))
        if n_cls >= min_samples and math.isfinite(val):
            entries.append((cls_name, val, n_cls))

    if not entries:
        raise ValueError(
            f"Nessuna classe climatica con almeno {min_samples} campioni e metrica '{metric}' finita."
        )

    # Ordine crescente dal basso verso l'alto (peggiore in alto)
    entries.sort(key=lambda item: item[1])
    labels = [f"{name} (n={n})" for name, _, n in entries]
    values = [v for _, v, _ in entries]

    meta = report.get("metadata", {})
    model_name = meta.get("model_name", "Model")
    split_name = meta.get("split", "eval")
    overall_val = _safe_float(report.get("overall", {}).get(metric))

    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(7.2, max(3.6, 0.48 * len(entries) + 1.4)))
        y_pos = np.arange(len(entries))
        colors = sns.color_palette("viridis", n_colors=len(entries))

        bars = ax.barh(y_pos, values, color=colors, edgecolor="black", linewidth=0.5, zorder=3)
        for bar, val in zip(bars, values):
            ax.annotate(
                f"{val:.4f}",
                xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2.0),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8.5,
            )

        if math.isfinite(overall_val):
            ax.axvline(
                overall_val,
                color="#c0392b",
                linestyle="--",
                linewidth=1.4,
                label=f"Overall ({overall_val:.4f})",
                zorder=4,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.set_xlabel(_metric_label(metric), fontsize=10)
        ax.set_title(
            title or f"Performance by Köppen Climate ({_metric_label(metric)}) — {model_name} [{split_name}]",
            fontsize=11,
            fontweight="bold",
        )
        # Margine destro per non tagliare le etichette numeriche
        max_v = max(values)
        ax.set_xlim(0.0, max_v * 1.18 if max_v > 0 else 1.0)
        if math.isfinite(overall_val):
            ax.legend(frameon=True, fontsize=9, loc="lower right")
        fig.tight_layout()

    return _finalize_figure(fig, save_path, dpi=dpi, close=close)


def plot_calibration_summary(
    data: Union[Mapping[str, Any], pd.DataFrame, Sequence[Union[str, Path, Mapping[str, Any]]]],
    nominal_coverage: float = 0.80,
    save_path: Union[str, Path, None] = None,
    title: str | None = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Grafico affiancato di calibrazione probabilistica:
      - Pannello sinistro: PICP (Coverage empirica rispetto al target nominale 0.80)
      - Pannello destro:   MPIW (ampiezza media dell'intervallo [q10, q90])

    Accetta:
      - un singolo report (confronta overall + NDVI/GNDVI/EVI), oppure
      - un DataFrame / lista di report (confronta modelli su val_id, ood_s, ood_t).
    """
    if isinstance(data, Mapping):
        if report_schema(data) != METRIC_SCHEMA or data.get("metadata", {}).get("forecast_kind") != "probabilistic":
            raise ValueError("Calibrazione richiede report probabilistico E.3.2.")
        meta = data.get("metadata", {})
        model_name = meta.get("model_name", "Model")
        split_name = meta.get("split", "eval")
        rows = [
            {
                "model": model_name,
                "split": "Overall",
                "picp": _safe_float(data.get("overall", {}).get("picp")),
                "mpiw": _safe_float(data.get("overall", {}).get("mpiw")),
            }
        ]
        for t_name, m_dict in data.get("by_target", {}).items():
            rows.append(
                {
                    "model": model_name,
                    "split": t_name,
                    "picp": _safe_float(m_dict.get("picp")),
                    "mpiw": _safe_float(m_dict.get("mpiw")),
                }
            )
        df = pd.DataFrame(rows)
        default_title = f"Probabilistic Calibration — {model_name} [{split_name}]"
    else:
        df = _as_comparison_df(data, metrics=("picp", "mpiw"))
        default_title = "Probabilistic Calibration — PICP vs MPIW"

    if df.empty:
        raise ValueError("Nessun dato disponibile per generare il grafico di calibrazione.")

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(max(10.5, 2.4 * df["split"].nunique() + 4.5), 4.5))

        _plot_grouped_bars(
            ax=axes[0],
            df=df,
            metric="picp",
            ylabel="PICP (Empirical Coverage)",
            title="Coverage (PICP)",
            ref_line=(nominal_coverage, f"Nominal ({nominal_coverage:.0%})"),
        )
        axes[0].set_ylim(0.0, 1.08)

        _plot_grouped_bars(
            ax=axes[1],
            df=df,
            metric="mpiw",
            ylabel="MPIW (q90 - q10)",
            title="Interval Width (MPIW)",
            ref_line=None,
        )

        fig.suptitle(title or default_title, fontsize=12, fontweight="bold", y=1.02)
        fig.tight_layout()

    return _finalize_figure(fig, save_path, dpi=dpi, close=close)

def plot_reliability_diagram(
    data: Union[Mapping[str, Any], Sequence[Union[str, Path, Mapping[str, Any]]]],
    section: str = "overall",
    save_path: Union[str, Path, None] = None,
    title: str | None = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Reliability Diagram (calibrazione marginale per singolo quantile):
    confronta il livello nominale q_k (asse X) con la copertura empirica P(y <= y_hat_{q_k})
    (asse Y) rispetto alla diagonale ideale y = x.

    Accetta:
      - un singolo report (mostra Overall + NDVI/GNDVI/EVI), oppure
      - una sequenza di report o percorsi JSON (confronta più modelli/split).
    """
    curves: list[tuple[str, np.ndarray, np.ndarray, float, bool]] = []

    def _extract_curve(
        slice_dict: Mapping[str, Any],
        q_vals: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        q_arr = np.asarray(q_vals, dtype=np.float64)
        emp = np.array(
            [
                _safe_float(slice_dict.get(f"empirical_coverage_q{int(round(q * 100)):02d}"))
                for q in q_arr
            ],
            dtype=np.float64,
        )
        if not np.any(np.isfinite(emp)):
            return None
        ece = _safe_float(slice_dict.get("quantile_calibration_error"))
        if not math.isfinite(ece):
            ece = float(np.nanmean(np.abs(emp - q_arr)))
        return q_arr, emp, ece

    if isinstance(data, Mapping):
        if report_schema(data) != METRIC_SCHEMA or data.get("metadata", {}).get("forecast_kind") != "probabilistic":
            raise ValueError("Reliability richiede report probabilistico E.3.2.")
        meta = data.get("metadata", {})
        model_name = meta.get("model_name", "Model")
        split_name = meta.get("split", "eval")
        q_vals = data.get("quantiles", QUANTILES)

        for t_name, m_dict in data.get("by_target", {}).items():
            extracted = _extract_curve(m_dict, q_vals)
            if extracted is not None:
                curves.append((t_name, *extracted, False))

        overall_slice = data.get(section, data.get("overall", {}))
        extracted_ov = _extract_curve(overall_slice, q_vals)
        if extracted_ov is not None:
            ov_label = "Macro Overall" if section == "macro_overall" else "Overall"
            curves.append((ov_label, *extracted_ov, True))

        default_title = f"Quantile Reliability Diagram — {model_name} [{split_name}]"
    else:
        for item in data:
            rep = load_evaluation_report(item) if isinstance(item, (str, Path)) else item
            if report_schema(rep) != METRIC_SCHEMA:
                raise ValueError("Reliability: report E.3.2 versionato richiesto.")
            meta = rep.get("metadata", {})
            if meta.get("forecast_kind") == "point_only":
                continue
            lbl = f"{meta.get('model_name', 'Model')} [{meta.get('split', 'eval')}]"
            q_vals = rep.get("quantiles", QUANTILES)
            slice_dict = rep.get(section, rep.get("overall", {}))
            extracted = _extract_curve(slice_dict, q_vals)
            if extracted is not None:
                curves.append((lbl, *extracted, False))
        default_title = "Quantile Reliability Diagram — Model Comparison"

    if not curves:
        raise ValueError(
            "Nessuna metrica 'empirical_coverage_qXX' valida trovata per il Reliability Diagram."
        )

    palette = sns.color_palette("colorblind", n_colors=max(len(curves), 3))
    markers = ("o", "s", "^", "D", "v", "P")

    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(6.2, 5.4))

        # Diagonale ideale y = x
        ax.plot(
            [0.0, 1.0],
            [0.0, 1.0],
            color="#c0392b",
            linestyle="--",
            linewidth=1.5,
            label="Ideal Calibration (y = x)",
            zorder=2,
        )

        all_ticks: set[float] = set()
        color_idx = 0
        for label, q_arr, emp, ece, is_overall in curves:
            all_ticks.update(q_arr.tolist())
            legend_lbl = f"{label} (ECE={ece:.3f})" if math.isfinite(ece) else label
            if is_overall:
                ax.plot(
                    q_arr,
                    emp,
                    marker="X",
                    linestyle="--",
                    linewidth=2.3,
                    markersize=7.5,
                    color="#2c3e50",
                    label=legend_lbl,
                    zorder=4,
                )
            else:
                ax.plot(
                    q_arr,
                    emp,
                    marker=markers[color_idx % len(markers)],
                    linewidth=2.0,
                    markersize=6.5,
                    color=palette[color_idx % len(palette)],
                    label=legend_lbl,
                    zorder=3,
                )
                color_idx += 1

        ticks = sorted(all_ticks)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"q{int(round(t * 100)):02d}\n({t:.1f})" for t in ticks], fontsize=9.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Nominal Quantile Level", fontsize=10)
        ax.set_ylabel("Empirical Coverage  P(y ≤ ŷ_q)", fontsize=10)
        ax.set_title(title or default_title, fontsize=11, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.5, loc="upper left")
        fig.tight_layout()

    return _finalize_figure(fig, save_path, dpi=dpi, close=close)

def plot_forecast_examples(
    y_true: Any,
    y_pred: Any,
    target_valid: Any | None = None,
    last_clear_raw: Any | None = None,
    climate_idx: Any | None = None,
    n_examples: int = 4,
    selection: str = "random",
    sample_indices: Sequence[int] | None = None,
    seed: int = 42,
    quantiles: Sequence[float] = QUANTILES,
    target_names: Sequence[str] = TARGET_NAMES,
    climate_classes: Sequence[str] = CLIMATE_CLASSES,
    model_name: str = "Model",
    split_name: str = "eval",
    save_path: Union[str, Path, None] = None,
    dpi: int = 300,
    close: bool = True,
) -> Path | None:
    """
    Griglia qualitativa (n_examples x 3 indici) che mostra per ciascuna finestra:
      - ultimo valore clear-sky storico (t = 0, se disponibile)
      - valori reali futuri y_true (escludendo eventuali target mascherati)
      - mediana prevista q50 e banda di incertezza ombreggiata [q_low, q_high]

    Parametro `selection`: 'random', 'best' (MAE minore) o 'worst' (MAE maggiore).
    """
    yt = _to_numpy(y_true, dtype=np.float64)            # (N, H, C)
    yp = _to_numpy(y_pred, dtype=np.float64)            # (N, H, C, Q)
    if yt.ndim != 3 or yp.ndim != 4 or yp.shape[:3] != yt.shape:
        raise ValueError(
            f"Shape incoerenti: y_true={yt.shape}, y_pred={yp.shape} (attese (N,H,C) e (N,H,C,Q))."
        )

    q_arr, med_idx = _validate_quantiles(quantiles)
    if yp.shape[-1] != len(q_arr):
        raise ValueError(
            f"L'ultima dimensione di y_pred ({yp.shape[-1]}) non corrisponde "
            f"al numero di quantili forniti ({len(q_arr)})."
        )

    n_samples, n_steps, n_targets = yt.shape
    if n_samples == 0:
        raise ValueError("Impossibile plottare esempi: 0 campioni forniti.")

    if target_valid is not None:
        valid_mask = (_to_numpy(target_valid, dtype=np.float64) > 0.5) & np.isfinite(yt)
    else:
        valid_mask = np.isfinite(yt)
    valid_mask &= np.abs(yt) <= 1.0

    lc = _to_numpy(last_clear_raw, dtype=np.float64) if last_clear_raw is not None else None
    c_idx_arr = _to_numpy(climate_idx, dtype=np.int64) if climate_idx is not None else None

    if sample_indices is not None:
        chosen = [int(i) for i in sample_indices if 0 <= int(i) < n_samples]
    else:
        k = min(int(n_examples), n_samples)
        if selection == "random":
            rng = np.random.default_rng(seed)
            chosen = rng.choice(n_samples, size=k, replace=False).tolist()
        elif selection in ("best", "worst"):
            abs_err = np.where(valid_mask, np.abs(yt - yp[:, :, :, med_idx]), np.nan)
            counts = valid_mask.sum(axis=(1, 2))
            sums = np.where(valid_mask, abs_err, 0.0).sum(axis=(1, 2))
            sample_mae = np.divide(sums, counts, out=np.full(n_samples, np.nan), where=counts > 0)
            valid_samples = np.flatnonzero(np.isfinite(sample_mae))
            if valid_samples.size == 0:
                chosen = list(range(k))
            else:
                order = np.argsort(sample_mae[valid_samples])
                if selection == "worst":
                    order = order[::-1]
                chosen = valid_samples[order[:k]].tolist()
        else:
            raise ValueError(f"selection='{selection}' non valida: usa 'random', 'best' o 'worst'.")

    if not chosen:
        raise ValueError("Nessun indice campione valido da visualizzare.")

    if not np.isfinite(yp).all() or np.any(yp[..., :-1] > yp[..., 1:]):
        raise ValueError("Non plottare quantili non finiti o invertiti.")
    short_names = [_short_target_name(t) for t in target_names]
    steps_x = np.arange(1, n_steps + 1)
    pi_pct = int(round((q_arr[-1] - q_arr[0]) * 100))
    pi_label = f"{pi_pct}% PI [q{int(round(q_arr[0] * 100)):02d}, q{int(round(q_arr[-1] * 100)):02d}]"

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(
            len(chosen),
            n_targets,
            figsize=(4.4 * n_targets, 2.9 * len(chosen)),
            squeeze=False,
            sharex=True,
        )

        for row_i, s_idx in enumerate(chosen):
            clim_tag = ""
            if c_idx_arr is not None:
                cid = int(c_idx_arr[s_idx])
                cname = climate_classes[cid] if 0 <= cid < len(climate_classes) else f"cls_{cid}"
                clim_tag = f" | {cname}"

            for col_j in range(n_targets):
                ax = axes[row_i, col_j]
                y_low = yp[s_idx, :, col_j, 0]
                y_med = yp[s_idx, :, col_j, med_idx]
                y_high = yp[s_idx, :, col_j, -1]
                y_gt = yt[s_idx, :, col_j]
                v_mask = valid_mask[s_idx, :, col_j]

                # Ultimo valore storico osservato a t = 0
                if lc is not None and math.isfinite(lc[s_idx, col_j]):
                    last_val = lc[s_idx, col_j]
                    ax.scatter(
                        [0],
                        [last_val],
                        color="#7f8c8d",
                        marker="D",
                        s=42,
                        zorder=5,
                        label="Last clear (t=0)",
                    )
                    ax.plot(
                        [0, 1],
                        [last_val, y_med[0]],
                        color="#2980b9",
                        linestyle=":",
                        linewidth=1.2,
                        alpha=0.8,
                    )

                # Banda [q_low, q_high] (ordinata per evitare glitch in caso di quantile crossing) e mediana q50
                if len(q_arr) > 1:
                    ax.fill_between(
                        steps_x,
                        y_low,
                        y_high,
                        color="#3498db",
                        alpha=0.25,
                        label=pi_label,
                    )
                ax.plot(
                    steps_x,
                    y_med,
                    color="#2980b9",
                    marker="o",
                    linewidth=2.0,
                    markersize=5,
                    label="Point forecast" if len(q_arr) == 1 else "Predicted q50",
                )

                # Valori reali validi
                if np.any(v_mask):
                    ax.plot(
                        steps_x[v_mask],
                        y_gt[v_mask],
                        color="#e74c3c",
                        marker="x",
                        linestyle="--",
                        linewidth=1.5,
                        markersize=7,
                        markeredgewidth=2.0,
                        label="Ground truth",
                    )

                if row_i == 0:
                    ax.set_title(short_names[col_j], fontsize=11, fontweight="bold")
                if col_j == 0:
                    ax.set_ylabel(f"Sample #{s_idx}{clim_tag}", fontsize=9.5, fontweight="bold")
                if row_i == len(chosen) - 1:
                    tick_positions = [0, *steps_x.tolist()] if lc is not None else steps_x.tolist()
                    tick_labels = ["t=0", *[f"S{s}" for s in steps_x]] if lc is not None else [f"S{s}" for s in steps_x]
                    ax.set_xticks(tick_positions)
                    ax.set_xticklabels(tick_labels, fontsize=9)

        legend_entries: dict[str, Any] = {}
        for ax in axes.flat:
            for handle, lbl in zip(*ax.get_legend_handles_labels()):
                if lbl not in legend_entries:
                    legend_entries[lbl] = handle

        if legend_entries:
            fig.legend(
                list(legend_entries.values()),
                list(legend_entries.keys()),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.995),
                ncol=len(legend_entries),
                frameon=True,
                fontsize=9,
            )

        fig.suptitle(
            f"Forecast Examples ({selection}) — {model_name} [{split_name}]",
            fontsize=12,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

    return _finalize_figure(fig, save_path, dpi=dpi, close=close)


def generate_all_report_plots(
    report: Mapping[str, Any],
    output_dir: Union[str, Path],
    prefix: str | None = None,
    predictions: Mapping[str, Any] | None = None,
    horizon_metrics: Sequence[str] = ("rmse", "crps"),
    climate_metric: str = "rmse",
    n_examples: int = 4,
    dpi: int = 300,
) -> dict[str, Path]:
    """
    Genera e salva in `output_dir` l'intera suite di grafici diagnostici per un singolo report:
      - curve di degrado per orizzonte (per ciascuna metrica in `horizon_metrics`)
      - breakdown per classe climatica di Köppen (se presente nel report)
      - riepilogo calibrazione probabilistica (PICP + MPIW)
      - esempi qualitativi di serie temporali con banda [q_low, q_high] (se presenti le predizioni)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = report.get("metadata", {})
    model_name = str(meta.get("model_name", "model"))
    split_name = str(meta.get("split", "eval"))
    raw_prefix = f"{model_name}_{split_name}" if prefix is None else str(prefix)
    prefix = _sanitize_prefix(raw_prefix, default="eval")

    saved: dict[str, Path] = {}

    for m_name in horizon_metrics:
        if m_name not in report.get("overall", {}):
            continue
        p = plot_horizon_degradation(
            report=report,
            metric=m_name,
            save_path=out_dir / f"{prefix}_horizon_{m_name}.png",
            dpi=dpi,
        )
        if p is not None:
            saved[f"horizon_{m_name}"] = p

    if report.get("by_climate"):
        try:
            p = plot_climate_breakdown(
                report=report,
                metric=climate_metric,
                save_path=out_dir / f"{prefix}_climate_{climate_metric}.png",
                dpi=dpi,
            )
            if p is not None:
                saved[f"climate_{climate_metric}"] = p
        except ValueError as exc:
            warnings.warn(
                f"Grafico climatico non generato: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    if report.get("metadata", {}).get("forecast_kind") == "probabilistic":
        p_cal = plot_calibration_summary(
            data=report,
            save_path=out_dir / f"{prefix}_calibration.png",
            dpi=dpi,
        )
        if p_cal is not None:
            saved["calibration"] = p_cal

    rep_quantiles = report.get("quantiles", QUANTILES)
    first_cov_key = f"empirical_coverage_q{int(round(float(rep_quantiles[0]) * 100)):02d}"
    if first_cov_key in report.get("overall", {}):
        try:
            p_rel = plot_reliability_diagram(
                data=report,
                save_path=out_dir / f"{prefix}_reliability.png",
                dpi=dpi,
            )
            if p_rel is not None:
                saved["reliability"] = p_rel
        except ValueError as exc:
            warnings.warn(
                f"Grafico di reliability non generato: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    preds_bundle = predictions if predictions is not None else report.get("predictions")
    if preds_bundle is not None and "y_true" in preds_bundle and "y_pred" in preds_bundle:
        kind = meta.get("forecast_kind")
        metric_pred, metric_q = metric_inputs(
            preds_bundle["y_pred"], kind, meta.get("prediction_quantiles", QUANTILES)
        )
        p_ex = plot_forecast_examples(
            y_true=preds_bundle["y_true"],
            y_pred=metric_pred,
            target_valid=preds_bundle.get("target_valid"),
            last_clear_raw=preds_bundle.get("last_clear_target_raw"),
            climate_idx=preds_bundle.get("climate_idx"),
            n_examples=n_examples,
            selection="random",
            quantiles=metric_q,
            model_name=model_name,
            split_name=split_name,
            save_path=out_dir / f"{prefix}_examples.png",
            dpi=dpi,
        )
        if p_ex is not None:
            saved["examples"] = p_ex

    return saved
