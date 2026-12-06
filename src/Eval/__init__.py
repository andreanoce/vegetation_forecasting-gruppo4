from src.Eval.baselines import (
    DeterministicPersistenceBaseline,
    ProbabilisticPersistenceBaseline,
)
from src.Eval.evaluator import (
    build_comparison_table,
    evaluate_model,
    flatten_metrics_report,
    load_evaluation_report,
    print_metrics_summary,
    save_evaluation_results,
)
from src.Eval.losses import MaskedPinballLoss
from src.Eval.report_metrics import (
    compute_all_metrics,
    compute_metrics_slice,
)
from src.Eval.plots import (
    generate_all_report_plots,
    plot_calibration_summary,
    plot_climate_breakdown,
    plot_forecast_examples,
    plot_horizon_degradation,
    plot_model_comparison,
    plot_reliability_diagram,
)

__all__ = [
    # Metriche & Loss
    "compute_all_metrics",
    "compute_metrics_slice",
    "MaskedPinballLoss",
    # Baseline
    "DeterministicPersistenceBaseline",
    "ProbabilisticPersistenceBaseline",
    # Evaluator & Export
    "evaluate_model",
    "flatten_metrics_report",
    "print_metrics_summary",
    "save_evaluation_results",
    "load_evaluation_report",
    "build_comparison_table",
    # Grafici
    "plot_model_comparison",
    "plot_horizon_degradation",
    "plot_climate_breakdown",
    "plot_calibration_summary",
    "plot_reliability_diagram",
    "plot_forecast_examples",
    "generate_all_report_plots",
]