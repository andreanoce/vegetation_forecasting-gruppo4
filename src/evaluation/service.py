from src.evaluation.evaluator import evaluate_model, save_evaluation_results
from src.evaluation.plots import generate_all_report_plots
from src.preprocessing.contracts import dataset_provenance
from src.core.identity import code_identity


def evaluate_and_save(model, loader, scaler, device, split, run_dir, *, name=None, plots=False,
                      inference_only=False, checkpoint=None):
    """Valuta il modello su uno split e salva report e grafici."""
    report = evaluate_model(model, loader, scaler=scaler, device=device, model_name=name,
                            split_name=split, return_predictions=True, inference_only=inference_only)
    report["metadata"].update(run_id=run_dir.name, code=code_identity(), scaler=scaler.to_dict(),
                              data=dataset_provenance(loader.dataset), checkpoint=checkpoint)
    if getattr(model, "fit_provenance", None) is not None:
        report["metadata"].update(baseline_fit=model.fit_provenance,
                                  residual_counts=model.residual_counts)
    save_evaluation_results(report, run_dir, save_predictions=True)
    if plots:
        generate_all_report_plots(report, run_dir / "plots")
    report.pop("predictions", None)
    if not inference_only:
        print(name or getattr(model, "name", type(model).__name__), split, report["overall"], flush=True)
    else:
        print("Predict:", report["prediction_diagnostics"], flush=True)
    return report
