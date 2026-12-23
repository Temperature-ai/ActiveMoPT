"""Checkpoint selection criteria for closed-loop policy evaluation."""

METRIC_FIELDS = {
    "miou": "mean_final_iou",
    "acc25": "success_at_025",
    "acc50": "success_at_050",
}


def selection_score(metrics, metric):
    return float(metrics[METRIC_FIELDS[metric]])


def resume_selection_score(checkpoint, metric):
    saved_metric = checkpoint.get(
        "selection_metric", checkpoint.get("grpo_config", {}).get("selection_metric", "miou")
    )
    if saved_metric != metric:
        raise ValueError(
            f"Resume checkpoint selects by {saved_metric}, but --selection_metric is {metric}. "
            "Keep the same criterion when resuming a run."
        )
    metrics = checkpoint.get("metrics", {})
    return metrics.get("best_selection_score", metrics.get("best_mean_final_iou") if metric == "miou" else None)
