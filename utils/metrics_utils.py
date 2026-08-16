import json
import os


def write_metrics_summary(log_path, metrics):
    """Persist machine-readable scene metrics for batch scripts."""
    summary_path = os.path.join(log_path, "metrics_summary.json")
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path, encoding="utf-8") as summary_file:
            summary = json.load(summary_file)
    summary.update(metrics)
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, sort_keys=True)
        summary_file.write("\n")
    return summary_path
