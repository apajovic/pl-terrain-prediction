"""Read-only sidecar mirroring axial fine-tuning curves.json files into MLflow.

The training runner is never touched; each stage directory becomes one MLflow run,
and only validation rows not yet logged are appended (safe to rerun or --watch).
"""
import argparse
import json
import time
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

DB = 87.0


def stage_run(client, experiment_id, root, stage_dir):
    key = f"{root.name}/{stage_dir.name}"
    found = client.search_runs([experiment_id], f"tags.stage_key = '{key}'", max_results=1)
    if found:
        return found[0].info.run_id
    run = client.create_run(experiment_id, run_name=stage_dir.name,
                            tags={"stage_key": key, "source": "mirror_axial_finetune_mlflow"})
    stage_file = stage_dir / "stage.json"
    if stage_file.exists():
        stage = json.loads(stage_file.read_text())
        for name, value in _flatten(stage).items():
            client.log_param(run.info.run_id, name[:250], str(value)[:500])
    return run.info.run_id


def _flatten(value, prefix=""):
    out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    elif not isinstance(value, list):
        out[prefix.rstrip(".")] = value
    return out


def sync(client, experiment_id, root):
    logged = 0
    for curves in sorted(root.glob("*/curves.json")):
        stage_dir = curves.parent
        try:
            history = json.loads(curves.read_text())
        except (json.JSONDecodeError, OSError):
            continue  # file mid-write; next poll picks it up
        run_id = stage_run(client, experiment_id, root, stage_dir)
        done = {m.step for m in client.get_metric_history(run_id, "tuning_rmse_db")}
        for row in history:
            if row["step"] in done:
                continue
            step, t = row["step"], row["tuning"]
            metrics = {"tuning_rmse_db": t["rmse_db"], "tuning_mae_db": t["mae_db"],
                       "tuning_within_0_5_db": t["within_0_5_db_fraction"],
                       "global_step": row.get("global_step", step)}
            for name in ("mean_train_cartesian_mse", "gradient_norm_mean", "gradient_norm_max",
                         "clipped_fraction", "lr_scale", "skipped_total"):
                if row.get(name) is not None:
                    metrics[name] = row[name]
            if "mean_train_cartesian_mse" in row:
                metrics["train_rmse_db_approx"] = row["mean_train_cartesian_mse"] ** 0.5 * DB
            if step and row.get("training_seconds"):
                metrics["seconds_per_update"] = row["training_seconds"] / step
            for group, lr in (row.get("lrs") or {}).items():
                metrics[f"lr_{group}"] = lr
            ts = int(time.time() * 1000)
            client.log_batch(run_id, metrics=[mlflow.entities.Metric(k, float(v), ts, step)
                                              for k, v in metrics.items()])
            logged += 1
        for name in ("result.json", "comparison.json"):
            path = stage_dir / name
            tag = f"logged_{name}"
            run = client.get_run(run_id)
            if path.exists() and tag not in run.data.tags:
                data = json.loads(path.read_text())
                for k, v in _flatten(data).items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        client.log_metric(run_id, f"{name[:-5]}.{k}"[:250], float(v))
                client.set_tag(run_id, tag, "1")
    return logged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output/polar-axial-finetune-20261130")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="polar-axial-finetune")
    parser.add_argument("--watch", type=float, default=0, help="poll interval seconds; 0 = once")
    args = parser.parse_args()
    root = Path(args.root)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(args.experiment)
    experiment_id = exp.experiment_id if exp else client.create_experiment(args.experiment)
    while True:
        print(f"{time.strftime('%H:%M:%S')} logged {sync(client, experiment_id, root)} rows", flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
