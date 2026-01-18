import json
import yaml
from pathlib import Path
from tensorboard.backend.event_processing import event_accumulator

LOG_ROOT = Path("results")
OUT_FILE = Path("tensorboard.json")

def is_run_dir(path: Path) -> bool:
    return any(p.name.startswith("events.out.tfevents") for p in path.iterdir())

def load_hparams(run_dir: Path):
    hparams_file = run_dir / "hparams.yaml"
    if not hparams_file.exists():
        return None

    with open(hparams_file, "r") as f:
        return yaml.safe_load(f)

def load_scalars(run_dir: Path):
    ea = event_accumulator.EventAccumulator(
        str(run_dir),
        size_guidance={event_accumulator.SCALARS: 0},
    )
    ea.Reload()

    scalars = {}
    for tag in ea.Tags().get("scalars", []):
        scalars[tag] = [
            {
                "step": e.step,
                "value": float(e.value),
            }
            for e in ea.Scalars(tag)
        ]
    return scalars

result = {}

for task_dir in LOG_ROOT.iterdir():
    if not task_dir.is_dir():
        continue

    task_name = task_dir.name
    result[task_name] = {}

    for model_dir in task_dir.iterdir():
        if not model_dir.is_dir():
            continue

        if not is_run_dir(model_dir):
            continue

        model_name = model_dir.name
        print(f"Exporting {task_name}/{model_name}")

        try:
            hparams = load_hparams(model_dir)
            scalars = load_scalars(model_dir)

            result[task_name][model_name] = {
                "hparams": hparams,
                "scalars": scalars,
            }
        except Exception as e:
            print(f"Skipping {task_name}/{model_name}: {e}")

with open(OUT_FILE, "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved: {OUT_FILE}")
