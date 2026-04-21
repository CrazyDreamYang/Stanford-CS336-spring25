import json
from pathlib import Path

from cs336_scaling.data import create_dataset_splits
from cs336_scaling.training import TrainConfig, train_model


def test_train_model_smoke(tmp_path: Path):
    source = tmp_path / "train.txt"
    source.write_text("hello tiny stories\n" * 100, encoding="utf-8")
    train_path, val_path = create_dataset_splits(source, tmp_path / "prepared", max_tokens=512)

    output_path = tmp_path / "metrics.json"
    config = TrainConfig(
        train_data_path=str(train_path),
        val_data_path=str(val_path),
        context_length=8,
        d_model=32,
        num_layers=2,
        num_heads=4,
        d_ff=64,
        batch_size=1,
        max_steps=2,
        eval_interval=1,
        eval_batches=1,
        output_path=str(output_path),
    )
    metrics = train_model(config)

    assert metrics["num_params"] > 0
    assert metrics["final_train_loss"] > 0
    assert metrics["final_val_loss"] > 0
    assert output_path.exists()
    saved_metrics = json.loads(output_path.read_text(encoding="utf-8"))
    assert saved_metrics["num_params"] == metrics["num_params"]
