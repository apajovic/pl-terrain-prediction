import os
import sys
import unittest

import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src", "python"))

from config import Config
from data.dataloader import build_transform, get_tensor_sizes
from train import (
    TerrainRegressionLoss,
    build_scheduler,
    resume_training,
    save_training_checkpoint,
    train_one_epoch,
    validate,
)


class PhaseZeroTrainingInfrastructureTest(unittest.TestCase):
    def test_rectangular_polar_transform_and_cartesian_size(self):
        config = Config(
            data={
                "polar_height": 8,
                "polar_width": 12,
                "cartesian_height": 6,
                "cartesian_width": 10,
            }
        )
        transform = build_transform(config)
        tensor = transform(Image.new("L", (5, 7)))

        self.assertEqual(tensor.shape, (1, 8, 12))
        self.assertEqual(get_tensor_sizes(config), ((8, 12), (6, 10)))

    def test_cartesian_validation_is_batch_partition_invariant(self):
        outputs = torch.arange(60, dtype=torch.float32).reshape(4, 1, 3, 5) / 60
        criterion = TerrainRegressionLoss(
            polar_weight=0.0,
            cartesian_weight=1.0,
            cartesian_output_size=(6, 6),
        )
        with torch.no_grad():
            cartesian_targets = criterion.polar_to_cartesian(outputs).clone()
        cartesian_targets[0] += 1.0
        cartesian_targets[1] += 2.0
        cartesian_targets[2] += 3.0
        cartesian_targets[3] += 4.0
        masks = torch.ones_like(cartesian_targets)
        masks[0, :, :3] = 0
        masks[1, :, :4] = 0
        polar_targets = torch.zeros_like(outputs)
        dataset = TensorDataset(
            outputs, polar_targets, cartesian_targets, masks
        )

        loss_batch_1, _ = validate(
            torch.nn.Identity(),
            DataLoader(dataset, batch_size=1),
            criterion,
            torch.device("cpu"),
        )
        loss_batch_3, _ = validate(
            torch.nn.Identity(),
            DataLoader(dataset, batch_size=3),
            criterion,
            torch.device("cpu"),
        )

        self.assertAlmostEqual(loss_batch_1, loss_batch_3, places=7)

    def test_step_budget_components_and_checkpoint_resume(self):
        config = Config(
            training={
                "scheduler": "warmup_cosine",
                "scheduler_interval": "step",
                "warmup_steps": 1,
                "max_optimizer_steps": 3,
                "min_lr_ratio": 0.1,
            }
        )
        inputs = torch.arange(8, dtype=torch.float32).reshape(8, 1)
        targets = inputs * 0.5
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=1)
        model = torch.nn.Linear(1, 1)
        criterion = TerrainRegressionLoss(l1_weight=0.1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = build_scheduler(
            optimizer, config, num_epochs=5, total_optimizer_steps=3
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        result = train_one_epoch(
            model,
            loader,
            criterion,
            optimizer,
            torch.device("cpu"),
            scheduler=scheduler,
            step_scheduler=True,
            max_optimizer_step=3,
            return_details=True,
        )

        self.assertEqual(result["global_optimizer_step"], 3)
        self.assertTrue(result["stopped_at_step_budget"])
        self.assertIn("polar_mse", result["components"])
        self.assertIn("polar_l1", result["components"])

        checkpoint_path = os.path.join(
            os.path.dirname(__file__), "output", "phase0-smoke-checkpoint.pt"
        )
        try:
            save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch=0,
                best_val_loss=1.0,
                config=config,
                global_optimizer_step=3,
            )
            resumed_model = torch.nn.Linear(1, 1)
            resumed_optimizer = torch.optim.SGD(
                resumed_model.parameters(), lr=0.1
            )
            resumed_scheduler = build_scheduler(
                resumed_optimizer,
                config,
                num_epochs=5,
                total_optimizer_steps=3,
            )
            start_epoch, _, _, global_step = resume_training(
                checkpoint_path,
                None,
                resumed_model,
                resumed_optimizer,
                resumed_scheduler,
                torch.cuda.amp.GradScaler(enabled=False),
                torch.device("cpu"),
                return_global_step=True,
            )
            self.assertEqual(start_epoch, 1)
            self.assertEqual(global_step, 3)
            self.assertEqual(
                resumed_scheduler.state_dict(), scheduler.state_dict()
            )
        finally:
            if os.path.exists(checkpoint_path):
                os.remove(checkpoint_path)


if __name__ == "__main__":
    unittest.main()
