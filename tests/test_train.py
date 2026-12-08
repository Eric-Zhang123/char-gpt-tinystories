"""训练行为检查：在项目外任意目录也可直接运行本文件。"""

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import load_text, prepare_datasets
from model import GPT
from train import (create_output_dir, evaluate, make_loaders, parse_args,
                   run_training, train_step, validation_indices)


class TrainingTests(unittest.TestCase):
    def test_round_two_defaults(self):
        args = parse_args([])
        self.assertEqual((args.n_layer, args.n_embd, args.num_heads), (6, 384, 6))
        self.assertEqual((args.sequence_length, args.batch_size, args.max_steps), (512, 16, 30000))
        self.assertEqual((args.eval_interval, args.log_interval), (500, 20))
        self.assertEqual(args.batch_size * args.eval_batches, 640)

    def test_512_context_backward_and_causality(self):
        torch.manual_seed(42)
        # CPU 用小宽度验证完整 512 长度；完整 6x384 配置另在 GPU 检查。
        model = GPT(11, n_embd=24, num_heads=6, n_layer=2, block_size=512, dropout=0.1)
        ids = torch.randint(11, (1, 512))
        targets = torch.randint(11, (1, 512))
        logits = model(ids)
        self.assertEqual(logits.shape, (1, 512, 11))
        F.cross_entropy(logits.reshape(-1, 11), targets.reshape(-1)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        model.eval()
        changed = ids.clone()
        changed[:, 256:] = (changed[:, 256:] + 1) % 11
        with torch.no_grad():
            torch.testing.assert_close(model(ids)[:, :256], model(changed)[:, :256], rtol=0, atol=0)

    def setUp(self):
        torch.manual_seed(42)

    def small_model(self):
        return GPT(11, n_embd=16, num_heads=4, n_layer=1, block_size=8, dropout=0.2)

    def batch(self):
        return torch.randint(11, (3, 8)), torch.randint(11, (3, 8))

    def test_cpu_update_and_nonfinite_stop(self):
        model = self.small_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        before = model.lm_head.weight.detach().clone()
        loss, norm = train_step(model, optimizer, self.batch(), "cpu")
        self.assertTrue(torch.isfinite(torch.tensor([loss, norm])).all())
        self.assertFalse(torch.equal(before, model.lm_head.weight))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        snapshot = {key: tensor.clone() for key, tensor in model.state_dict().items()}
        # 注入坏梯度，验证 optimizer.step 不会执行，而不是只观察异常消息。
        handle = model.lm_head.weight.register_hook(lambda grad: grad * float("nan"))
        try:
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                with self.assertRaises(RuntimeError):
                    train_step(model, optimizer, self.batch(), "cpu")
                step.assert_not_called()
        finally:
            handle.remove()
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(snapshot[key], tensor))
        with patch.object(model, "forward", return_value=torch.full((3, 8, 11), float("nan"))):
            with patch.object(optimizer, "step", wraps=optimizer.step) as step:
                with self.assertRaises(FloatingPointError):
                    train_step(model, optimizer, self.batch(), "cpu")
                step.assert_not_called()

    def test_evaluation_is_pure_weighted_and_restores_mode(self):
        model = self.small_model()
        x, y = self.batch()
        loader = DataLoader(TensorDataset(x, y), batch_size=2,
                            generator=torch.Generator().manual_seed(42))
        model.eval()
        with torch.no_grad():
            expected = F.cross_entropy(model(x).reshape(-1, 11), y.reshape(-1)).item()
        snapshot = {key: value.clone() for key, value in model.state_dict().items()}
        for training in (True, False):
            model.train(training)
            before_rng = torch.get_rng_state().clone()
            actual = evaluate(model, loader, "cpu")
            self.assertAlmostEqual(actual, expected, places=5)
            self.assertEqual(model.training, training)
            self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            with self.assertRaises(ValueError):
                evaluate(model, [], "cpu")
            self.assertEqual(model.training, training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, snapshot[key]))

    def test_sampling_and_split(self):
        train_text = "abcdefghijk" * 100
        val_text = "kjihgfedcba" * 10
        tok, train, val = prepare_datasets(train_text + "<|endoftext|>",
                                          val_text + "<|endoftext|>", 8)
        self.assertEqual(train.tokens.tolist(), tok.encode(train_text))
        self.assertEqual(val.tokens.tolist(), tok.encode(val_text))
        args = parse_args(["--max-steps", "3", "--batch-size", "2", "--eval-batches", "2"])
        train_a, val_a, indices = make_loaders(train, val, args)
        train_b, val_b, indices_b = make_loaders(train, val, args)
        self.assertTrue(train_a.sampler.replacement)
        self.assertEqual(len(train_a), 3)
        self.assertEqual(list(train_a.sampler), list(train_b.sampler))
        self.assertEqual(indices, indices_b)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], len(val) - 1)
        self.assertEqual(len(set(indices)), len(indices))
        self.assertEqual(validation_indices(3, 32, 20), [0, 1, 2])
        self.assertEqual(validation_indices(1, 32, 20), [0])
        for a, b in zip(val_a, val_b):
            self.assertTrue(torch.equal(a[0], b[0]))

    def test_min_learning_rate_validation(self):
        for value in ("-1", "nan", "inf", "0.001"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(["--min-learning-rate", value])
        self.assertEqual(parse_args(["--min-learning-rate", "0"]).min_learning_rate, 0)
        self.assertEqual(parse_args(["--min-learning-rate", "0.0003"]).min_learning_rate, 3e-4)

    def test_cpu_run_checkpoint_reload_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory(prefix="tiny_gpt_test_") as temporary:
            output = Path(temporary) / "run"
            train_path, val_path = Path(temporary) / "train.txt", Path(temporary) / "val.txt"
            train_path.write_text("abcdefghijk" * 50 + "<|endoftext|>", encoding="utf-8")
            val_path.write_text("kjihgfedcba" * 20 + "<|endoftext|>", encoding="utf-8")
            args = parse_args([
                "--device", "cpu", "--max-steps", "2", "--batch-size", "2",
                "--sequence-length", "8", "--n-embd", "16", "--n-layer", "1", "--num-heads", "4",
                "--eval-interval", "1", "--eval-batches", "1",
                "--output-dir", str(output),
                "--data-path", str(train_path), "--val-data-path", str(val_path),
            ])
            with contextlib.redirect_stdout(io.StringIO()):
                run_training(args)
            for name in ("config.json", "metrics.csv", "loss.png", "best.pt", "last.pt"):
                self.assertGreater((output / name).stat().st_size, 0)
            with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["step"]) for row in rows], [0, 1, 2])
            # 两步训练实际依次用初始值和余弦中点；验证不能额外推进调度。
            expected_lrs = [args.learning_rate, args.learning_rate,
                            (args.learning_rate + args.min_learning_rate) / 2]
            for row, expected_lr in zip(rows, expected_lrs):
                self.assertAlmostEqual(float(row["learning_rate"]), expected_lr, places=12)
            config = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["scheduler_config"], {
                "name": "CosineAnnealingLR", "T_max": 2,
                "eta_min": args.min_learning_rate, "warmup_steps": 0,
            })
            self.assertEqual(config["data_sha256"], hashlib.sha256(train_path.read_bytes()).hexdigest())
            self.assertEqual(config["data_info"]["val_data_sha256"],
                             hashlib.sha256(val_path.read_bytes()).hexdigest())
            self.assertNotIn("split_ratio", config)
            best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
            restored = GPT(**best["model_config"])
            restored.load_state_dict(best["model"])
            _, _, val = prepare_datasets(load_text(train_path), load_text(val_path), 8)
            _, loader, indices = make_loaders(val, val, args)
            self.assertEqual(indices, best["validation_indices"])
            self.assertAlmostEqual(evaluate(restored, loader, "cpu"), best["val_loss"], places=5)
            last = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(last["step"], 2)
            self.assertEqual(last["data_info"], config["data_info"])
            self.assertTrue(last["optimizer"]["state"])
            self.assertEqual(last["scheduler"]["last_epoch"], 2)
            self.assertAlmostEqual(last["optimizer"]["param_groups"][0]["lr"],
                                   args.min_learning_rate, places=12)
            self.assertAlmostEqual(last["scheduler"]["_last_lr"][0],
                                   args.min_learning_rate, places=12)
            self.assertEqual(best["scheduler"]["last_epoch"], best["step"])
            # 重建调度器，确认 checkpoint 中的优化器和调度器状态一致。
            optimizer = torch.optim.AdamW(restored.parameters(), lr=args.learning_rate)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.max_steps, eta_min=args.min_learning_rate)
            optimizer.load_state_dict(last["optimizer"])
            scheduler.load_state_dict(last["scheduler"])
            self.assertEqual(scheduler.get_last_lr(), [optimizer.param_groups[0]["lr"]])
            self.assertEqual(scheduler.last_epoch, last["step"])
            checksum = hashlib.sha256((output / "best.pt").read_bytes()).hexdigest()
            with self.assertRaises(FileExistsError):
                create_output_dir(output)
            self.assertEqual(checksum, hashlib.sha256((output / "best.pt").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main(verbosity=2)
