"""生成行为检查：使用 CPU 小模型，不依赖真实训练权重。"""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import (encode_prompt, generate_text, interactive_loop, load_model,
                      main, parse_args, sample_next_token, validate_sampling)
from model import GPT
from tokenizer import CharTokenizer


class RecordingGPT(GPT):
    def forward(self, inputs):
        self.seen.append(inputs.detach().clone())
        self.grad_modes.append(torch.is_grad_enabled())
        return super().forward(inputs)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.tokenizer = CharTokenizer("\nabc")
        self.config = dict(vocab_size=4, n_embd=8, num_heads=2, n_layer=1,
                           block_size=4, dropout=0.2)
        self.model = RecordingGPT(**self.config)
        self.model.seen = []
        self.model.grad_modes = []

    def generator(self, seed=42):
        return torch.Generator().manual_seed(seed)

    def test_growth_crop_and_weights_unchanged(self):
        before = {key: value.clone() for key, value in self.model.state_dict().items()}
        prompt = "abca" * 5
        continuation = generate_text(self.model, self.tokenizer, prompt, 8, 0.8, 20, self.generator())
        self.assertEqual(len(continuation), 8)
        self.assertEqual(len(self.model.seen), 8)
        self.assertTrue(all(inputs.shape == (1, 4) for inputs in self.model.seen))
        self.assertEqual(self.model.seen[0][0].tolist(), self.tokenizer.encode(prompt[-4:]))
        self.assertTrue(all(not mode for mode in self.model.grad_modes))
        self.assertFalse(self.model.training)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        self.model.seen.clear()
        self.assertEqual(len(generate_text(self.model, self.tokenizer, "", 3, generator=self.generator())), 3)
        self.assertEqual(self.model.seen[0][0].tolist(), self.tokenizer.encode("\n"))

    def test_sampling_reproducibility_and_greedy(self):
        first = generate_text(self.model, self.tokenizer, "ab", 8, 0.8, 0, self.generator())
        second = generate_text(self.model, self.tokenizer, "ab", 8, 0.8, 0, self.generator())
        self.assertEqual(first, second)
        logits = torch.tensor([[1.0, 4.0, -1.0, 0.0]])
        self.assertEqual(sample_next_token(logits, 0, 0).item(), 1)
        self.assertEqual(sample_next_token(logits, 0.8, 1, self.generator()).item(), 1)
        for seed in range(4):
            self.assertIn(sample_next_token(logits, 0.8, 2, self.generator(seed)).item(), (0, 1))
        generator = self.generator()
        before = generator.get_state().clone()
        sample_next_token(logits, 0, 20, generator)
        self.assertTrue(torch.equal(before, generator.get_state()))

    def test_invalid_parameters_and_unknown_characters(self):
        for values in ((0, 0.8, 20), (2, -1, 20), (2, float("nan"), 20),
                       (2, float("inf"), 20), (2, 0.8, -1), (2, 0.8, 2.5)):
            with self.assertRaises(ValueError):
                validate_sampling(*values)
        for bad in ("中", "a🙂"):
            with self.assertRaisesRegex(ValueError, "词表"):
                encode_prompt(self.tokenizer, bad)
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "非有限"):
                sample_next_token(torch.tensor([[value, 0.0]]))
        with self.assertRaisesRegex(ValueError, "非有限"):
            sample_next_token(torch.tensor([[4.0, 1.0]]), temperature=1e-320)
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (["--temperature", "-1"], ["--top-k", "-1"], ["--max-new-tokens", "0"]):
                with self.assertRaises(SystemExit):
                    parse_args(argv)

    def test_checkpoint_and_vocab_validation(self):
        with tempfile.TemporaryDirectory(prefix="tiny_gpt_generation_") as temporary:
            path = Path(temporary) / "model.pt"
            payload = dict(model_config=self.config, chars=self.tokenizer.chars,
                           model=self.model.state_dict(), step=7, val_loss=2.0)
            torch.save(payload, path)
            with patch("generate.PROJECT_DIR", Path(temporary)):
                restored, tokenizer, info = load_model("model.pt", "cpu")
            self.assertEqual(info["step"], 7)
            self.assertFalse(restored.training)
            self.assertEqual(tokenizer.chars, self.tokenizer.chars)
            self.model.eval()
            with torch.inference_mode():
                x = torch.tensor([[0, 1, 2]])
                torch.testing.assert_close(restored(x), self.model(x))
            with self.assertRaisesRegex(ValueError, "不存在"):
                load_model(path.with_name("missing.pt"), "cpu")
            for chars in (list(reversed(self.tokenizer.chars)), ["a"] * 4, ["a", "ab"], ["a", "b"]):
                payload["chars"] = chars
                torch.save(payload, path)
                with self.assertRaisesRegex(ValueError, "无法加载"):
                    load_model(path, "cpu")
            path.write_bytes(b"not a checkpoint")
            with self.assertRaisesRegex(ValueError, "无法加载"):
                load_model(path, "cpu")

    def test_interaction_retries_empty_and_exit_without_history(self):
        args = SimpleNamespace(max_new_tokens=2, temperature=0.8, top_k=0)
        generator = self.generator()
        prompts, states = [], []

        def record(model, tokenizer, prompt, *options):
            prompts.append(prompt)
            states.append(options[-1].get_state().clone())
            return generate_text(model, tokenizer, prompt, *options)

        stream = io.StringIO()
        with patch("builtins.input", side_effect=["中", "ab", "", "/quit"]):
            with contextlib.redirect_stdout(stream):
                interactive_loop(self.model, self.tokenizer, args, generator, record)
        self.assertEqual(prompts, ["中", "ab", ""])
        self.assertTrue(torch.equal(states[0], states[1]))  # 非法输入没有消耗采样随机数
        self.assertFalse(torch.equal(states[1], states[2]))  # 两轮之间未重置随机数
        self.assertEqual(stream.getvalue().count("续写："), 2)
        self.assertIn("词表", stream.getvalue())
        for event in ("/exit", EOFError(), KeyboardInterrupt()):
            with patch("builtins.input", side_effect=[event]):
                with contextlib.redirect_stdout(io.StringIO()):
                    interactive_loop(self.model, self.tokenizer, args, generator)

    def test_single_prompt_cli(self):
        output = io.StringIO()
        with patch("generate.load_model", return_value=(self.model, self.tokenizer,
                   {"path": "test.pt", "step": 1, "val_loss": 2.0})):
            with patch("builtins.input", side_effect=AssertionError("不应进入交互循环")):
                with contextlib.redirect_stdout(output):
                    status = main(["--device", "cpu", "--prompt", "ab", "--max-new-tokens", "2"])
        self.assertEqual(status, 0)
        self.assertIn("续写：", output.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
