"""故事边界、紧凑存储、文件与下载行为检查。"""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset
from dataset import StoryDataset, parse_stories, prepare_datasets, load_text
from tokenizer import CharTokenizer


class StoryTests(unittest.TestCase):
    def test_windows_never_cross_stories(self):
        stories = ["a", "ABCDE", "x", "123456", "z"]
        tok = CharTokenizer("".join(stories))
        data = StoryDataset(stories, tok, 3)
        expected = [s[i:i + 4] for s in stories for i in range(max(len(s) - 3, 0))]
        self.assertEqual(len(data), 5)
        self.assertEqual(data.short_stories, 3)
        self.assertEqual(data.tokens.dtype, torch.int32)
        for i, fragment in enumerate(expected):
            x, y = data[i]
            self.assertEqual(x.dtype, torch.long)
            self.assertEqual(y.dtype, torch.long)
            self.assertEqual(tok.decode(x.tolist()), fragment[:-1])
            self.assertEqual(tok.decode(y.tolist()), fragment[1:])
            self.assertTrue(torch.equal(x[1:], y[:-1]))
        for index in (-1, len(data)):
            with self.assertRaises(IndexError):
                data[index]

    def test_parsing_errors_and_no_dedup(self):
        self.assertEqual(parse_stories('\nA B\nC\n<|endoftext|>\n'), ['A B\nC'])
        for text in ('', 'unfinished', 'abc<|endoftext|>unfinished', '<|endoftext|>'):
            with self.assertRaises(ValueError):
                parse_stories(text)
        tok, train, val = prepare_datasets('abcdef<|endoftext|>', 'abcdef<|endoftext|>', 3)
        self.assertEqual(train.story_count, 1)
        self.assertEqual(val.story_count, 1)
        self.assertNotIn('|', tok.chars)
        for length in (0, -1, True):
            with self.assertRaises(ValueError):
                StoryDataset(['abc'], tok, length)
        with self.assertRaisesRegex(ValueError, '数据过短'):
            StoryDataset(['abc'], tok, 3)

    def test_files_and_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'valid.txt'
            with self.assertRaises(FileNotFoundError):
                load_text(path)
            path.write_text('', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_text(path)
            path.unlink()
            source = (b'abc\n<|endoftext|>\n' * 60000)
            with patch.object(dataset, 'VAL_PATH', path), patch.object(
                    dataset, 'urlopen', return_value=io.BytesIO(source)) as network:
                dataset.ensure_default_validation()
                self.assertGreaterEqual(path.stat().st_size, 1_000_000)
                self.assertTrue(load_text(path).endswith('<|endoftext|>\n'))
                dataset.ensure_default_validation()
                self.assertEqual(network.call_count, 1)
            path.unlink()
            with patch.object(dataset, 'VAL_PATH', path), patch.object(
                    dataset, 'urlopen', side_effect=OSError('network failed')):
                with self.assertRaises(OSError):
                    dataset.ensure_default_validation()
                self.assertFalse(path.exists())
                self.assertFalse(path.with_suffix('.txt.part').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)
