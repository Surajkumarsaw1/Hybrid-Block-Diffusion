import json
import os
import tempfile
import unittest

import torch

from Hybrid_Block_Diffusion_Optimized import get_or_create_tinystories_token_cache


class CountingTokenizer:
    def __init__(self, offset=2):
        self.offset = offset
        self.encode_calls = 0

    def get_bos_token_id(self):
        return 1

    def get_vocab_size(self):
        return 512

    def encode(self, text):
        self.encode_calls += 1
        return [self.offset + ord(char) % 500 for char in text[:8]]


class TinyStoriesTokenCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = self.temp_dir.name
        with open(
            os.path.join(self.cache_dir, "tinystories_2_v2.json"),
            "w",
            encoding="utf-8",
        ) as cache_file:
            json.dump(["A little story about Lily.", "Tom found a red ball."], cache_file)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_reuses_token_ids_without_reencoding_stories(self):
        tokenizer = CountingTokenizer()
        first_path, first = get_or_create_tinystories_token_cache(
            self.cache_dir, 2, tokenizer
        )
        calls_after_creation = tokenizer.encode_calls

        second_path, second = get_or_create_tinystories_token_cache(
            self.cache_dir, 2, tokenizer
        )

        self.assertEqual(first_path, second_path)
        self.assertEqual(tokenizer.encode_calls - calls_after_creation, 3)
        self.assertTrue(torch.equal(first["token_ids"], second["token_ids"]))
        self.assertEqual(first["offsets"].tolist(), second["offsets"].tolist())

    def test_tokenizer_change_uses_a_different_cache(self):
        first_path, first = get_or_create_tinystories_token_cache(
            self.cache_dir, 2, CountingTokenizer(offset=2)
        )
        second_path, second = get_or_create_tinystories_token_cache(
            self.cache_dir, 2, CountingTokenizer(offset=3)
        )

        self.assertNotEqual(first_path, second_path)
        self.assertFalse(torch.equal(first["token_ids"], second["token_ids"]))


if __name__ == "__main__":
    unittest.main()
