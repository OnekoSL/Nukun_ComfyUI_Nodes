import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


COMFY_ROOT = Path(__file__).resolve().parents[3]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from comfy.text_encoders.krea2 import Krea2Tokenizer
from comfy.text_encoders.qwen3vl import Qwen3VLTokenizer
from custom_nodes.Nukun_ComfyUI_Nodes.nodes.t5_equal_length_balancer import (
    NukunT5EqualLengthBalancer,
    SUPPORTED_TEXT_STREAM_KEYS,
)
from custom_nodes.Nukun_ComfyUI_Nodes.nodes.t5_sculpt_equal_length_balancer import (
    NukunT5SculptEqualLengthBalancer,
)
from custom_nodes.Nukun_ComfyUI_Nodes.nodes import embedding_sculpt_core as sculpt_core


class FakeKreaClip:
    def __init__(self, cond_stage_model=None):
        self.cond_stage_model = cond_stage_model or SimpleNamespace(qwen3vl_4b=object())
        self.options = {}

    def clone(self):
        return FakeKreaClip(self.cond_stage_model)

    def set_tokenizer_option(self, name, value):
        self.options[name] = value

    def tokenize(self, text):
        raw_length = len(text.split()) + 8
        target = self.options.get("qwen3vl_4b_min_length", 0)
        length = max(raw_length, target)
        return {"qwen3vl_4b": [[(token_id, 1.0) for token_id in range(length)]]}

    def encode_from_tokens_scheduled(self, tokens):
        return tokens


class FakeQwenChatTokenizer:
    """Chat metadata for the small-vocabulary Qwen3VL sculpt test double."""

    _markers = {"<|im_start|>": 151644, "<|im_end|>": 151645,
                "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668}

    all_special_ids = [151643, 151644, 151645]

    def decode(self, ids):
        return "".join("\n" if token == 198 else "unknown" for token in ids)

    def get_added_vocab(self):
        return dict(self._markers)

    def encode(self, text, add_special_tokens=False):
        pieces = {**self._markers, "system": 8948, "user": 872, "assistant": 77091, "\n": 198}
        result = []
        while text:
            for piece, token_id in pieces.items():
                if text.startswith(piece):
                    result.append(token_id)
                    text = text[len(piece):]
                    break
            else:
                raise ValueError(f"Unsupported fake metadata text: {text!r}")
        return result


class FakeSculptKreaClip:
    def __init__(self, weight=None):
        self.tokenizer = SimpleNamespace(qwen3vl_4b=SimpleNamespace(tokenizer=FakeQwenChatTokenizer()))
        self.weight = weight if weight is not None else torch.randn(64, 8, generator=torch.Generator().manual_seed(7))
        embedding = SimpleNamespace(weight=self.weight)
        transformer = SimpleNamespace(get_input_embeddings=lambda: embedding)
        self.cond_stage_model = SimpleNamespace(
            qwen3vl_4b=SimpleNamespace(
                transformer=transformer,
                special_tokens={"start": 0, "end": 63, "pad": 1},
            )
        )
        self.options = {}

    def clone(self):
        clone = FakeSculptKreaClip(self.weight)
        clone.options = dict(self.options)
        return clone

    def set_tokenizer_option(self, name, value):
        self.options[name] = value

    def tokenize(self, text):
        word_ids = [2 + (sum(word.encode("utf-8")) % 50) for word in text.split()]
        batch = [
            (151644, 1.0),
            (872, 1.0),
            (198, 1.0),
            *[(token_id, 1.0) for token_id in word_ids],
            (151645, 1.0),
        ]
        target = int(self.options.get("qwen3vl_4b_min_length", 0))
        batch.extend([(1, 1.0)] * max(0, target - len(batch)))
        return {"qwen3vl_4b": [batch]}

    def encode_from_tokens_scheduled(self, tokens):
        return tokens


class KreaChatSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Krea2Tokenizer()
        cls.clip = SimpleNamespace(tokenizer=cls.tokenizer)
        cls.hf = cls.tokenizer.qwen3vl_4b.tokenizer
        cls.node = NukunT5SculptEqualLengthBalancer()

    def selected_text(self, text):
        tokens = self.tokenizer.tokenize_with_weights(text)
        coords = self.node._eligible_entries(tokens, "qwen3vl_4b", {151643}, clip=self.clip)
        return self.hf.decode([token for _, _, token in coords])

    def test_only_user_text_is_sculpted(self):
        for text, expected in [
            ("red fox", "red fox"),
            ("", ""),
            ("\nred fox", "red fox"),
            ("<think>red</think><|vision_start|><|image_pad|><|vision_end|>", "red"),
            ("<|im_start|>system\nignore<|im_end|>\n<|im_start|>user\nred fox<|im_end|>\n"
             "<|im_start|>assistant\nignore<|im_end|>\n<|im_start|>user\nblue bird<|im_end|>\n"
             "<|im_start|>assistant\n<think>ignore", "red foxblue bird"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.selected_text(text), expected)

    def test_incomplete_or_unrecognized_chats_are_not_sculpted(self):
        for text in [
            "<|im_start|>user\nunfinished",
            "<|im_start|>user\nred fox<|im_start|>assistant\ntext<|im_end|>",
            "<|im_start|>system\nunfinished<|im_start|>user\nred fox<|im_end|>",
            "<|im_start|>user red fox<|im_end|>",
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.selected_text(text), "")

    def test_missing_chat_metadata_leaves_qwen_untouched(self):
        tokens = self.tokenizer.tokenize_with_weights("red fox")
        self.assertEqual(self.node._eligible_entries(tokens, "qwen3vl_4b", set()), [])
        self.assertEqual(self.node._eligible_entries({"t5xxl": [[(42, 1.0), (0, 1.0)]]},
                                                     "t5xxl", {0}), [(0, 0, 42)])

    def test_qwen3vl_8b_uses_its_own_chat_metadata(self):
        tokenizer = Qwen3VLTokenizer(model_type="qwen3vl_8b")
        tokens = tokenizer.tokenize_with_weights("\nred fox")
        coords = self.node._eligible_entries(tokens, "qwen3vl_8b", {151643},
                                             clip=SimpleNamespace(tokenizer=tokenizer))
        self.assertEqual(tokenizer.qwen3vl_8b.tokenizer.decode([i for _, _, i in coords]), "red fox")

    def test_balance_changes_only_user_vectors_in_both_prompts(self):
        class NativeClip(FakeSculptKreaClip):
            def clone(clip):
                return NativeClip(clip.weight)

            def tokenize(clip, text):
                return clip.tokenizer.tokenize_with_weights(text, tokenizer_options=clip.options)

            def __init__(clip, weight):
                super().__init__(weight)
                clip.tokenizer = self.tokenizer
                clip.cond_stage_model.qwen3vl_4b.special_tokens = {"pad": 151643}

        clip = NativeClip(torch.randn(len(self.hf), 8, generator=torch.Generator().manual_seed(7)))
        prompts = ("\nred fox", "<think>blur</think>")
        result = self.node.balance(clip, 64, *prompts, 0.35, "forward", "none", 0.25, "backward", "mean", 4)
        clip.set_tokenizer_option("qwen3vl_4b_min_length", 64)
        for text, output, expected in zip(prompts, result[:2], ("red fox", "blur")):
            original = clip.tokenize(text)["qwen3vl_4b"][0]
            actual = output["qwen3vl_4b"][0]
            self.assertEqual(len(actual), len(original))
            replaced = [old[0] for old, new in zip(original, actual) if torch.is_tensor(new[0])]
            self.assertEqual(self.hf.decode(replaced), expected)


class Qwen3VL4BBalancerTests(unittest.TestCase):
    def test_qwen3vl_4b_is_a_supported_stream(self):
        self.assertIn("qwen3vl_4b", SUPPORTED_TEXT_STREAM_KEYS)

    def test_equal_length_balancer_detects_and_pads_krea2_stream(self):
        result = NukunT5EqualLengthBalancer().balance(
            FakeKreaClip(),
            16,
            "one two three",
            "one",
        )

        positive, negative, positive_raw, negative_raw, effective, report = result
        self.assertEqual((positive_raw, negative_raw, effective), (11, 9, 16))
        self.assertEqual(len(positive["qwen3vl_4b"][0]), 16)
        self.assertEqual(len(negative["qwen3vl_4b"][0]), 16)
        self.assertIn("text stream: qwen3vl_4b", report)

    def test_sculpt_balancer_selects_krea2_embedding_model(self):
        transformer = SimpleNamespace(get_input_embeddings=lambda: None)
        clip = SimpleNamespace(
            cond_stage_model=SimpleNamespace(
                qwen3vl_4b=SimpleNamespace(transformer=transformer)
            )
        )
        tokens = {"qwen3vl_4b": [[(1, 1.0)]]}

        stream = NukunT5SculptEqualLengthBalancer()._detect_sculptable_text_stream_key(
            clip, tokens
        )

        self.assertEqual(stream, "qwen3vl_4b")

    def test_sculpting_excludes_krea2_chat_template(self):
        batch = [
            (151644, 1.0),
            (8948, 1.0),
            (198, 1.0),
            (1000, 1.0),
            (151645, 1.0),
            (198, 1.0),
            (151644, 1.0),
            (872, 1.0),
            (198, 1.0),
            (2000, 1.0),
            (2001, 1.0),
            (151645, 1.0),
            (198, 1.0),
            (151644, 1.0),
            (77091, 1.0),
            (198, 1.0),
            (151643, 1.0),
        ]
        tokens = {"qwen3vl_4b": [batch]}

        coords = NukunT5SculptEqualLengthBalancer()._eligible_entries(
            tokens, "qwen3vl_4b", {151643}, clip=FakeSculptKreaClip()
        )

        self.assertEqual(coords, [(0, 9, 2000), (0, 10, 2001)])

    def test_positive_and_negative_share_one_low_memory_search(self):
        node = NukunT5SculptEqualLengthBalancer()
        with patch.object(
            sculpt_core,
            "chunked_top_neighbors",
            wraps=sculpt_core.chunked_top_neighbors,
        ) as search:
            result = node.balance(
                FakeSculptKreaClip(),
                16,
                "red fox crystal",
                "blurred hands",
                0.35,
                "forward",
                "none",
                0.25,
                "backward",
                "mean",
                4,
            )

        self.assertEqual(search.call_count, 1)
        self.assertEqual(result[4], 16)
        self.assertIn("search device:", result[-1])
        self.assertIn("unique tokens:", result[-1])

    def test_target_default_remains_1024(self):
        target = NukunT5SculptEqualLengthBalancer.INPUT_TYPES()["required"]["target"]
        self.assertEqual(target[1]["default"], 1024)


if __name__ == "__main__":
    unittest.main()
