"""Unit tests guarding negative-branch and contract invariants of SGLANG_OPT_DECODE_SHARDED_GREEDY."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sglang.srt.layers.logits_processor import LogitsProcessor, SHARDED_GREEDY_TOKENS
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _make_batch(
    *,
    mode=ForwardMode.DECODE,
    return_logprob=False,
    all_greedy=True,
    has_grammar=False,
    grammar_mask=None,
    has_watermark=False,
    has_custom_lp=False,
    has_penalties=False,
    has_logit_bias=False,
):
    facts = SimpleNamespace(
        all_greedy=all_greedy,
        seeded=False,
        has_grammar=has_grammar,
        has_watermark_candidates=has_watermark,
        has_additive_penalties=has_penalties,
        has_scaling_penalties=False,
        has_logit_bias=has_logit_bias,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
    )
    info = SimpleNamespace(
        facts=facts,
        grammar_mask=grammar_mask,
        has_custom_logit_processor=has_custom_lp,
    )
    return SimpleNamespace(
        forward_mode=mode,
        return_logprob=return_logprob,
        sampling_info=info,
    )


def _make_processor(enabled=True):
    proc = LogitsProcessor.__new__(LogitsProcessor)
    proc.sharded_decode_greedy = enabled
    return proc


class TestDecodeShardedGreedyGuard(unittest.TestCase):
    def test_positive_plain_decode_greedy(self):
        proc = _make_processor(enabled=True)
        batch = _make_batch()
        with patch("sglang.srt.layers.logits_processor.envs.SGLANG_SANITIZE_NAN_LOGITS.get", return_value=False):
            self.assertTrue(proc.decode_uses_sharded_greedy(batch))

    def test_negative_branches_fall_back_to_full_logits(self):
        proc = _make_processor(enabled=True)
        cases = [
            ("extend_mode", _make_batch(mode=ForwardMode.EXTEND)),
            ("target_verify", _make_batch(mode=ForwardMode.TARGET_VERIFY)),
            ("return_logprob", _make_batch(return_logprob=True)),
            ("non_greedy", _make_batch(all_greedy=False)),
            ("grammar_mask", _make_batch(grammar_mask=object())),
            ("custom_logit_processor", _make_batch(has_custom_lp=True)),
            ("penalties", _make_batch(has_penalties=True)),
            ("logit_bias", _make_batch(has_logit_bias=True)),
            ("watermark", _make_batch(has_watermark=True)),
        ]
        with patch("sglang.srt.layers.logits_processor.envs.SGLANG_SANITIZE_NAN_LOGITS.get", return_value=False):
            for name, batch in cases:
                with self.subTest(case=name):
                    self.assertFalse(proc.decode_uses_sharded_greedy(batch))

    def test_disabled_flag_and_nan_sanitize_reject(self):
        batch = _make_batch()
        self.assertFalse(_make_processor(enabled=False).decode_uses_sharded_greedy(batch))
        proc = _make_processor(enabled=True)
        with patch("sglang.srt.layers.logits_processor.envs.SGLANG_SANITIZE_NAN_LOGITS.get", return_value=True):
            self.assertFalse(proc.decode_uses_sharded_greedy(batch))
        self.assertEqual(SHARDED_GREEDY_TOKENS, "sharded_greedy_tokens")


if __name__ == "__main__":
    unittest.main()
