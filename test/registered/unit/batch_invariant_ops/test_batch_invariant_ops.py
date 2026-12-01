# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/test_batch_invariance.py
import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.environ import envs
from sglang.srt.layers import sampling_flashinfer_bi
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import InputLogprobProcessor
from sglang.srt.layers.sampler import Sampler
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Note: MI300 (gfx942) has 64KB shared memory limit but kernel needs 66KB
# MI35x (gfx950/CDNA4) may have different limits - testing on MI35x only
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-large")
register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)
# FlashInfer's batch-invariant kernels run on SM100-family parts only.
register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-b200")

device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")
torch.set_default_device(device_type)

# Just to get the logging out of the way
with set_batch_invariant_mode(True):
    pass


class TestBatchInvariantOps(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = True

    @classmethod
    def tearDownClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = False

    def _test_batch_invariance(self, M, K, N, dtype):
        """
        Test that matrix operations produce identical results for:
        - Method 1: Matrix-vector multiplication (batch size 1)
        - Method 2: Matrix-matrix multiplication, then slice (full batch)
        """
        a = torch.linspace(-100, 100, M * K, dtype=dtype).reshape(M, K)

        # Create non-contiguous tensor
        b = torch.linspace(-100, 100, K * N, dtype=dtype).reshape(N, K)
        b = b.transpose(0, 1)

        # Method 1: Matrix-vector multiplication (batch size 1)
        out1 = torch.mm(a[:1], b)

        # Method 2: Matrix-matrix multiplication, then slice (full batch)
        out2_pre = torch.mm(a, b)
        out2 = out2_pre[:1]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_multiple_iterations(self, iters, M, K, N, dtype):
        """Run multiple iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_batch_invariance(M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def _assert_batch_invariant_results(self, difflist, dtype, test_name):
        """
        Assert that in batch-invariant mode:
        1. All diffs must not be NaN
        2. All diffs must be exactly 0
        3. Max, min, and diff of diffs must all be 0
        """
        max_diff = max(difflist)
        min_diff = min(difflist)
        diff_range = max_diff - min_diff

        # Check for NaN values
        self.assertFalse(
            math.isnan(max_diff), f"{test_name}: max_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(min_diff), f"{test_name}: min_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(diff_range), f"{test_name}: diff_range is NaN for {dtype}"
        )

        # Check that all diffs are exactly 0
        self.assertEqual(
            max_diff,
            0.0,
            f"{test_name}: max_diff must be 0 in batch-invariant mode, got {max_diff} for {dtype}",
        )
        self.assertEqual(
            min_diff,
            0.0,
            f"{test_name}: min_diff must be 0 in batch-invariant mode, got {min_diff} for {dtype}",
        )
        self.assertEqual(
            diff_range,
            0.0,
            f"{test_name}: diff_range must be 0 in batch-invariant mode, got {diff_range} for {dtype}",
        )

    def test_deepgemm_random_bf16_batch_invariance(self):
        if not batch_invariant_ops.ENABLE_JIT_DEEPGEMM:
            self.skipTest("DeepGEMM is unavailable on this device")

        deep_gemm = batch_invariant_ops.deep_gemm
        get_deterministic = getattr(deep_gemm, "get_deterministic_algorithms", None)
        original_mode = get_deterministic() if get_deterministic else None
        modes = (False, True) if get_deterministic else (None,)
        generator = torch.Generator(device=device_type).manual_seed(42)
        a = torch.randn(257, 4096, dtype=torch.bfloat16, generator=generator)
        b = torch.randn(4096, 4096, dtype=torch.bfloat16, generator=generator).T
        try:
            for mode in modes:
                if mode is not None:
                    deep_gemm.use_deterministic_algorithms(mode)
                with self.subTest(deterministic=mode):
                    ref = batch_invariant_ops._matmul_persistent_deepgemm(
                        a[:1], b, out_dtype=torch.bfloat16
                    )
                    for batch_size in (16, 64, 257):
                        out = batch_invariant_ops._matmul_persistent_deepgemm(
                            a[:batch_size], b, out_dtype=torch.bfloat16
                        )
                        torch.testing.assert_close(out[:1], ref, rtol=0, atol=0)
                    if get_deterministic:
                        self.assertEqual(get_deterministic(), mode)
        finally:
            if original_mode is not None:
                deep_gemm.use_deterministic_algorithms(original_mode)

    def test_small_matrices(self):
        """Test batch invariance with small matrix sizes"""
        test_cases = [
            ("Small-1", 8, 64, 128),
            ("Small-2", 16, 128, 256),
            ("Small-3", 4, 32, 64),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_medium_matrices(self):
        """Test batch invariance with medium matrix sizes"""
        test_cases = [
            ("Medium-1", 32, 128, 1024),
            ("Medium-2", 64, 512, 2048),
            ("Medium-3", 24, 192, 768),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_large_matrices(self):
        """Test batch invariance with large matrix sizes"""
        test_cases = [
            ("Large-1", 128, 1024, 4096),
            ("Large-2", 256, 2048, 8192),
            ("Large-3", 96, 768, 3072),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def _test_bmm_batch_invariance(self, B, M, K, N, dtype):
        """
        Test that BMM operations produce identical results for:
        - Method 1: BMM with subset of batches
        - Method 2: BMM with all batches, then slice
        """
        a = torch.linspace(-100, 100, B * M * K, dtype=dtype).reshape(B, M, K)
        b = torch.linspace(-100, 100, B * K * N, dtype=dtype).reshape(B, K, N)

        # Method 1: BMM with subset (first 2 batches)
        subset_size = min(2, B)
        out1 = torch.bmm(a[:subset_size], b[:subset_size])

        # Method 2: BMM with all batches, then slice
        out2_pre = torch.bmm(a, b)
        out2 = out2_pre[:subset_size]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_bmm_multiple_iterations(self, iters, B, M, K, N, dtype):
        """Run multiple BMM iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_bmm_batch_invariance(B, M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def test_bmm_small_matrices(self):
        """Test BMM batch invariance with small matrix sizes"""
        test_cases = [
            ("BMM-Small-1", 4, 8, 64, 128),
            ("BMM-Small-2", 8, 16, 128, 256),
            ("BMM-Small-3", 6, 4, 32, 64),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_medium_matrices(self):
        """Test BMM batch invariance with medium matrix sizes"""
        test_cases = [
            ("BMM-Medium-1", 8, 32, 128, 1024),
            ("BMM-Medium-2", 16, 64, 512, 2048),
            ("BMM-Medium-3", 12, 24, 192, 768),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_large_matrices(self):
        """Test BMM batch invariance with large matrix sizes"""
        test_cases = [
            ("BMM-Large-1", 16, 128, 1024, 4096),
            ("BMM-Large-2", 32, 256, 2048, 8192),
            ("BMM-Large-3", 24, 96, 768, 3072),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)


class TestFlashInferBiSampling(CustomTestCase):
    """SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING: the deterministic
    mode's softmax, log-softmax and token log-probabilities on FlashInfer's
    batch-invariant kernels. FlashInfer is imported after the skip."""

    def _device(self) -> torch.device:
        device = torch.device(device_type, torch.accelerator.current_device_index())
        if not sampling_flashinfer_bi._flashinfer_bi_sampling_available(device):
            self.skipTest(
                "FlashInfer's batch-invariant sampling kernels are unavailable"
            )
        return device

    def _deterministic_mode(self, *, switch: bool) -> None:
        self.enterContext(
            get_context().override_server_args(enable_deterministic_inference=True)
        )
        self.enterContext(
            get_parallel().override(tp_group=SimpleNamespace(device_group=None))
        )
        self.enterContext(set_batch_invariant_mode(True))
        self.enterContext(
            envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING.override(switch)
        )

    @staticmethod
    def _logits(rows: int, vocab_size: int) -> torch.Tensor:
        generator = torch.Generator(device=device_type).manual_seed(0)
        return 4 * torch.randn(rows, vocab_size, generator=generator)

    @staticmethod
    def _decode(sampler, logits, *, greedy: bool, top_logprobs_num: int = 0):
        """One sampler step with return_logprob: (token ids, the output)."""
        rows = logits.shape[0]
        output = LogitsProcessorOutput(next_token_logits=logits.clone())
        sampling_info = SamplingBatchInfo(
            vocab_size=logits.shape[1],
            device=device_type,
            temperatures=torch.full((rows, 1), 1.0 if greedy else 0.7),
            sampling_seeds=None if greedy else torch.arange(rows),
            facts=SamplingFacts(
                all_greedy=greedy, any_greedy=greedy, seeded=not greedy
            ),
        )
        token_ids = sampler.forward(
            logits_output=output,
            sampling_info=sampling_info,
            return_logprob=True,
            top_logprobs_nums=[top_logprobs_num] * rows,
            token_ids_logprobs=[None] * rows,
            positions=torch.zeros(rows, dtype=torch.int64),
        )
        return token_ids, output

    @staticmethod
    def _prompt_logprobs(logits, token_ids, *, top_logprobs_num: int, chunk_size: int):
        """Input log-probs of ``token_ids`` (one sequence, every row) from a real
        InputLogprobProcessor whose lm_head output is ``logits``."""
        rows = logits.shape[0]
        processor = InputLogprobProcessor(vocab_size=logits.shape[1])
        processor.enable_logprobs_chunk = True
        processor.logprobs_chunk_size = chunk_size
        metadata = SimpleNamespace(
            sample_indices_cpu=[rows - 1],
            input_logprob_indices_cpu=list(range(rows)),
            extend_return_top_logprob=top_logprobs_num > 0,
            extend_token_ids_logprob=False,
            top_logprobs_nums=[top_logprobs_num],
            input_candidate_selectors=None,
            extend_logprob_pruned_lens_cpu=[rows],
            extend_input_logprob_token_ids_gpu=token_ids,
            token_ids_logprobs=[None],
        )
        result, _ = processor.forward(
            pruned_states=logits,
            sample_indices=torch.tensor([rows - 1]),
            input_logprob_indices=torch.arange(rows),
            token_to_seq_idx=[0] * rows,
            lm_head=None,
            get_logits_fn=lambda states, lm_head, logits_metadata, **kwargs: states,
            logits_metadata=metadata,
        )
        return result.token_logprobs

    def test_flashinfer_bi_sampling_overrides_bitwise(self):
        """With the switch on, torch.log_softmax under the mode is FlashInfer's
        batch-invariant row with aten's output dtypes, a row alone equals the
        row in a batch, and autograd keeps the stock backward."""
        self._device()
        from flashinfer.sampling import log_softmax

        self._deterministic_mode(switch=True)
        for vocab_size in (49155, 32768):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(vocab_size=vocab_size, dtype=dtype):
                    logits = self._logits(257, vocab_size).to(dtype)
                    row = torch.log_softmax(logits, dim=-1)
                    fp32_row = log_softmax(logits, batch_invariant=True)
                    self.assertEqual(row.dtype, dtype)
                    # A 16-bit row is the float32 row rounded once.
                    self.assertTrue(torch.equal(row, fp32_row.to(dtype)))
                    self.assertTrue(
                        torch.equal(
                            torch.log_softmax(logits, dim=-1, dtype=torch.float32),
                            fp32_row,
                        )
                    )
                    self.assertTrue(
                        torch.equal(torch.log_softmax(logits[:1], dim=-1), row[:1])
                    )
                    self.assertTrue(
                        torch.equal(
                            torch.log_softmax(logits.view(1, 257, -1), dim=-1)[0], row
                        )
                    )
        logits = self._logits(3, 32768).requires_grad_()
        row = torch.log_softmax(logits, dim=-1)
        grad_output = torch.randn_like(row)
        row.backward(grad_output)
        expected = torch._log_softmax_backward_data(
            grad_output, row.detach(), -1, logits.dtype
        )
        self.assertTrue(torch.equal(logits.grad, expected))

    def test_flashinfer_bi_sampling_logprobs_one_kernel_family(self):
        """With the switch on, every returned log-prob is the log-softmax row at
        its id, bit for bit: prompt tokens with and without the row (chunked or
        not), and a decode step's token with and without top log-probs."""
        self._device()
        self._deterministic_mode(switch=True)
        for vocab_size in (49155, 32768):
            with self.subTest(vocab_size=vocab_size):
                logits = self._logits(67, vocab_size)
                logits[3, 5:] = float("-inf")
                token_ids = logits.argmax(dim=-1)
                token_ids[3] = 7
                row_values = torch.log_softmax(logits, dim=-1).gather(
                    1, token_ids[:, None]
                )[:, 0]
                for top_logprobs_num in (0, 2):
                    for chunk_size in (16, 2048):
                        prompt = self._prompt_logprobs(
                            logits,
                            token_ids,
                            top_logprobs_num=top_logprobs_num,
                            chunk_size=chunk_size,
                        )
                        self.assertTrue(torch.equal(prompt, row_values))
                    sampler = Sampler()
                    decode_ids, output = self._decode(
                        sampler, logits, greedy=True, top_logprobs_num=top_logprobs_num
                    )
                    greedy_values = torch.log_softmax(logits, dim=-1).gather(
                        1, decode_ids.long()[:, None]
                    )[:, 0]
                    self.assertTrue(
                        torch.equal(
                            output.next_token_logprobs,
                            greedy_values.clamp(min=torch.finfo(torch.float32).min),
                        )
                    )
                sampled_ids, output = self._decode(sampler, logits, greedy=False)
                scaled = logits / torch.full((67, 1), 0.7)
                sampled_values = torch.log_softmax(scaled, dim=-1).gather(
                    1, sampled_ids.long()[:, None]
                )[:, 0]
                self.assertTrue(
                    torch.equal(
                        output.next_token_logprobs,
                        sampled_values.clamp(min=torch.finfo(torch.float32).min),
                    )
                )

    def test_flashinfer_bi_sampling_softmax_batch_invariant(self):
        """With the switch on, the probabilities the deterministic sampler draws
        from are FlashInfer's batch-invariant softmax: a row alone has the bits it
        has in a batch, also when the vocabulary size is not a multiple of 4."""
        self._device()
        from flashinfer.sampling import softmax

        self._deterministic_mode(switch=True)
        sampler = Sampler()
        logits = self._logits(65, 49155)
        scaled = logits / torch.full((65, 1), 0.7)
        # The standard path leaves the probabilities in the logits tensor.
        probs = self._decode(sampler, logits, greedy=False)[1].next_token_logits
        self.assertTrue(torch.equal(probs, softmax(scaled, batch_invariant=True)))
        for row in (0, 1, 2, 3, 64):
            lone = self._decode(sampler, logits[row : row + 1], greedy=False)[1]
            self.assertTrue(torch.equal(lone.next_token_logits[0], probs[row]))
        with self.subTest(case="a buffer FlashInfer does not write in place"):
            wide = self._logits(65, 49160)
            view = wide[1:, :49155]
            expected = softmax(view, batch_invariant=True)
            sampling_flashinfer_bi.softmax_(view)
            self.assertTrue(torch.equal(view, expected))

    def test_flashinfer_bi_sampling_switch_off_keeps_todays_kernels(self):
        """With the switch off (the default) the mode runs the kernels it ran
        before, with their bits, and launches no FlashInfer row kernel."""
        self._device()
        from flashinfer.batch_invariant.sampling.kernel import _compile_bucket

        self.assertFalse(envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING.get())
        self._deterministic_mode(switch=False)
        calls = _compile_bucket.cache_info()
        logits = self._logits(33, 49155)
        triton_row = batch_invariant_ops.log_softmax(logits)
        self.assertTrue(torch.equal(torch.log_softmax(logits, dim=-1), triton_row))
        token_ids = logits.argmax(dim=-1)
        row_values = triton_row.gather(1, token_ids[:, None])[:, 0]
        prompt = self._prompt_logprobs(
            logits, token_ids, top_logprobs_num=0, chunk_size=2048
        )
        self.assertTrue(torch.equal(prompt, row_values))
        sampler = Sampler()
        decode_ids, output = self._decode(sampler, logits, greedy=True)
        self.assertTrue(torch.equal(decode_ids.long(), token_ids))
        self.assertTrue(torch.equal(output.next_token_logprobs, row_values))
        output = self._decode(sampler, logits, greedy=False)[1]
        scaled = logits / torch.full((33, 1), 0.7)
        self.assertTrue(
            torch.equal(output.next_token_logits, torch.softmax(scaled, dim=-1))
        )
        sampler.warmup(vocab_size=49155, device=device_type)
        self.assertEqual(_compile_bucket.cache_info(), calls)

    def test_flashinfer_bi_sampling_raises_where_unavailable(self):
        """The switch set where the kernels cannot run raises rather than keeping
        the mode's own kernels; an input FlashInfer refuses raises its error."""
        cpu = torch.device("cpu")
        self.assertFalse(sampling_flashinfer_bi.use_flashinfer_bi_sampling(cpu))
        with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_SAMPLING.override(True):
            with self.assertRaises(RuntimeError):
                sampling_flashinfer_bi.use_flashinfer_bi_sampling(cpu)
            with self.assertRaises(RuntimeError):
                sampling_flashinfer_bi.warmup(
                    vocab_size=64, device=cpu, half_dtype_rows=False
                )
        self._device()
        from flashinfer.batch_invariant import BatchInvariantUnsupportedError

        self._deterministic_mode(switch=True)
        with self.assertRaises(BatchInvariantUnsupportedError):
            torch.log_softmax(torch.zeros(2, (1 << 21) + 1), dim=-1)

    def test_flashinfer_bi_sampling_warmup_covers_runtime(self):
        """After the sampler's warm-up no row count compiles a kernel at serving
        time, for any of the entries the switch routes to FlashInfer."""
        device = self._device()
        from flashinfer.batch_invariant.sampling.kernel import _compile_bucket

        self._deterministic_mode(switch=True)
        vocab_size = 32003
        Sampler().warmup(vocab_size=vocab_size, device=str(device))
        sampling_flashinfer_bi.warmup(
            vocab_size=vocab_size, device=device, half_dtype_rows=True
        )
        misses = _compile_bucket.cache_info().misses
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        for rows in (*range(1, sm_count + 3), 1024, 2049):
            logits = torch.zeros(rows, vocab_size)
            torch.log_softmax(logits, dim=-1)
            torch.log_softmax(logits.bfloat16(), dim=-1)
            sampling_flashinfer_bi.token_logprobs(
                logits=logits, token_ids=torch.zeros(rows, dtype=torch.int64)
            )
            sampling_flashinfer_bi.softmax_(logits)
        self.assertEqual(_compile_bucket.cache_info().misses, misses)


if __name__ == "__main__":
    unittest.main()
