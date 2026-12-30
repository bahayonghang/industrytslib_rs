"""用实际训练中的请求确认 GIL、取消、截止和字节许可。"""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import industrytslib_rs as its
import numpy as np


def fit(x, token, *, copy=True):
    return its.Ridge.fit(x, x[:, -1:, :], columns=['value'], target_columns=['value'],
                         pred_len=1, mean=[0.0], scale=[1.0], fit_range=[0, len(x)],
                         alpha=0.25, token=token, copy=copy)


class RequestContext(unittest.TestCase):
    def test_cancel_and_deadline_are_distinct(self):
        cancelled = its.CancelToken()
        cancelled.cancel()
        cancelled.cancel()
        for token, kind, code in [(cancelled, its.CancelledError, 'cancelled'),
                                  (its.CancelToken(timeout_ms=0), its.TimeoutError, 'deadline_exceeded'),
                                  (its.CancelToken(memory_bytes=7), its.ResourceError, 'resource_exhausted')]:
            with self.subTest(code=code), self.assertRaises(kind) as err:
                fit(np.ones((4, 2, 1)), token)
            self.assertIsInstance(err.exception, its.IndustryTSError)
            self.assertEqual(err.exception.code, code)
            self.assertEqual(err.exception.origin, 'context')
            self.assertEqual(token.used_bytes, 0)
            self.assertEqual(token.active_calls, 0)

    def test_device_request_never_falls_back_to_cpu(self):
        with self.assertRaises(its.DeviceError) as err:
            its.CancelToken(device='cuda')
        self.assertEqual((err.exception.code, err.exception.field), ('unsupported_device', 'device'))

    def test_other_thread_cancels_during_native_fit(self):
        x = np.linspace(-1, 1, 65_536 * 32).reshape(-1, 32, 1)
        finished = threading.Event()
        observed = []

        import _thread

        def interrupt(action):
            while not finished.wait(0.0005):
                if token.active_calls:
                    observed.append(token.used_bytes)
                    action()
                    return

        for signal in (False, True):
            with self.subTest(keyboard_interrupt=signal):
                token = its.CancelToken(memory_bytes=256 << 20)
                finished.clear()
                observed.clear()
                action = _thread.interrupt_main if signal else token.cancel
                thread = threading.Thread(target=interrupt, args=(action,))
                thread.start()
                try:
                    with self.assertRaises(KeyboardInterrupt if signal else its.CancelledError):
                        fit(x, token)
                finally:
                    finished.set()
                    thread.join()
                self.assertGreaterEqual(observed[0], x.nbytes)
                self.assertGreater(token.compute_ns, 0)
                self.assertEqual(token.used_bytes, 0)
                self.assertEqual(token.active_calls, 0)
                with self.assertRaises(its.CancelledError):
                    fit(x[:2], token)

    def test_cancelling_one_of_two_overlapping_fits_leaves_the_other_usable(self):
        x = np.full((65_536, 32, 1), 7., dtype=np.float64)
        left, right = its.CancelToken(), its.CancelToken()
        start = threading.Barrier(2, timeout=10)
        finished = threading.Event()

        def train(token):
            start.wait()
            try:
                return fit(x, token)
            finally:
                finished.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            cancelled, surviving = [pool.submit(train, token) for token in (left, right)]
            while not finished.is_set():
                if left.active_calls and right.active_calls:
                    left.cancel()
                    break
                finished.wait(0.0005)
            else:
                self.fail("两个独立请求没有同时进入 Rust 计算")
            with self.assertRaises(its.CancelledError):
                cancelled.result()
            model = surviving.result()
            self.assertEqual((left.active_calls, right.active_calls, left.used_bytes), (0, 0, 0))
            np.testing.assert_allclose(model.predict(x[:2], columns=['value']), 7.)

    def test_dlinear_save_budgets_escaped_structure_before_publishing(self):
        weights = {}
        for projection in ("Seasonal", "Trend"):
            weights[f"Linear_{projection}.weight"] = np.ones((1, 1), np.float32)
            weights[f"Linear_{projection}.bias"] = np.zeros(1, np.float32)
        model = its.DLinear(seq_len=1, pred_len=1, moving_avg=1, individual=False,
                            channels=["\x01" * 4096 + "v"], weights=weights)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inference"
            token = its.CancelToken(memory_bytes=8192)
            with self.assertRaises(its.ResourceError):
                model.save_inference(path, token=token)
            self.assertEqual(token.used_bytes, 0)
            self.assertEqual(list(path.parent.iterdir()), [])
            model.save_inference(path)
            self.assertGreater((path / "structure.json").stat().st_size, 8192)

    def test_snapshot_accounts_for_layout_and_does_not_borrow_a_read_only_alias(self):
        token = its.CancelToken()
        x = np.arange(16, dtype=np.float64).reshape(8, 2, 1)
        alias = x.view()
        alias.flags.writeable = False
        with self.assertRaises(its.ConfigurationError) as err:
            fit(alias, token, copy=False)
        self.assertEqual(err.exception.code, 'copy_required')
        self.assertEqual(token.copies, {})
        model = fit(alias, token)
        windows = model.design(alias[::-1], columns=['value'])
        x.fill(0)
        self.assertEqual(windows[0].tolist(), [14., 15.])
        self.assertEqual(token.copies['numpy_readonly_alias']['bytes'], alias.nbytes)
        self.assertGreaterEqual(token.copies['numpy_strided']['bytes'], alias.nbytes)
        with self.assertRaises(ValueError):
            windows.setflags(write=True)
        retained = windows[1:3, 0]
        del windows, model
        token.cancel()
        self.assertEqual(retained.tolist(), [12., 10.])
        self.assertEqual(token.used_bytes, alias.nbytes)
        del retained
        self.assertEqual(token.used_bytes, 0)
