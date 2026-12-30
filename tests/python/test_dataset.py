"""从已安装的 wheel 验收同一批监督窗口及其缓冲区寿命。"""

import gc
import unittest

import industrytslib_rs as its
import numpy as np
import polars as pl
import pyarrow as pa

PLAN = {
    "features": ["b", "a"],
    "targets": ["y"],
    "history": 2,
    "horizon": 2,
    "train_end": 5000,
    "validation_end": 8000,
    "step_ms": 1000,
}
COLUMNS = ["a", "b", "y"]


def sample():
    values = np.arange(33, dtype=np.float64).reshape(11, 3)
    return {
        "values": values,
        "time": np.arange(11, dtype=np.int64) * 1000,
        "columns": COLUMNS,
        "valid": np.ones_like(values, dtype=np.bool_),
    }


def chunked(unit="us", ticks=None):
    # 各列切在不同位置。首段和后续段都持有偏移，空位落在两个不同的位图字节里。
    def split(array, size):
        return pa.chunked_array([array.slice(1, size), array.slice(1 + size)])

    row = range(-1, 11)
    if ticks is None:
        ticks = [i * {"s": 1, "ms": 1000, "us": 10**6, "ns": 10**9}[unit] for i in row]
    return pa.table(
        {
            "time": split(pa.array(ticks, type=pa.timestamp(unit, tz="UTC")), 3),
            "a": split(pa.array([None if i in (1, 8) else 3.0 * i for i in row]), 6),
            "b": split(pa.array([3.0 * i + 1 for i in row]), 5),
            "y": split(pa.array([None if i == 3 else 3.0 * i + 2 for i in row]), 7),
        }
    )


class SingleUse:
    def __init__(self, table):
        self.table = table

    def __arrow_c_stream__(self, requested_schema=None):
        table, self.table = self.table, None
        return table.__arrow_c_stream__(requested_schema)


class DatasetTest(unittest.TestCase):
    def test_readonly_strided_alias_and_retained_slice(self):
        token = its.CancelToken()
        backing = np.arange(66, dtype=np.float64).reshape(11, 6)
        values = backing[:, ::2]
        values.setflags(write=False)
        time = np.arange(11, dtype=np.int64) * 1000
        valid = np.ones_like(values, dtype=np.bool_)
        valid[1, 0] = valid[3, 2] = False
        data = its.Dataset.from_numpy(
            values, columns=COLUMNS, time=time, valid=valid, token=token, **PLAN
        )
        backing[:] = -999
        time[:] = -1
        valid[:] = False
        batch = next(data.train.batches(batch_size=1))
        self.assertEqual(batch.inputs.shape, (1, 2, 2))
        self.assertEqual(batch.labels.shape, (1, 2, 1))
        self.assertEqual(batch.inputs.dtype, np.float64)
        self.assertEqual(batch.valid.dtype, np.bool_)
        np.testing.assert_array_equal(batch.anchors, [1000])
        np.testing.assert_array_equal(batch.inputs[0, 0], [2, 0])
        np.testing.assert_array_equal(batch.valid, [[[True, True], [True, False]]])
        np.testing.assert_array_equal(batch.label_valid, [[[True], [False]]])
        self.assertEqual(batch.labels[0, 0, 0], 16)
        retained = batch.inputs[:, :, 0]
        with self.assertRaises(ValueError):
            retained.setflags(write=True)
        del batch
        later = next(data.test.batches(batch_size=2))
        np.testing.assert_array_equal(later.anchors, [7000, 8000])
        del later, data
        gc.collect()
        np.testing.assert_array_equal(retained, [[2, 8]])
        self.assertEqual(token.used_bytes, 4 * 8)
        del retained
        gc.collect()
        self.assertEqual(token.used_bytes, 0)

    def test_as_of_history_train_only_fit_and_sdk_reload(self):
        args = sample()
        args["available_at"] = args["time"].copy()
        args["available_at"][1] = 2000
        data = its.Dataset.from_numpy(**args, **PLAN)
        self.assertEqual(data.features, ["b", "a"])
        self.assertEqual(data.targets, ["y"])
        self.assertEqual(
            [len(data.train), len(data.validation), len(data.test)], [2, 2, 2]
        )
        batch = next(data.train.batches(20))
        np.testing.assert_array_equal(batch.anchors, [1000, 2000])
        np.testing.assert_array_equal(
            batch.valid[:, :, 0], [[True, False], [True, True]]
        )
        np.testing.assert_array_equal(batch.inputs[1], [[4, 3], [7, 6]])
        self.assertEqual(data.fit["features"]["a"]["mean"], 3)
        self.assertEqual(data.fit["targets"]["y"]["mean"], 11)

        frozen = its.Dataset.from_numpy(**args, standardize=True, **PLAN)
        state = frozen.save()
        del frozen
        loaded = its.Dataset.from_numpy(**args, step_ms=1000, state=state)
        validation = next(loaded.validation.batches(2))
        np.testing.assert_array_equal(validation.anchors, [4000, 5000])
        np.testing.assert_allclose(
            validation.inputs[0, :, 1], [6 / np.sqrt(6), 9 / np.sqrt(6)]
        )
        args["values"][-1, 0] = 777
        with self.assertRaises(its.IndustryTSError) as caught:
            its.Dataset.from_numpy(**args, step_ms=1000, state=state)
        self.assertEqual(caught.exception.code, "invalid_dataset")

    def test_arrow_offset_chunks_nulls_and_cross_format_reload(self):
        token = its.CancelToken()
        stream = SingleUse(chunked())
        data = its.Dataset.from_arrow(
            stream, time="time", columns=COLUMNS, token=token, **PLAN
        )
        self.assertIsNone(stream.table)
        self.assertGreater(token.copies["arrow_columns_to_rows"]["count"], 1)
        self.assertGreater(token.copies["arrow_validity_unpack"]["bytes"], 0)
        state = data.save()
        del data
        self.assertEqual(token.used_bytes, 0)
        args = sample()
        args["valid"][[1, 8], 0] = False
        args["valid"][3, 2] = False
        frame = pl.from_arrow(chunked(), rechunk=False)
        self.assertGreater(frame.n_chunks(), 1)
        reload = {"step_ms": 1000, "state": state}
        sources = [
            its.Dataset.from_numpy(**args, **reload),
            its.Dataset.from_polars(frame, time="time", columns=COLUMNS, **reload),
            *[
                its.Dataset.from_arrow(
                    chunked(unit), time="time", columns=COLUMNS, **reload
                )
                for unit in ("s", "ms", "ns")
            ],
        ]
        del frame
        for source in sources:
            first = next(source.train.batches(1))
            np.testing.assert_array_equal(first.inputs[0, :, 0], [1, 4])
            np.testing.assert_array_equal(first.valid[0, :, 1], [True, False])
            np.testing.assert_array_equal(first.label_valid[0, :, 0], [True, False])
            self.assertEqual(first.labels[0, 0, 0], 8)
            last = next(source.test.batches(2))
            np.testing.assert_array_equal(last.valid[1, :, 1], [True, False])
            self.assertEqual(source.fit["features"]["a"]["count"], 2)

    def test_rejects_arrow_reordering_null_times_and_lossy_coercion(self):
        table = chunked()
        ticks = [i * 10**6 for i in range(-1, 11)]
        for bad in (
            table.select(["time", "b", "a", "y"]),
            table.set_column(1, "a", table.column("a").cast(pa.float32())),
            chunked(ticks=[*ticks[:-1], None]),
            chunked(ticks=[*ticks[:-1], ticks[-1] + 1]),
        ):
            token = its.CancelToken()
            with self.assertRaises(its.IndustryTSError):
                its.Dataset.from_arrow(
                    bad, time="time", columns=COLUMNS, token=token, **PLAN
                )
            self.assertEqual(token.used_bytes, 0)

    def test_invalid_schema_boundaries_and_budget(self):
        args = sample()
        for changes, code in (
            ({"columns": ["a", "a", "y"]}, "invalid_config"),
            ({"features": ["b", "missing"]}, "invalid_dataset"),
            ({"validation_end": 5100}, "invalid_dataset"),
            ({"strict": True}, "empty_partition"),
            ({"copy": False}, "invalid_config"),
            ({"valid": args["valid"][:, 1:]}, "invalid_shape"),
            ({"values": args["values"].astype(np.float32)}, "invalid_shape"),
            ({"time": args["time"].astype(np.float64)}, "invalid_shape"),
            ({"time": args["time"][::-1]}, "invalid_config"),
            ({"state": b"not a frozen state"}, "invalid_config"),
        ):
            with self.subTest(code=code, fields=list(changes)):
                token = its.CancelToken()
                with self.assertRaises(its.IndustryTSError) as caught:
                    its.Dataset.from_numpy(**(args | PLAN | changes), token=token)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(token.used_bytes, 0)
        token = its.CancelToken(memory_bytes=64)
        with self.assertRaises(its.IndustryTSError) as caught:
            its.Dataset.from_numpy(**args, **PLAN, token=token)
        self.assertEqual(caught.exception.code, "resource_exhausted")
        self.assertEqual(token.used_bytes, 0)
