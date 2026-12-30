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
    def test_factory_checks_all_keyword_names_before_consuming_data(self):
        class Key(str):
            pass

        for name in ("table", "time", "token", "copy", "features"):
            with self.subTest(name=name):
                stream = SingleUse(chunked())
                token = its.CancelToken()
                args = dict(PLAN, table=stream, time="time", columns=COLUMNS, token=token, copy=True)
                args[Key(name)] = args.pop(name)
                with self.assertRaises(its.ConfigurationError) as caught:
                    its.Dataset.from_arrow(**args)
                self.assertEqual(caught.exception.field, "plan")
                self.assertIsNotNone(stream.table)
                self.assertFalse(token.copies)
                self.assertEqual(token.used_bytes, 0)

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

    def test_batch_admits_delivery_before_reconstructing_windows(self):
        def make(token):
            return its.Dataset.from_numpy(
                np.arange(768, dtype=float).reshape(-1, 1), valid=np.ones((768, 1), dtype=bool),
                time=np.arange(768, dtype=np.int64), columns=["x"], features=["x"], targets=["x"],
                step_ms=1, history=128, horizon=128, train_end=512, validation_end=640, token=token,
            )

        token = its.CancelToken()
        data = make(token)
        batch = next(data.train.batches(257))
        self.assertEqual(batch.labels.shape, (257, 128, 1))
        np.testing.assert_array_equal(batch.labels[-1, :, 0], np.arange(384, 512))
        anchors = batch.anchors[::2]
        del data, batch
        gc.collect()
        np.testing.assert_array_equal(anchors, np.arange(127, 384, 2))
        self.assertEqual(token.used_bytes, 257 * 8)

        tight = its.CancelToken(memory_bytes=token.peak_bytes - 1)
        data = make(tight)
        before = tight.used_bytes, tight.peak_bytes
        with self.assertRaises(its.ResourceError):
            next(data.train.batches(257))
        self.assertEqual((tight.used_bytes, tight.peak_bytes), before)
        self.assertNotIn("dataset_batch_to_numpy", tight.copies)
        self.assertEqual(next(data.train.batches(1)).anchors.tolist(), [127])

    def test_save_reserves_both_escaped_state_buffers_before_encoding(self):
        name = '"' * 65536
        args = dict(values=np.arange(6, dtype=float).reshape(-1, 1),
                    valid=np.ones((6, 1), dtype=bool), time=np.arange(6, dtype=np.int64),
                    columns=[name], features=[name], targets=[name], step_ms=1, history=1,
                    horizon=1, train_end=3, validation_end=5)
        tight = its.CancelToken(memory_bytes=512 << 10)
        data = its.Dataset.from_numpy(**args, token=tight)
        before = tight.used_bytes, tight.peak_bytes
        with self.assertRaises(its.ResourceError):
            data.save()
        self.assertEqual((tight.used_bytes, tight.peak_bytes), before)
        self.assertNotIn("dataset_state_output", tight.copies)
        self.assertEqual(next(data.train.batches(1)).anchors.tolist(), [0])
        state = its.Dataset.from_numpy(**args).save()
        restored = its.Dataset.from_numpy(
            args["values"], valid=args["valid"], time=args["time"], columns=[name], step_ms=1, state=state
        )
        self.assertEqual(restored.features, [name])
        self.assertEqual(restored.save(), state)

    def test_cancelled_dataset_will_not_export_names_or_fit(self):
        token = its.CancelToken()
        data = its.Dataset.from_numpy(**sample(), **PLAN, token=token)
        names = data.features
        fit = data.fit
        token.cancel()
        for attr in ("features", "targets", "fit"):
            with self.subTest(attr=attr), self.assertRaises(its.CancelledError):
                getattr(data, attr)
        self.assertEqual(names, ["b", "a"])
        self.assertEqual(fit["features"]["a"]["mean"], 3)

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

    def test_rejected_windows_do_not_consume_a_one_shot_source(self):
        table = chunked()
        for args in (
            PLAN | {"history": 0},
            PLAN | {"horizon": 0},
            PLAN | {"train_end": PLAN["validation_end"]},
            PLAN | {"validation_end": 5100},
            PLAN | {"features": ["unknown"]},
            PLAN | {"targets": ["unknown"]},
            {"step_ms": 1000, "state": b"not a saved dataset"},
        ):
            with self.subTest(fields=list(args)):
                stream = SingleUse(table)
                token = its.CancelToken()
                with self.assertRaises(its.DataQualityError):
                    its.Dataset.from_arrow(
                        stream, time="time", columns=COLUMNS, token=token, **args
                    )
                self.assertIs(stream.table, table)
                self.assertEqual(token.used_bytes, 0)
                data = its.Dataset.from_arrow(stream, time="time", columns=COLUMNS, **PLAN)
                self.assertEqual(data.features, PLAN["features"])

    def test_minimum_index_budget_precedes_fit_and_reload_from_stream(self):
        # 只有四行观测，但验证区的 4096 个候选锚点本身已放不进 32 KiB。
        table = pa.table(
            {"time": [0, 1, 2, 4098], **{name: [1., 2., 3., 4.] for name in COLUMNS}}
        )
        plan = PLAN | dict(history=1, horizon=1, train_end=2, validation_end=4098, step_ms=1)
        dataset = its.Dataset.from_arrow(table, time="time", columns=COLUMNS, **plan)
        for args in (plan, {"state": dataset.save(), "step_ms": 1}):
            with self.subTest(reload="state" in args):
                token = its.CancelToken(memory_bytes=32 << 10)
                stream = SingleUse(table)
                with self.assertRaises(its.ResourceError) as caught:
                    its.Dataset.from_arrow(stream, time="time", columns=COLUMNS, token=token, **args)
                self.assertEqual(caught.exception.field, "memory_bytes")
                self.assertIs(stream.table, table)
                self.assertEqual(token.used_bytes, 0)
                retry = its.Dataset.from_arrow(stream, time="time", columns=COLUMNS, **args)
                self.assertEqual(retry.fit, dataset.fit)
                self.assertEqual(next(retry.test.batches(1)).anchors.tolist(), [4097])

    def test_impossible_validation_partition_keeps_the_stream_reusable(self):
        table = chunked()
        for changes in ({"strict": True}, {"horizon": 4}, {"strict": True, "history": 2**64 - 1}):
            with self.subTest(changes=changes):
                stream = SingleUse(table)
                token = its.CancelToken()
                with self.assertRaises(its.DataQualityError) as caught:
                    its.Dataset.from_arrow(
                        stream, time="time", columns=COLUMNS, token=token, **(PLAN | changes)
                    )
                self.assertEqual(caught.exception.code, "empty_partition")
                self.assertIs(stream.table, table)
                self.assertEqual(token.used_bytes, 0)
                # 严格模式下恰好容纳两行历史和一行标签。
                data = its.Dataset.from_arrow(
                    stream, time="time", columns=COLUMNS, **(PLAN | {"strict": True, "horizon": 1})
                )
                self.assertEqual(data.features, ["b", "a"])
                self.assertEqual(data.targets, ["y"])
                self.assertEqual(list(data.fit["features"]), data.features)
                self.assertEqual(list(data.fit["targets"]), data.targets)

    def test_partition_limits_precede_stream_consumption(self):
        low, high = -(2**63), 2**63 - 1
        for changes in (
            {"history": 2**64 - 1},
            {"train_end": low + 3999, "validation_end": low + 6999},
            {"train_end": high - 4999, "validation_end": high - 1999},
            {"train_end": high - 3000, "validation_end": high},
            {"train_end": high - 5999, "validation_end": high - 2999, "strict": True, "horizon": 1},
            # 两边均未越界，合起来却超过可表示的毫秒跨度。
            {"step_ms": 1, "train_end": -6, "validation_end": high - 6},
        ):
            with self.subTest(changes=changes):
                stream = SingleUse(chunked())
                with self.assertRaises(its.DataQualityError) as caught:
                    its.Dataset.from_arrow(stream, time="time", columns=COLUMNS, **(PLAN | changes))
                self.assertEqual(caught.exception.code, "empty_partition")
                self.assertIsNotNone(stream.table)
                self.assertEqual(len(its.Dataset.from_arrow(stream, time="time", columns=COLUMNS, **PLAN).train), 2)

        # 分区恰好贴住两个时间端点时仍允许正常使用。
        for start in (low, high - 11000):
            args = sample()
            args["time"] += start
            plan = PLAN | {"train_end": start + 5000, "validation_end": start + 8000}
            data = its.Dataset.from_numpy(**args, **plan)
            self.assertEqual([len(data.train), len(data.validation), len(data.test)], [2, 2, 2])

    def test_numpy_group_admits_all_arrays_and_rows_before_copying(self):
        n = 131072
        time = np.arange(n, dtype=np.int64)
        values = np.ones((n, 1))
        args = dict(values=values, valid=np.ones_like(values, dtype=bool), time=time,
                    columns=["x"], features=["x"], targets=["x"], step_ms=1,
                    history=1, horizon=1, train_end=2, validation_end=4)
        for limit, extra in ((2112, {}), (3072, {"available_at": time}), (4096, {})):
            token = its.CancelToken(memory_bytes=limit << 10)
            with self.subTest(limit=limit):
                with self.assertRaises(its.ResourceError):
                    its.Dataset.from_numpy(**args, **extra, token=token)
                self.assertFalse(any(k.startswith("numpy_") for k in token.copies))
                self.assertEqual(token.used_bytes, 0)

    def test_arrow_reserves_the_whole_batch_before_copying_time(self):
        n = 65536
        table = pa.table({"time": np.arange(n, dtype=np.int64), "x": np.ones(n)})
        token = its.CancelToken(memory_bytes=768 << 10)
        with self.assertRaises(its.ResourceError):
            its.Dataset.from_arrow(table, time="time", columns=["x"], features=["x"],
                                   targets=["x"], step_ms=1, history=1, horizon=1,
                                   train_end=2, validation_end=4, token=token)
        self.assertFalse(any(k.startswith(("numpy_", "arrow_")) for k in token.copies))
        self.assertEqual(token.used_bytes, 0)

    def test_numpy_preflight_rejects_all_metadata_before_snapshot(self):
        x = np.ones((1024, 3))
        time = np.arange(len(x), dtype=np.int64)
        args = dict(values=x, valid=np.ones_like(x, dtype=np.bool_), time=time)
        for field, bad in (
            ("values", x[:, :-1]),
            ("valid", args["valid"][:-1]),
            ("valid", x),
            ("time", time.astype(np.float64)),
            ("time", time[:, None]),
            ("available_at", time[:-1]),
            ("available_at", np.ndarray(time.shape, np.int64, bytearray(time.nbytes + 1), offset=1)),
        ):
            for limit in (8192, 1 << 20):
                token = its.CancelToken(memory_bytes=limit)
                with self.subTest(field=field, limit=limit, shape=bad.shape):
                    with self.assertRaises(its.ShapeError) as caught:
                        its.Dataset.from_numpy(**(args | {field: bad}), columns=COLUMNS, token=token, **PLAN)
                    self.assertEqual(caught.exception.field, field)
                    self.assertFalse(any(key.startswith("numpy_") for key in token.copies))
                    self.assertEqual(token.used_bytes, 0)

    def test_time_roles_are_distinct_before_taking_the_stream(self):
        table = chunked()
        for time, published in (("", None), ("time", ""), ("time", "time"), ("a", None), ("time", "b")):
            with self.subTest(time=time, published=published):
                stream = SingleUse(table)
                with self.assertRaises(its.ConfigurationError):
                    its.Dataset.from_arrow(
                        stream, time=time, available_at=published, columns=COLUMNS, **PLAN
                    )
                self.assertIs(stream.table, table)

    def test_reloading_a_different_grid_refuses_before_opening_the_stream(self):
        state = its.Dataset.from_numpy(**sample(), **PLAN).save()
        table = chunked()
        stream = SingleUse(table)
        with self.assertRaises(its.DataQualityError) as error:
            its.Dataset.from_arrow(
                stream, time="time", columns=COLUMNS, step_ms=500, state=state
            )
        self.assertEqual(error.exception.field, "step_ms")
        self.assertIs(stream.table, table)

    def test_arrow_cancellation_stops_pulls_and_discards_late_batch(self):
        # 首批时间有空值；若先处理迟到的批次，就会错误地抛出配置异常。
        table = chunked(ticks=[None if i == 0 else i * 10**6 for i in range(-1, 11)])
        for cancel_on_open in (True, False):
            with self.subTest(cancel_on_open=cancel_on_open):
                token = its.CancelToken()
                pulls = []

                def batches():
                    for i, batch in enumerate(table.to_batches()):
                        pulls.append(i)
                        token.cancel()
                        yield batch

                class Stream:
                    def __arrow_c_stream__(self, requested_schema=None):
                        reader = pa.RecordBatchReader.from_batches(
                            table.schema, batches()
                        )
                        capsule = reader.__arrow_c_stream__(requested_schema)
                        if cancel_on_open:
                            token.cancel()
                        return capsule

                with self.assertRaises(its.CancelledError):
                    its.Dataset.from_arrow(
                        Stream(), time="time", columns=COLUMNS, token=token, **PLAN
                    )
                self.assertEqual(pulls, [] if cancel_on_open else [0])
                self.assertFalse(any(k.startswith("numpy_") for k in token.copies))
                self.assertEqual(token.used_bytes, 0)

    def test_arrow_time_schema_is_checked_before_pulling_batches(self):
        table = chunked()
        invalid = pa.array([1.0] * len(table))
        for field, source in (
            ("time", table.set_column(0, "time", invalid)),
            ("available_at", table.append_column("published", invalid)),
        ):
            with self.subTest(field=field):
                pulls = []

                def batches():
                    for batch in source.to_batches():
                        pulls.append(1)
                        yield batch

                reader = pa.RecordBatchReader.from_batches(source.schema, batches())
                token = its.CancelToken()
                with self.assertRaises(its.ConfigurationError) as caught:
                    its.Dataset.from_arrow(
                        reader, time="time", available_at="published" if field == "available_at" else None,
                        columns=COLUMNS, token=token, **PLAN
                    )
                self.assertEqual(pulls, [])
                self.assertEqual(caught.exception.field, field)
                self.assertEqual(token.used_bytes, 0)

    def test_arrow_availability_uses_its_own_unit_and_error_field(self):
        table = chunked()
        for first in (None, 1):
            stamps = pa.array([first, *(i * 10**9 for i in range(1, len(table)))], type=pa.timestamp("ns"))
            with self.assertRaises(its.ConfigurationError) as caught:
                its.Dataset.from_arrow(
                    table.append_column("published", stamps), time="time", available_at="published",
                    columns=COLUMNS, **PLAN
                )
            self.assertEqual(caught.exception.field, "available_at")
        stamps = pa.array(range(len(table)), type=pa.timestamp("s"))
        dataset = its.Dataset.from_arrow(
            table.append_column("published", stamps), time="time", available_at="published",
            columns=COLUMNS, **PLAN
        )
        np.testing.assert_array_equal(next(dataset.train.batches(1)).anchors, [1000])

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

    def test_plan_name_snapshot_is_charged_once_before_column_resolution(self):
        # 96 KiB 的未知列名能放一份，若 SDK 重复收费，就会掩盖真正的列绑定错误。
        name = "温" * 32768
        plan = PLAN | {"features": (name,)}
        token = its.CancelToken(memory_bytes=112 << 10)
        with self.assertRaises(its.DataQualityError) as caught:
            its.Dataset.from_numpy(**sample(), **plan, token=token)
        self.assertEqual(caught.exception.field, "signal")
        self.assertGreaterEqual(token.copies["config_names"]["bytes"], len(name.encode()))
        self.assertEqual(token.used_bytes, 0)

    def test_invalid_schema_boundaries_and_budget(self):
        args = sample()
        errors = {
            "invalid_config": its.ConfigurationError,
            "invalid_dataset": its.DataQualityError,
            "invalid_observation": its.DataQualityError,
            "empty_partition": its.DataQualityError,
            "invalid_shape": its.ShapeError,
        }
        for changes, code in (
            ({"columns": ["a", "a", "y"]}, "invalid_config"),
            ({"features": ["a", "a"]}, "invalid_config"),
            ({"targets": [""]}, "invalid_config"),
            ({"features": "a"}, "invalid_config"),
            ({"targets": [1]}, "invalid_config"),
            ({"features": ["b", "missing"]}, "invalid_dataset"),
            ({"validation_end": 5100}, "invalid_dataset"),
            ({"strict": True}, "empty_partition"),
            ({"available_at": args["time"] - 1}, "invalid_observation"),
            ({"copy": False}, "invalid_config"),
            ({"valid": args["valid"][:, 1:]}, "invalid_shape"),
            ({"values": args["values"].astype(np.float32)}, "invalid_shape"),
            ({"time": args["time"].astype(np.float64)}, "invalid_shape"),
            ({"time": args["time"][::-1]}, "invalid_config"),
            ({"state": b"not a frozen state"}, "invalid_config"),
        ):
            with self.subTest(code=code, fields=list(changes)):
                token = its.CancelToken()
                with self.assertRaises(errors[code]) as caught:
                    its.Dataset.from_numpy(**(args | PLAN | changes), token=token)
                self.assertEqual(caught.exception.code, code)
                if code == "empty_partition":
                    self.assertEqual(caught.exception.field, "labels")
                    self.assertEqual(caught.exception.origin, "dataset")
                self.assertEqual(token.used_bytes, 0)
        token = its.CancelToken(memory_bytes=64)
        with self.assertRaises(its.ResourceError) as caught:
            its.Dataset.from_numpy(**args, **PLAN, token=token)
        self.assertEqual(caught.exception.code, "resource_exhausted")
        self.assertEqual(token.used_bytes, 0)
