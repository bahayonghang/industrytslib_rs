"""已安装 wheel 的列式预处理与跨块重载。"""

import json
import math
import subprocess
import sys
import unittest

import industrytslib_rs as its


class PreprocessTests(unittest.TestCase):
    def test_forward_fill_resumes_limit_and_independent_columns(self):
        stream = its.Preprocessor("impute_forward_fill", columns=["b", "a"], limit=2)
        first = stream.transform({"a": [3.0, None], "b": [None, 4.0]})
        self.assertEqual(first["values"], {"a": [3.0, 3.0], "b": [None, 4.0]})
        self.assertEqual(first["original_missing"]["a"], [False, True])
        self.assertEqual(first["filled"]["a"], [False, True])
        restored = its.Preprocessor.loads(stream.dumps())
        tail = restored.transform({"a": [None, None], "b": [None, None]})
        self.assertEqual(tail["values"], {"a": [3.0, None], "b": [4.0, 4.0]})
        self.assertEqual(tail["missing"]["a"], [False, True])
        self.assertEqual(list(tail["values"]), ["a", "b"])

    def test_fixed_and_seasonal_difference_keep_sources_and_cumulative_counts(self):
        data = [1.0, 2.0, 5.0, 10.0, 19.0, 21.0, 34.0]
        for order, period, suffix, expected in (
            (1, None, "_diff_1", [None, 1.0, 3.0, 5.0, 9.0, 2.0, 13.0]),
            (2, None, "_diff_2", [None, None, 2.0, 2.0, 4.0, -7.0, 11.0]),
            (2, 1, "_diff_2_seasonal_1", [None, None, 2.0, 2.0, 4.0, -7.0, 11.0]),
            (2, 3, "_diff_2_seasonal_3", [None] * 5 + [-9.0, 9.0]),
        ):
            with self.subTest(order=order, period=period):
                stream = its.Preprocessor(
                    "series_difference", columns=["b", "a"], order=order, seasonal_periods=period
                )
                first = stream.transform({"a": data[:4], "b": [2.0] * 4})
                tail = its.Preprocessor.loads(stream.dumps()).transform({"a": data[4:], "b": [2.0] * 3})
                self.assertEqual(list(tail["values"]), ["a", "b", "b" + suffix, "a" + suffix])
                self.assertEqual(first["values"]["a"], data[:4])
                self.assertEqual(first["values"]["a" + suffix] + tail["values"]["a" + suffix], expected)
                self.assertEqual(tail["values"]["b" + suffix][-1], 0.0)
                self.assertEqual(tail["info"]["columns"]["a"]["original_length"], 7)
                self.assertEqual(tail["info"]["columns"]["a"]["lost_observations"], expected.count(None))
                self.assertEqual(tail["info"]["summary"]["seasonal_periods"], period)
        gaps = its.preprocess("series_difference", {"x": [1.0, None, 3.0, 5.0]}, order=1)
        self.assertEqual(gaps["missing"]["x_diff_1"], [True, True, True, False])
        self.assertEqual(gaps["info"]["columns"]["x"]["differenced_length"], 1)
        # 拼接分块结果时，不能让输出掩码修改原始观测的缺失历史。
        gaps["missing"]["x"].extend([False, True])
        self.assertEqual(gaps["original_missing"]["x"], [False, True, False, False])

    def test_online_windows_do_not_read_future_and_resume_across_missing_values(self):
        readings = [1.0, 2.0, 6.0, 4.0, None, 2.0, 1.0, 0.0]
        for name, params, expected in (
            (
                "smooth_moving_average",
                {"method": "simple", "window_size": 3},
                [None, None, 3.0, 4.0, None, None, None, 1.0],
            ),
            (
                "smooth_moving_average",
                {"method": "weighted", "window_size": 3, "weights": [1.0, 1.0, 2.0]},
                [None, None, 3.75, 4.0, None, None, None, 0.75],
            ),
            (
                "smooth_median",
                {"window_size": 3, "center": False},
                [None, None, 2.0, 4.0, None, None, None, 1.0],
            ),
            (
                "smooth_median",
                {"window_size": 4, "center": False},
                [None, None, None, 3.0, None, None, None, None],
            ),
            (
                "smooth_quantile",
                {
                    "window_size": 4,
                    "quantile": 0.25,
                    "interpolation": "linear",
                    "min_periods": 2,
                    "center": False,
                },
                [None, None, None, 1.75, None, None, None, None],
            ),
            ("impute_forward_fill", {}, [1.0, 2.0, 6.0, 4.0, 4.0, 2.0, 1.0, 0.0]),
            (
                "impute_linear",
                {
                    "missing_threshold": 1.0,
                    "consider_trend": False,
                    "limit_direction": "forward",
                    "limit": 1,
                },
                [1.0, 2.0, 6.0, 4.0, 4.0, 2.0, 1.0, 0.0],
            ),
        ):
            with self.subTest(name=name, options=params):
                stream = its.Preprocessor(name, columns=["x"], **params)
                prefix = stream.transform({"x": readings[:2]})
                rest = its.Preprocessor.loads(stream.dumps()).transform({"x": readings[2:]})
                self.assertEqual(prefix["values"]["x"] + rest["values"]["x"], expected)
                self.assertEqual(rest["missing"]["x"], [x is None for x in expected[2:]])
                changed = its.preprocess(name, {"x": readings[:4] + [1e6] * 4}, **params)
                self.assertEqual(changed["values"]["x"][:4], expected[:4])
        for adjust, second, last in ((True, 14 / 3, 94 / 11), (False, 4.0, 8.0)):
            stream = its.Preprocessor(
                "smooth_moving_average", columns=["x"], method="exponential", alpha=0.5, adjust=adjust
            )
            first = stream.transform({"x": [None, 2.0, 6.0, None]})
            self.assertEqual(first["values"]["x"], [None, 2.0, second, None])
            tail = its.Preprocessor.loads(stream.dumps()).transform({"x": [10.0]})
            self.assertAlmostEqual(tail["values"]["x"][0], last)

    def test_integer_precision_is_checked_before_advancing_history(self):
        stream = its.Preprocessor("series_difference", columns=["x"], order=1)
        stream.transform({"x": [2**53]})
        checkpoint = stream.dumps()
        for value in (2**53 + 1, -(2**53 + 1), 2**100 + 1, 2**1024):
            with self.subTest(bits=value.bit_length(), negative=value < 0):
                with self.assertRaises(its.DataQualityError) as err:
                    stream.transform({"x": [0, value]})
                self.assertEqual((err.exception.code, err.exception.field), ("invalid_data", "data"))
                self.assertEqual(stream.dumps(), checkpoint)
        tail = stream.transform({"x": [2**53 + 2, 2**100], "id": [2**53 + 1, 2**1024]})
        self.assertEqual(tail["values"]["x_diff_1"][0], 2)
        self.assertEqual(tail["values"]["id"], [2**53 + 1, 2**1024])
        self.assertEqual(tail["missing"]["id"], [False, False])

    def test_option_integer_precision_before_conversion(self):
        for value in (2**53 + 1, 2**100 + 1, 2**1024):
            for name, options, field in (
                ("smooth_moving_average", dict(method="weighted", window_size=2, weights=[2**53, value]), "weights"),
                ("outlier_zscore", dict(threshold=value), "threshold"),
                ("smooth_gaussian_kernel", dict(bandwidth=value), "bandwidth"),
            ):
                token = its.CancelToken()
                with self.subTest(name=name, bits=value.bit_length()):
                    with self.assertRaises(its.ConfigurationError) as caught:
                        its.Preprocessor(name, columns=["x"], online=False, token=token, **options)
                    self.assertEqual((caught.exception.code, caught.exception.field), ("invalid_config", field))
                    self.assertEqual(token.used_bytes, 0)
        stream = its.Preprocessor(
            "smooth_moving_average", columns=["x"], method="weighted", window_size=2, weights=(2**100, 2**100)
        )
        self.assertEqual(stream.transform({"x": [2, 4]})["values"]["x"][-1], 3)
        # 整数配置不是浮点权重，不能套用 float64 可表示范围。
        stream = its.Preprocessor("impute_forward_fill", columns=["x"], limit=2**53 + 1)
        self.assertEqual(stream.transform({"x": [4, None]})["values"]["x"], [4, 4])

    def test_keyword_comparison_cannot_switch_online_to_offline(self):
        class Switch(str):
            def __hash__(self):
                return hash("online")

            def __eq__(self, other):
                return other == "online"

        for call, args in ((its.Preprocessor, ()), (its.preprocess, ({"x": [0., 1., 2.]},))):
            with self.subTest(api=call.__name__):
                with self.assertRaises(its.ConfigurationError) as caught:
                    call("outlier_zscore", *args, columns=["x"], threshold=2.,
                         **{Switch("center"): False})
                self.assertEqual(caught.exception.field, "options")

    def test_large_configuration_is_refused_without_python_staging(self):
        # 独立进程隔离 tracemalloc。调用者的输入先建好，只测交接产生的临时对象。
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import tracemalloc
import industrytslib_rs as its

for params in (
    dict(name="impute_forward_fill", columns=["x" * (1 << 20)]),
    dict(name="impute_forward_fill", columns=["温" * (1 << 20)]),
    dict(name="impute_forward_fill", columns=["é" * (1 << 20)]),
    dict(name="smooth_moving_average", columns=["x"], method="温" * (1 << 20)),
    dict(name="smooth_moving_average", method="weighted", columns=["x"],
         window_size=131072, weights=(1,) * 131072),
):
    token = its.CancelToken(memory_bytes=8192)
    tracemalloc.start()
    try:
        its.Preprocessor(**params, token=token)
    except its.ResourceError as error:
        assert error.field == "memory_bytes"
    else:
        raise AssertionError("超额配置未被拒绝")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 128 << 10, peak
    assert token.used_bytes == 0

wide = {str(i): [1.] for i in range(131072)}
for cancelled in (False, True):
    token = its.CancelToken(memory_bytes=8192)
    if cancelled:
        token.cancel()
    tracemalloc.start()
    try:
        its.preprocess("impute_forward_fill", wide, token=token)
    except its.IndustryTSError as error:
        assert error.code == ("cancelled" if cancelled else "resource_exhausted")
    else:
        raise AssertionError("不应接收宽表")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 128 << 10, peak
    assert not token.copies and token.used_bytes == 0
"""], check=True)

    def test_default_columns_use_dict_slots_and_preserve_code_points(self):
        class Frame(dict):
            def __iter__(self):
                raise AssertionError("默认列不能经由可重入迭代器生成")

        names = ["café", "温度", "A𠀀", "a\0b"]
        data = Frame({name: [i, None] for i, name in enumerate(names)})
        result = its.preprocess("impute_forward_fill", data)
        self.assertEqual(list(result["values"]), names)
        self.assertEqual(result["values"], {name: [i, i] for i, name in enumerate(names)})

    def test_option_keys_cannot_hide_weights_from_precision_checks(self):
        class Alias(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                return self is other

        token = its.CancelToken()
        with self.assertRaises(its.ConfigurationError) as caught:
            its.Preprocessor(
                "smooth_moving_average", columns=["x"], method="weighted", window_size=2,
                token=token, **{Alias("weights"): [2**53 + 1, 1]},
            )
        self.assertEqual(caught.exception.field, "options")
        self.assertNotIn("preprocess_config", token.copies)
        self.assertEqual(token.used_bytes, 0)

    def test_explicit_weights_fit_without_an_intermediate_value_array(self):
        count = 131072
        for constructor, copies in ((tuple, 1), (list, 2)):
            with self.subTest(constructor=constructor):
                # 列表另需冻结一份指针。最终只保留 SDK 的 float64 权重。
                token = its.CancelToken(memory_bytes=count * 8 * copies + 8192)
                stream = its.Preprocessor(
                    "smooth_moving_average", columns=["x"], method="weighted",
                    weights=constructor([1] * count), window_size=count, token=token,
                )
                self.assertGreaterEqual(token.used_bytes, 8 * count)
                self.assertLess(token.used_bytes, 8 * count + 8192)
                del stream
                self.assertEqual(token.used_bytes, 0)
        for params in (dict(method="simple", window_size=2), dict(method="exponential", alpha=.5, adjust=True)):
            for value in (None, [1, 3]):
                with self.assertRaises(its.ConfigurationError):
                    its.Preprocessor("smooth_moving_average", columns=["x"], weights=value, **params)

    def test_weight_encoding_uses_the_checked_sequence(self):
        class ChangingWeights(list):
            def __iter__(self):
                yield from super().__iter__()
                self[0] = 2**53 + 1

        weights = ChangingWeights([1, 3])
        stream = its.Preprocessor(
            "smooth_moving_average", columns=["x"], method="weighted", window_size=2, weights=weights
        )
        self.assertEqual(stream.transform({"x": [0, 4]})["values"]["x"], [None, 3])
        with self.assertRaises(its.ConfigurationError) as caught:
            its.Preprocessor(
                "smooth_moving_average", columns=["x"], method="weighted", window_size=2,
                weights=ChangingWeights([2**53 + 1, 3]),
            )
        self.assertEqual(caught.exception.field, "weights")

    def test_gaps_do_not_charge_expired_history_on_the_next_batch(self):
        stream = its.Preprocessor(
            "smooth_moving_average", columns=["x"], window_size=10000, method="simple",
            token=its.CancelToken(memory_bytes=80 << 10),
        )
        for _ in range(65):
            self.assertEqual(stream.transform({"x": [None] * 64})["values"]["x"], [None] * 64)
        restored = its.Preprocessor.loads(stream.dumps(), token=its.CancelToken(memory_bytes=80 << 10))
        for processor in (stream, restored):
            self.assertEqual(processor.transform({"x": [7, 8]})["values"]["x"], [None, None])
            self.assertEqual(json.loads(processor.dumps())["progress"]["rows"], 4162)

    def test_nan_is_a_distinct_window_member_and_survives_checkpoint(self):
        stream = its.Preprocessor("smooth_median", columns=["x"], window_size=3, center=False)
        stream.transform({"x": [math.nan, 1.0]})
        result = its.Preprocessor.loads(stream.dumps()).transform({"x": [2.0, None]})
        self.assertEqual(result["values"]["x"], [2.0, None])
        self.assertEqual(result["original_missing"]["x"], [False, True])
        for width in (1, 10000):
            for name, params in (
                ("smooth_moving_average", {"method": "simple"}),
                ("smooth_median", {"center": False}),
            ):
                actual = its.preprocess(name, {"x": [4.0, None]}, window_size=width, **params)
                self.assertEqual(actual["values"]["x"], [4.0 if width == 1 else None, None])

    def test_linear_snapshot_transfers_columns_and_shares_one_time_axis(self):
        for rows, names, budget, timed in (
            (100_000, ["x"], 2 << 20, False),
            (50_000, ["x", "y"], 2304 << 10, True),
        ):
            with self.subTest(timed=timed):
                token = its.CancelToken(memory_bytes=budget)
                stream = its.Preprocessor(
                    "impute_linear", columns=names, online=False, token=token,
                    missing_threshold=1.0, consider_trend=timed, limit_direction="both",
                )
                resident = token.used_bytes
                data = {name: [0.0, None, 2.0, 3.0] * (rows // 4) for name in names}
                result = stream.transform(data, times=list(range(rows)) if timed else None)
                for name in names:
                    self.assertEqual(result["values"][name][-4:], [0.0, 1.0, 2.0, 3.0])
                    self.assertEqual(result["original_missing"][name][-4:], [False, True, False, False])
                    self.assertEqual(result["filled"][name][-4:], [False, True, False, False])
                    self.assertFalse(any(result["missing"][name]))
                self.assertEqual(token.used_bytes, resident)
        tight = its.CancelToken(memory_bytes=1_700_000)
        with self.assertRaises(its.ResourceError):
            its.preprocess(
                "impute_linear", {"x": [1.0] * 100_000}, online=False, token=tight,
                missing_threshold=1.0, consider_trend=False, limit_direction="both",
            )
        self.assertEqual(tight.used_bytes, 0)
        self.assertNotIn("preprocess_columns", tight.copies)

    def test_time_copy_remains_visible_when_column_workspace_is_refused(self):
        rows = 100_000
        data, times = {"x": [1.] * rows}, list(range(rows))
        for budget in (1 << 20, 4 << 20):
            token = its.CancelToken(memory_bytes=budget)
            stream = its.Preprocessor(
                "impute_linear", columns=["x"], online=False, token=token,
                missing_threshold=1., consider_trend=True, limit_direction="both",
            )
            resident = token.used_bytes
            if budget == 1 << 20:
                with self.assertRaises(its.ResourceError):
                    stream.transform(data, times=times)
                self.assertNotIn("preprocess_columns", token.copies)
            else:
                self.assertEqual(stream.transform(data, times=times)["values"], data)
                self.assertLess(token.copies["preprocess_columns"]["bytes"], 17 * rows)
            axis = token.copies["preprocess_times"]
            self.assertEqual((axis["count"], axis["bytes"]), (1, rows * 8))
            self.assertEqual(token.used_bytes, resident)

    def test_time_interpolation_rejects_an_invalid_axis_before_copying_values(self):
        data = {"x": [0.0, None, 9.0, None] * 256}
        for name, options in (
            ("impute_linear", {"limit_direction": "both"}),
            ("impute_spline", {"degree": 3}),
        ):
            for budget, times in (
                (8192, None),
                (12000, [0, 1, 1, 3] * 256),
                (1 << 20, None),
                (1 << 20, list(reversed(range(1024)))),
            ):
                with self.subTest(name=name, budget=budget, missing=times is None):
                    token = its.CancelToken(memory_bytes=budget)
                    stream = its.Preprocessor(
                        name, columns=["x"], online=False, token=token, missing_threshold=1.0,
                        consider_trend=True, **options
                    )
                    resident = token.used_bytes
                    with self.assertRaises(its.IndustryTSError) as caught:
                        stream.transform(data, times=times)
                    self.assertEqual((caught.exception.code, caught.exception.field), ("invalid_preprocess", "times"))
                    self.assertNotIn("preprocess_columns", token.copies)
                    self.assertEqual(token.used_bytes, resident)

    def test_time_axis_is_not_row_number_and_null_is_not_nan(self):
        params = {"missing_threshold": 1.0, "limit_direction": "both"}
        data = {"x": [0.0, None, 9.0, None], "other": [None, math.nan, 7.0, 9.0]}
        row = its.preprocess(
            "impute_linear", data, columns=["x"], online=False, consider_trend=False, **params
        )
        self.assertEqual(row["values"]["x"], [0.0, 4.5, 9.0, None])
        stream = its.Preprocessor(
            "impute_linear", columns=["x"], online=False, consider_trend=True, **params
        )
        result = stream.transform(data, times=[0, 1, 3, 7])
        self.assertEqual(result["values"]["x"][:3], [0.0, 3.0, 9.0])
        self.assertTrue(math.isnan(result["values"]["x"][3]))
        self.assertEqual(result["filled"]["x"], [False, True, False, False])
        self.assertIsNone(result["values"]["other"][0])
        self.assertTrue(math.isnan(result["values"]["other"][1]))
        self.assertEqual(result["missing"]["other"], [True, True, False, False])
        for times in (None, [0, 2, 2, 7], [0, 1]):
            with self.assertRaises(its.IndustryTSError):
                stream.transform(data, times=times)

    def test_detection_preserves_frame_order_and_never_replaces_readings(self):
        source = {"b": [0.0, 1.0, 2.0, 3.0, 10.0, None], "unused": [7.0] * 6, "a": [4.0] * 6}
        for name, options in (
            ("outlier_iqr", {"iqr_factor": 1.5}),
            ("outlier_zscore", {"threshold": 1.5}),
        ):
            plan = its.Preprocessor(name, columns=["a", "b"], online=False, **options)
            result = its.Preprocessor.loads(plan.dumps()).transform(source)
            values = result["values"]
            self.assertEqual(
                list(values),
                [
                    "b",
                    "unused",
                    "a",
                    "b_outlier_flag",
                    "b_outlier_score",
                    "a_outlier_flag",
                    "a_outlier_score",
                ],
            )
            self.assertEqual(values["b"], source["b"])
            self.assertEqual(values["b_outlier_flag"], [False] * 4 + [True, False])
            self.assertIs(type(values["b_outlier_flag"][0]), bool)
            self.assertEqual(values["a_outlier_score"], [0.0] * 6)
            if name == "outlier_iqr":
                self.assertEqual(values["b_outlier_score"], [0.0] * 4 + [2.0, 0.0])
            else:
                self.assertTrue(math.isnan(values["b_outlier_score"][-1]))
                self.assertTrue(result["missing"]["b_outlier_score"][-1])
            with self.assertRaises(its.IndustryTSError):
                plan.transform({**source, "a_outlier_score": [5.0] * 6})

    def test_detection_orders_only_selected_columns_without_staging_whole_frame(self):
        # 输出本身包含未选列。只度量交付后不再存活的额外空间。
        subprocess.run([sys.executable, "-I", "-B", "-c", """
import gc
import tracemalloc
import industrytslib_rs as its

data = {str(i): [1.] for i in range(131072)}
for name, params in (("outlier_iqr", {"iqr_factor": 1.5}), ("outlier_zscore", {"threshold": 2.})):
    token = its.CancelToken(memory_bytes=8192)
    plan = its.Preprocessor(name, columns=["5", "0"], online=False, token=token, **params)
    resident = token.used_bytes
    gc.collect()
    tracemalloc.start()
    result = plan.transform(data)
    live, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak - live < 128 << 10, (name, live, peak)
    assert token.used_bytes == resident
    for field in ("values", "missing"):
        assert list(result[field])[-4:] == ["0_outlier_flag", "0_outlier_score", "5_outlier_flag", "5_outlier_score"]
    assert list(result["original_missing"]) == ["5", "0"]
    del result
"""], check=True)

    def test_indexed_names_preserve_selection_and_frame_order(self):
        # 未选列名大于整个请求预算；选列、输入和按名称排序的顺序各不相同。
        unused = "ignored" * (1 << 18)
        tag = "t" * (32 << 10)
        columns = ["b", "y", tag]
        data = {
            "y": [0.0, 1.0, 2.0, 3.0, 10.0],
            unused: [0.0, None, 2.0, 3.0, 4.0],
            tag: [3.0] * 5,
            "b": [0.0, 1.0, 4.0, 9.0, 16.0],
        }
        for name, options in (
            ("series_difference", {"order": 1, "seasonal_periods": 2}),
            ("outlier_iqr", {"iqr_factor": 1.5}),
        ):
            with self.subTest(name=name):
                token = its.CancelToken(memory_bytes=1072 << 10)
                stream = its.Preprocessor(name, columns=columns, online=False, token=token, **options)
                resident = token.used_bytes
                result = stream.transform(data)
                self.assertEqual(token.used_bytes, resident)
                self.assertEqual(list(result["original_missing"]), columns)
                self.assertEqual(result["missing"][unused], [False, True, False, False, False])
                values = result["values"]
                if name == "series_difference":
                    suffix = "_diff_1_seasonal_2"
                    extra = [key + suffix for key in columns]
                    self.assertEqual(values["b" + suffix], [None, None, None, 4.0, 4.0])
                    self.assertEqual(result["info"]["columns"][tag]["differenced_column"], tag + suffix)
                else:
                    extra = [
                        key + suffix
                        for key in ("y", tag, "b")
                        for suffix in ("_outlier_flag", "_outlier_score")
                    ]
                    self.assertEqual(values["y_outlier_flag"], [False] * 4 + [True])
                    self.assertEqual(values[tag + "_outlier_score"], [0.0] * 5)
                self.assertEqual(list(values), list(data) + extra)
                self.assertEqual(list(result["missing"]), list(values))

    def test_settings_capacity_survives_checkpoint_without_double_charging(self):
        # 刚超过扩容边界的列头不能只按已写入的元素个数计费。
        columns = [f"sensor_{i}" for i in range(257)]
        token = its.CancelToken()
        stream = its.Preprocessor("impute_forward_fill", columns=columns, token=token)
        resident = token.used_bytes
        state = stream.dumps()
        del stream
        self.assertEqual(token.used_bytes, 0)
        restored = its.Preprocessor.loads(state, token=token)
        self.assertEqual(token.used_bytes, resident)
        del restored
        self.assertEqual(token.used_bytes, 0)

    def test_checkpoint_reserves_the_python_copy_until_delivery(self):
        options = dict(columns=["x"], method="weighted", window_size=8192)
        limit = 128 << 10
        token = its.CancelToken(memory_bytes=limit)
        stream = its.Preprocessor("smooth_moving_average", **options, token=token)
        resident = token.used_bytes
        with self.assertRaises(its.ResourceError):
            stream.dumps()
        self.assertNotIn("preprocess_state_output", token.copies)
        self.assertEqual(token.used_bytes, resident)
        larger = its.CancelToken(memory_bytes=2 * limit)
        saved = its.Preprocessor("smooth_moving_average", **options, token=larger).dumps()
        self.assertLessEqual(resident + len(saved), limit)
        self.assertGreater(resident + 2 * len(saved), limit)
        self.assertGreaterEqual(larger.peak_bytes, resident + 2 * len(saved))
        self.assertEqual(larger.used_bytes, 0)
        self.assertEqual(its.Preprocessor.loads(saved).dumps(), saved)

    def test_generated_weights_reuse_decode_permit(self):
        # 足够容纳 64 KiB 权重和其余配置，但不能再叠加一份解码工作区。
        token = its.CancelToken(memory_bytes=66 << 10)
        stream = its.Preprocessor(
            "smooth_moving_average", columns=["x"], method="weighted", window_size=8192, token=token
        )
        self.assertGreaterEqual(token.used_bytes, 8192 * 8)
        del stream
        self.assertEqual(token.used_bytes, 0)

    def test_offline_kernels_short_and_full_segments(self):
        for name, options, data, expected in (
            (
                "impute_spline",
                {"degree": 3, "smoothing_factor": 0.0, "consider_trend": False, "missing_threshold": 1.0},
                [0.0, 1.0, None, 9.0, 16.0],
                [0.0, 1.0, 4.0, 9.0, 16.0],
            ),
            (
                "impute_spline",
                {"degree": 3, "consider_trend": False, "missing_threshold": 1.0},
                [1.0, None, 3.0],
                [1.0, None, 3.0],
            ),
            (
                "smooth_spline",
                {"degree": 3, "smoothing_factor": 4.0},
                [5.0, 5.0, None, 5.0, 5.0],
                [5.0, 5.0, math.nan, 5.0, 5.0],
            ),
            ("smooth_loess", {"frac": 0.5, "it": 3, "delta": 0.0}, [2.0, 2.0, None, 2.0, 2.0], [2.0] * 5),
            (
                "smooth_gaussian_kernel",
                {"bandwidth": 1.0},
                [0.0, 1.0, 0.0],
                [0.3482074278837349, 0.45186276187760605, 0.3482074278837349],
            ),
            ("smooth_gaussian_kernel", {"bandwidth": 1.5}, [1.0, None, 3.0], [1.0, math.nan, 3.0]),
            (
                "smooth_savgol",
                {"window_length": 5, "polyorder": 2, "mode": "interp"},
                [1.0, None, 4.0],
                [1.0, math.nan, 4.0],
            ),
            (
                "smooth_savgol",
                {"window_length": 3, "polyorder": 1, "mode": "interp"},
                [1.0, 2.0, 3.0, None, 5.0],
                [1.0, 2.0, 3.0, math.nan, math.nan],
            ),
            (
                "smooth_median",
                {"window_size": 3, "center": True},
                [1.0, 9.0, 4.0, 8.0],
                [None, 4.0, 8.0, None],
            ),
            (
                "smooth_quantile",
                {"window_size": 3, "center": True, "quantile": 0.25, "interpolation": "higher"},
                [1.0, 9.0, 4.0, 8.0],
                [None, 4.0, 8.0, None],
            ),
        ):
            with self.subTest(name=name, options=options):
                plan = its.Preprocessor(name, columns=["a", "b"], online=False, **options)
                result = its.Preprocessor.loads(plan.dumps()).transform({"b": data, "a": data})
                self.assertEqual(list(result["values"]), ["b", "a"])
                for key in ("a", "b"):
                    for value, mask, want in zip(
                        result["values"][key], result["missing"][key], expected, strict=True
                    ):
                        self.assertEqual(mask, want is None or math.isnan(want))
                        if want is None:
                            self.assertIsNone(value)
                        elif math.isnan(want):
                            self.assertTrue(math.isnan(value))
                        else:
                            self.assertAlmostEqual(value, want, places=12)
                with self.assertRaises(its.IndustryTSError) as err:
                    its.Preprocessor(name, columns=["a"], online=True, **options)
                self.assertEqual(err.exception.field, "mode")

    def test_rejects_noncausal_or_unsupported_steps_before_accepting_rows(self):
        for name, params in (
            ("outlier_iqr", {"iqr_factor": 1.5}),
            ("outlier_zscore", {"threshold": 2.0}),
            (
                "impute_linear",
                {"limit_direction": "forward", "missing_threshold": 0.5, "consider_trend": False},
            ),
            (
                "impute_linear",
                {"limit_direction": "both", "missing_threshold": 1.0, "consider_trend": False},
            ),
            (
                "impute_linear",
                {"limit_direction": "forward", "missing_threshold": 1.0, "consider_trend": True},
            ),
        ):
            with self.assertRaises(its.IndustryTSError) as err:
                its.Preprocessor(name, columns=["x"], **params)
            self.assertEqual((err.exception.code, err.exception.field), ("invalid_preprocess", "mode"))
        with self.assertRaises(its.IndustryTSError) as err:
            its.Preprocessor("series_difference", columns=["x"], order="auto")
        self.assertEqual(err.exception.code, "unsupported_preprocess")
        for name, params in (
            ("impute_forward_fill", {"future": True}),
            ("series_difference", {"order": 1, "seasonal_periods": 0}),
            ("smooth_moving_average", {"window_size": 3, "method": "weighted", "weights": [1.0]}),
            ("smooth_moving_average", {"window_size": 3, "method": "simple", "center": True}),
            ("smooth_moving_average", {"method": "exponential", "alpha": 0.0, "adjust": True}),
            ("smooth_median", {"window_size": 0, "center": False}),
            (
                "smooth_quantile",
                {"window_size": 3, "center": False, "quantile": 1.1, "interpolation": "linear"},
            ),
        ):
            with self.assertRaises(its.IndustryTSError):
                its.Preprocessor(name, columns=["x"], **params)

    def test_frame_schema_precedes_column_snapshots(self):
        token = its.CancelToken(memory_bytes=8192)
        long = [1.0] * 1024
        stream = its.Preprocessor("impute_forward_fill", columns=["x", "y"], token=token)
        for data in (
            {"x": long}, {"x": long, "y": []}, {"x": long, "y": (1.0,)},
            {"x": long, "y": long, "other": []}, {"x": long, "y": long, "": long},
        ):
            with self.assertRaises(its.ShapeError) as caught:
                stream.transform(data)
            self.assertEqual(caught.exception.field, "data")
        for name, options, output in (
            ("series_difference", {"order": 2, "seasonal_periods": 3}, "x_diff_2_seasonal_3"),
            ("outlier_iqr", {"iqr_factor": 1.5}, "x_outlier_flag"),
            ("outlier_zscore", {"threshold": 2.0}, "x_outlier_score"),
        ):
            with self.assertRaises(its.ConfigurationError) as caught:
                its.preprocess(
                    name, {"x": long, output: long}, columns=["x"], online=False, token=token, **options
                )
            self.assertEqual(caught.exception.field, "columns")
        self.assertNotIn("preprocess_columns", token.copies)
        self.assertEqual(stream.transform({"x": [None], "y": [None]})["values"], {"x": [None], "y": [None]})

    def test_column_hash_cannot_reenter_an_admitted_frame(self):
        extra = [1.0]

        class Key(str):
            armed = False

            def __hash__(self):
                if self.armed:
                    self.armed = False
                    extra.append(None)
                return super().__hash__()

        stream = its.Preprocessor("impute_forward_fill", columns=["x"])
        saved = stream.dumps()
        for name in ("extra", "x"):
            key = Key(name)
            data = {"x": [2.0], key: extra} if name == "extra" else {key: [2.0], "extra": extra}
            key.armed = True
            with self.assertRaises(its.ShapeError) as caught:
                stream.transform(data)
            self.assertEqual(caught.exception.field, "data")
            self.assertEqual(extra, [1.0])
            self.assertEqual(stream.dumps(), saved)

    def test_index_conversion_cannot_change_the_admitted_frame(self):
        data = {"x": [1]}
        times = [0]

        class Tick:
            def __index__(self):
                data["x"] = [1] * 1024
                return 0

        class GrowingTick:
            def __index__(self):
                times.extend(range(1, 1024))
                return 0

        token = its.CancelToken(memory_bytes=8192)
        stream = its.Preprocessor("impute_forward_fill", columns=["x"], token=token)
        saved = stream.dumps()
        for tick in (Tick(), GrowingTick()):
            data["x"] = [1]
            times[:] = [tick]
            with self.assertRaises(its.ShapeError):
                stream.transform(data, times=times)
            self.assertEqual(stream.dumps(), saved)
        self.assertNotIn("preprocess_columns", token.copies)

    def test_interrupted_copies_account_only_for_written_values(self):
        def failed_column(row):
            token = its.CancelToken()
            plan = its.Preprocessor("impute_forward_fill", columns=["a", "b"], token=token)
            saved = plan.dumps()
            second = [2.] * 100_000
            second[row] = 2**53 + 1
            with self.assertRaises(its.DataQualityError):
                plan.transform({"a": [1.] * len(second), "b": second})
            self.assertEqual(plan.dumps(), saved)
            cost = token.copies["preprocess_columns"]
            self.assertEqual(cost["count"], 1)
            return cost["bytes"]

        first = failed_column(0)
        self.assertGreaterEqual(first, 100_000 * 16)
        self.assertEqual(failed_column(1234) - first, 1234 * 16)
        token = its.CancelToken()
        plan = its.Preprocessor("impute_forward_fill", columns=["a"], token=token)
        with self.assertRaises(its.ShapeError):
            plan.transform({"a": [1.] * 4}, times=[0, 1, None, 3])
        self.assertEqual(token.copies["preprocess_times"]["bytes"], 16)
        self.assertNotIn("preprocess_columns", token.copies)

    def test_invalid_weight_keeps_account_of_the_converted_prefix(self):
        token = its.CancelToken()
        with self.assertRaises(its.ConfigurationError):
            its.Preprocessor(
                "smooth_moving_average", columns=["a"], method="weighted", window_size=100_001,
                weights=(1.,) * 100_000 + (2**53 + 1,), token=token,
            )
        self.assertGreaterEqual(token.copies["preprocess_config"]["bytes"], 800_000)
        self.assertEqual(token.used_bytes, 0)

    def test_bad_batches_do_not_advance_earlier_columns(self):
        stream = its.Preprocessor("impute_forward_fill", columns=["a", "b"])
        stream.transform({"a": [1.0], "b": [2.0]})
        saved = stream.dumps()
        for bad in (
            {"a": [3.0]},
            {"a": [3.0], "b": []},
            {"a": [3.0], "b": [math.nan]},
            {"a": [3.0], "b": [True]},
        ):
            with self.assertRaises(its.IndustryTSError):
                stream.transform(bad)
            self.assertEqual(stream.dumps(), saved)
        self.assertEqual(stream.transform({"a": [None], "b": [None]})["values"], {"a": [1.0], "b": [2.0]})
        for state in (b"{}", saved[:-1], json.dumps({**json.loads(saved), "version": 999}).encode()):
            with self.assertRaises(its.IndustryTSError):
                its.Preprocessor.loads(state)
        with self.assertRaises(its.IndustryTSError):
            its.Preprocessor("impute_forward_fill", columns=["x", "x"])

    def test_checkpoint_rejects_reordered_columns_and_histories(self):
        stream = its.Preprocessor("impute_forward_fill", columns=["a", "b"])
        stream.transform({"a": [1.0], "b": [2.0]})
        saved = stream.dumps()
        for field in ("columns", "progress"):
            with self.subTest(field=field):
                state = json.loads(saved)
                target = state if field == "columns" else state["progress"]
                target["columns"].reverse()
                with self.assertRaises(its.ConfigurationError) as err:
                    its.Preprocessor.loads(json.dumps(state).encode())
                self.assertEqual(err.exception.field, "state")
        resumed = its.Preprocessor.loads(saved)
        self.assertEqual(resumed.transform({"b": [None], "a": [None]})["values"], {"b": [2.0], "a": [1.0]})

    def test_average_checkpoint_checks_rows_and_charges_retained_history(self):
        for method in ("simple", "weighted"):
            with self.subTest(method=method):
                stream = its.Preprocessor(
                    "smooth_moving_average", columns=["x"], method=method, window_size=2050
                )
                stream.transform({"x": [2.0] * 2049})
                saved = stream.dumps()
                token = its.CancelToken()
                for rows in (1, 2050):
                    with self.subTest(rows=rows):
                        state = json.loads(saved)
                        state["progress"]["rows"] = rows
                        with self.assertRaises(its.ConfigurationError) as err:
                            its.Preprocessor.loads(json.dumps(state).encode(), token=token)
                        self.assertEqual(err.exception.field, "state")
                        self.assertEqual(token.used_bytes, 0)
                full = its.Preprocessor.loads(saved, token=token)
                retained = token.used_bytes
                self.assertAlmostEqual(full.transform({"x": [2.0]})["values"]["x"][0], 2.0)
                del full
                self.assertEqual(token.used_bytes, 0)

                # 缺失会清空窗口；累计行数仍在增长，重载时不应为已经丢弃的历史付费。
                stream.transform({"x": [None]})
                empty = its.Preprocessor.loads(stream.dumps(), token=token)
                self.assertGreaterEqual(retained - token.used_bytes, 2049 * 8)
                self.assertEqual(empty.transform({"x": [2.0]})["values"]["x"], [None])
                del empty
                self.assertEqual(token.used_bytes, 0)

    def test_checkpoint_transfer_is_charged_and_limited_before_decode(self):
        token = its.CancelToken()
        stream = its.Preprocessor("impute_forward_fill", columns=["x"], token=token)
        stream.transform({"x": [3.5]})
        state = stream.dumps()
        self.assertEqual(token.copies["preprocess_state_output"]["bytes"], len(state))
        tiny = its.CancelToken(memory_bytes=len(state) - 1)
        with self.assertRaises(its.ResourceError):
            its.Preprocessor.loads(state, token=tiny)
        self.assertEqual(tiny.used_bytes, 0)
        self.assertEqual(tiny.copies, {})
        resumed = its.Preprocessor.loads(state, token=token)
        self.assertEqual(token.copies["preprocess_state_input"]["bytes"], len(state))
        self.assertEqual(resumed.transform({"x": [None]})["values"]["x"], [3.5])

    def test_rejects_oversized_weights_before_allocation_and_honors_stop(self):
        with self.assertRaises(its.IndustryTSError) as err:
            its.Preprocessor(
                "smooth_moving_average",
                columns=["x"],
                method="weighted",
                window_size=10**9,
                token=its.CancelToken(memory_bytes=65536),
            )
        self.assertEqual(err.exception.code, "resource_exhausted")
        token = its.CancelToken()
        stream = its.Preprocessor("smooth_median", columns=["x"], center=False, window_size=5, token=token)
        stream.transform({"x": [1.0, 2.0, 3.0]})
        self.assertGreater(token.used_bytes, 0)
        token.cancel()
        with self.assertRaises(its.CancelledError):
            stream.transform({"x": [4.0]})
        del stream
        self.assertEqual(token.used_bytes, 0)
