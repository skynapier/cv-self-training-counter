"""Tests for object_counter.timing."""
from __future__ import annotations

from object_counter.timing import timed, format_timing


def test_timed_records_float():
    record = {}
    with timed(record, "step"):
        _ = sum(range(100))
    assert "step" in record
    assert isinstance(record["step"], float)
    assert record["step"] >= 0


def test_timed_nested_dict():
    record = {}
    record["sub"] = {}
    with timed(record["sub"], "inner"):
        _ = 1 + 1
    assert "inner" in record["sub"]
    assert isinstance(record["sub"]["inner"], float)


def test_format_timing_contains_keys():
    record = {"step_a": 0.123, "step_b": 0.456}
    output = format_timing(record)
    assert "step_a" in output
    assert "step_b" in output
    assert "0.123s" in output
    assert "0.456s" in output


def test_format_timing_nested():
    record = {
        "method_1": 0.1,
        "method_3": {"preprocess": 0.05, "detect": 0.1},
    }
    output = format_timing(record)
    assert "method_1" in output
    assert "method_3" in output
    assert "preprocess" in output
    assert "detect" in output


def test_format_timing_shows_total():
    record = {"a": 0.1, "b": 0.2}
    output = format_timing(record)
    assert "total" in output
