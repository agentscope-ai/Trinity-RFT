# -*- coding: utf-8 -*-
"""Regression tests for the arithmetic rules in the Countdown prompt."""

import json

import pytest

from trinity.common.rewards.countdown_reward import CountDownRewardFn


@pytest.mark.parametrize(
    "numbers, target, expression, expected",
    [
        ([2, 3, 4], 12, "2**3 + 4", 0.1),
        ([7, 2, 3], 6, "7//2 + 3", 0.1),
        ([1, 5, 4], 6, "1.5 * 4", 0.1),
        ([2, 3, 4], 12, "(3 * 4) / 2 + 6", 0.1),
        ([7, 2, 4], 14, "(7 / 2) * 4", 1.0),
        ([3, 3, 2], 4, "3 + 3 - 2", 1.0),
    ],
)
def test_countdown_arithmetic(numbers, target, expression, expected):
    truth = json.dumps({"numbers": numbers, "target": target})
    response = f"<answer>{expression}</answer>"
    assert CountDownRewardFn()(response=response, truth=truth) == {"score": expected}
