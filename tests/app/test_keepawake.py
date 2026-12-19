import sys

import pytest

from subreader.app import keepawake


@pytest.mark.skipif(sys.platform != "win32", reason="только Windows")
def test_keep_awake_accepted_and_released():
    assert keepawake.keep_awake()
    keepawake.allow_sleep()


def test_noop_outside_windows(monkeypatch):
    monkeypatch.setattr(keepawake.sys, "platform", "linux")
    assert keepawake.keep_awake() is False
    keepawake.allow_sleep()
