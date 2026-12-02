from types import SimpleNamespace

import pytest
from kink import di

_MISSING = object()


def _swap(key, value):
    old = di[key] if key in di else _MISSING
    di[key] = value
    return old


def _restore(key, old):
    if old is _MISSING:
        del di[key]
    else:
        di[key] = old


@pytest.fixture
def components_root(tmp_path):
    old = _swap("config", {"COMPONENT_PATH": str(tmp_path)})
    yield tmp_path
    _restore("config", old)


class FakePipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=["image"])


@pytest.fixture
def fake_pipeline():
    return FakePipeline()
