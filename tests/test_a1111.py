"""Offline wire tests for ControlNet model-name handling.

Forge keys its ``controlnet_filename_dict`` by the exact string from
``/controlnet/model_list``, which includes a ``[hash]`` suffix.  Stripping it
makes the extension raise ``KeyError`` internally; Forge swallows the exception
and samples without ControlNet, so the bug is invisible over HTTP.  These tests
pin the fixed contract: the client lists raw names, and a user-supplied bare
name is resolved back to the server's hashed spelling before it is sent.
"""

from __future__ import annotations

import pytest

from spz_tex.a1111 import A1111Client, A1111Error

SERVER_MODEL = "control_v11f1p_sd15_depth [cfd03158]"


class _CannedModels(A1111Client):
    """Client whose discovery endpoint returns a fixed ControlNet model list."""

    def __init__(self, models: list[str]) -> None:
        super().__init__("http://test")
        self.models = models

    def _get_json(self, path: str, timeout: float | None = None) -> object:
        assert path == "/controlnet/model_list"
        return {"model_list": self.models}


def test_list_controlnet_models_keeps_the_hash_suffix():
    with _CannedModels(["None", SERVER_MODEL]) as client:
        assert client.list_controlnet_models() == [SERVER_MODEL]


def test_pick_depth_controlnet_returns_the_hashed_server_name():
    with _CannedModels(["None", SERVER_MODEL]) as client:
        assert client.pick_depth_controlnet() == SERVER_MODEL


@pytest.mark.parametrize(
    "preferred",
    [
        "control_v11f1p_sd15_depth",  # bare, as the user would type it
        "control_v11f1p_sd15_depth [cfd03158]",  # already exact
        "control_v11f1p_sd15_depth [deadbeef]",  # stale/foreign hash
    ],
)
def test_pick_depth_controlnet_resolves_to_the_server_spelling(preferred: str):
    with _CannedModels(["None", SERVER_MODEL]) as client:
        assert client.pick_depth_controlnet(preferred) == SERVER_MODEL


def test_pick_depth_controlnet_passes_unknown_names_through():
    with _CannedModels(["None", SERVER_MODEL]) as client:
        assert client.pick_depth_controlnet("not_a_model") == "not_a_model"


class _UnreachableList(_CannedModels):
    def _get_json(self, path: str, timeout: float | None = None) -> object:
        raise A1111Error("model list unavailable")


def test_pick_depth_controlnet_survives_a_missing_model_list():
    with _UnreachableList([]) as client:
        assert client.pick_depth_controlnet("depth_model") == "depth_model"
