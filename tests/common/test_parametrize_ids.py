"""Exercise the public pytest hook through real collection."""
from enum import IntEnum

import pytest

from srsran_cupy.channel_coding.ldpc import BaseGraph
from srsran_cupy.modulation import ModulationScheme


@pytest.mark.parametrize("value", [ModulationScheme.PI_2_BPSK, BaseGraph.BG1, 1])
def test_automatic_parameter_id(value, request):
    expected = {ModulationScheme: "ModulationScheme.PI_2_BPSK", BaseGraph: "BaseGraph.BG1", int: "1"}
    assert request.node.callspec.id == expected[type(value)]


@pytest.mark.parametrize("scheme", [pytest.param(ModulationScheme.QPSK, id="explicit")])
def test_explicit_id_and_unrelated_enum(scheme, request):
    assert request.node.callspec.id == "explicit"
    other = IntEnum("ModulationScheme", {"QPSK": scheme.value})
    assert request.node.ihook.pytest_make_parametrize_id(
        config=request.config, val=other.QPSK, argname="scheme"
    ) is None
