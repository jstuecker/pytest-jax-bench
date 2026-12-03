"""SVG export supports both current and legacy jaxlib HLO namespaces."""
from types import SimpleNamespace
import jax
import jax.numpy as jnp
from jaxlib import xla_client
import pytest
from pytest_jax_bench.utils import hlo_to_svg_text


@pytest.mark.parametrize('legacy', [False, True])
def test_graph_export_namespace(monkeypatch, legacy):
    compiled = jax.jit(lambda x: x + 1).lower(jnp.ones(4)).compile()
    if legacy and hasattr(xla_client, 'hlo'):
        helpers = xla_client.hlo
        monkeypatch.setattr(xla_client, '_xla', SimpleNamespace(
            hlo_module_from_text=helpers.hlo_module_from_text,
            hlo_module_to_dot_graph=helpers.hlo_module_to_dot_graph))
        monkeypatch.delattr(xla_client, 'hlo')
    svg = hlo_to_svg_text(compiled.as_text())
    assert '<svg' in svg and '</svg>' in svg
