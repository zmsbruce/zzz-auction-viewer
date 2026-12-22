"""Reuse deterministic rectangle counts only, never a previous random draw."""

from random import Random
from unittest.mock import patch

import numpy as np
import pytest

from valuation import ordered
from valuation.work import Cancelled, obsolete


def cover(mask=4, target=3, ratio=.5, **kwargs):
    # Fill the two cells before a known rectangle with one domino or two squares.
    shapes = np.zeros((5, len(ordered.SHAPES)))
    shapes[2, ordered.SHAPES.index((1, 1))] = 1
    shapes[3, ordered.SHAPES.index((2, 1))] = 1
    return ordered.Completions(mask, 1, shapes, np.array([0,0,ratio,1-ratio,0]),
                               120-mask.bit_count(), target, **kwargs)


def draws(table, seed):
    probabilities = table.distribution(np.array([1,2]), np.array([.5,.5]))
    rng = Random(seed)
    return [table.sample([3] if rng.random() < probabilities[0] else [2,2], rng)
            for _ in range(32)]


def test_cache_hit_and_seed_parity():
    with patch.object(ordered, "_last_partition", None):
        a = cover()
        original = draws(a, 10)
        assert a.options and a.length_cdf
        with patch.object(ordered.Completions, "_partition", side_effect=AssertionError):
            b = cover()
        assert b.paths is a.paths and b.root is a.root
        assert not b.options and not b.length_cdf
        assert not b.root.flags.writeable
        assert all(not array.flags.writeable for _, array in b.paths.values())
        with pytest.raises(TypeError):
            b.paths[0] = ()
        assert draws(b, 10) == original
        other = draws(b, 11)
        assert other != original
        ordered._last_partition = None
        assert draws(cover(), 11) == other


def test_cache_key_and_eviction():
    a = cover()
    b = cover(ratio=.75)
    assert b.paths is not a.paths and not np.array_equal(a.root, b.root)
    c = cover(mask=2)
    assert c.minimum == 2 and c.paths is not b.paths
    d = cover(target=4)
    assert d.paths is not c.paths and d.minimum == 2
    assert cover().paths is not a.paths


def test_same_marker_different_compatible_shapes():
    square = ordered.SHAPES.index((1,1))
    a = cover(required=1, compatible=lambda s,bits: True)
    b = cover(required=1, compatible=lambda s,bits: not bits & 1 or s == square)
    assert a.minimum == 1 and b.minimum == 2
    assert a.paths is not b.paths
    c = cover(required=1, compatible=lambda s,bits: s == square or not bits & 1)
    assert c.paths is b.paths


def test_oversized_failed_or_cancelled_board_is_not_published():
    with patch.object(ordered, "_last_partition", None):
        with patch.object(ordered, "_PARTITION_BYTES", 1):
            assert cover().minimum == 1
            assert ordered._last_partition is None
        with pytest.raises(ValueError):
            cover(compatible=lambda *args: False)
        assert ordered._last_partition is None
        token = obsolete.set(lambda: True)
        try:
            with pytest.raises(Cancelled):
                cover()
        finally:
            obsolete.reset(token)
        assert ordered._last_partition is None
