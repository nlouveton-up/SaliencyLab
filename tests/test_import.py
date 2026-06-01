"""Vérification minimale que le package s'importe correctement."""

from pySaliencyMap import pySaliencyMap, pySaliencyMapDefs


def test_import_class():
    assert pySaliencyMap is not None


def test_import_defs():
    assert hasattr(pySaliencyMapDefs, "weight_intensity")
    assert hasattr(pySaliencyMapDefs, "weight_color")
    assert hasattr(pySaliencyMapDefs, "weight_orientation")
    assert hasattr(pySaliencyMapDefs, "weight_motion")


def test_weights_sum_to_one():
    total = (
        pySaliencyMapDefs.weight_intensity
        + pySaliencyMapDefs.weight_color
        + pySaliencyMapDefs.weight_orientation
        + pySaliencyMapDefs.weight_motion
    )
    assert abs(total - 1.0) < 1e-9, f"Les poids doivent sommer à 1.0, obtenu {total}"


def test_instantiation():
    sm = pySaliencyMap(320, 240)
    assert sm.width == 320
    assert sm.height == 240
    assert sm.prev_frame is None
    assert sm.SM is None
