import pytest
from matplotlib.animation import FuncAnimation

from mlscratch import render
from mlscratch.__main__ import main
from mlscratch.registry import SIMULATIONS


def test_list_prints_every_animation(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SIMULATIONS)


def test_unknown_name_exits_2_with_choices(capsys):
    assert main(["render", "nope"]) == 2
    err = capsys.readouterr().err
    assert "nope" in err and "mlp" in err


@pytest.mark.parametrize("name", list(SIMULATIONS))
def test_every_animation_builds_fast(name):
    anim = SIMULATIONS[name].build(True)
    assert isinstance(anim, FuncAnimation)


def test_render_one_fast_writes_mp4(tmp_path):
    assert main(["render", "kmeans", "--fast", "--out", str(tmp_path)]) == 0
    out = tmp_path / "kmeans.mp4"
    assert out.exists() and out.stat().st_size > 0


def test_save_rejects_wrong_suffix(tmp_path):
    anim = SIMULATIONS["diffusion"].build(True)
    with pytest.raises(ValueError, match="mp4"):
        render.save(anim, tmp_path / "x.gif")


def test_save_rejects_non_animation(tmp_path):
    with pytest.raises(TypeError):
        render.save(object(), tmp_path / "x.mp4")


def test_save_rejects_bad_fps(tmp_path):
    anim = SIMULATIONS["diffusion"].build(True)
    with pytest.raises(ValueError, match="fps"):
        render.save(anim, tmp_path / "x.mp4", fps=0)
