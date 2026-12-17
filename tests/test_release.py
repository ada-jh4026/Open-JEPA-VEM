from pathlib import Path
import json
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def test_assets():
    png = list((ROOT / "assets/figures").glob("*.png"))
    gif = list((ROOT / "assets/gifs").glob("*.gif"))
    assert len(png) == 5 and len(gif) == 3
    for p in png + gif:
        assert p.relative_to(ROOT).as_posix() in (ROOT / "README.md").read_text(encoding="utf-8")
        with Image.open(p) as im:
            if p in png:
                assert im.info["dpi"] == pytest.approx((300, 300), abs=.01)
            else:
                assert p.stat().st_size < 8_000_000 and im.n_frames > 1


def test_release_metrics():
    for path in (ROOT / "results").rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name.startswith("pomdp_mujoco_closedloop") or path.name.startswith("blind45_49_clean"):
            for record in data.values():
                rates = [row["sr"] for row in record["per_task"]]
                assert len(rates) == 10
                assert sum(rates)/len(rates) == pytest.approx(record["overall_macro_sr"])
        if path.name in {"dynamic_pomdp_results.json", "blind45_49_dynamic_results.json"}:
            for group in data.values():
                for row in group.values():
                    assert row["wins"]/row["total"] == pytest.approx(row["overall_sr"])
                    assert sum(row["per_task"].values())/10 == pytest.approx(row["overall_sr"])
