import json

import pytest
import torch
from PIL import Image

from activemopt.checkpoints import load_weights
from activemopt.data import GeoDataset, export_manifest


def sample(root):
    rows = []
    for scene in ("a", "b"):
        sat = f"{scene}.jpg"
        Image.new("RGB", (12, 12)).save(root / sat)
        for view in (1, 54):
            name = f"image-{view:02}.jpeg"
            Image.new("RGB", (6, 12)).save(root / name)
            annotation = dict(
                drone_point=[0.2, 0.4],
                drone_box=[0.2, 0.4, 0.1, 0.1],
                satellite_box=[0.5, 0.5, 0.3, 0.3],
                drone_sentence="tower",
            )
            rows.append(
                dict(
                    satellite_image_path=sat,
                    drone_image_path=name,
                    annotations=[annotation] if view == 54 else [],
                )
            )
    (root / "train_MoP.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return GeoDataset(root, "mop", "train", "P")


def test_unannotated_views_and_prompts(tmp_path):
    data = sample(tmp_path)
    assert data.audit() == dict(scenes=2, episodes=2, images=4)
    key, e, target = data[0]
    assert key == "1:0" and e.first == 53 and e.candidates((53,)) == [0]
    assert not e.images.cache
    assert e.text == "" and e.box.tolist() == [-1] * 4
    assert torch.allclose(target, torch.tensor([0.5, 0.5, 0.3, 0.3]))
    assert e.inputs((53,))[0].shape == (1, 1, 3, 512, 512)
    assert set(e.images.cache) == {53}
    export_manifest(data, tmp_path / "test_MoP.jsonl")
    assert GeoDataset(tmp_path, "mop", "test", "PBL")[0][1].text == "tower"


def test_test_only(tmp_path):
    for split, mode in [("train", "PB"), ("test", "PBL")]:
        with pytest.raises(ValueError, match="test-only"):
            GeoDataset(tmp_path, "activegeo", split, mode)


def test_checkpoint_coverage(tmp_path):
    m = torch.nn.Module()
    m.transform_query = torch.nn.Linear(2, 2)
    m.transform_new_query = torch.nn.Linear(2, 2)
    m.policy_stop_head = torch.nn.Linear(2, 1)
    path = tmp_path / "model.pt"
    torch.save(
        {k: v for k, v in m.state_dict().items() if k.startswith("transform_query.")},
        path,
    )
    load_weights(m, path, "mopt")
    assert torch.equal(m.transform_query.weight, m.transform_new_query.weight)
    with pytest.raises(ValueError, match="Incomplete"):
        load_weights(m, path, "policy")


def test_existing_evaluation_is_preserved(tmp_path):
    from argparse import Namespace
    from activemopt.__main__ import run

    existing = tmp_path / "metrics.json"
    existing.write_text('{"episodes": 17447}')
    with pytest.raises(FileExistsError, match="Evaluation output already exists"):
        run(Namespace(command="evaluate", limit=2, seed=11, output=tmp_path))
    assert existing.read_text() == '{"episodes": 17447}'
