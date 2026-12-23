import torch
from torch import nn

from activemopt.decoder import LocationDecoder
from activemopt.model import ActiveMoPT, MLP
from activemopt.prompts import PromptEncoder


class TinyLocalizer(ActiveMoPT):
    """Use precomputed features in place of the frozen vision and text encoders."""

    def __init__(self):
        nn.Module.__init__(self)
        self.language_encoder = nn.Identity()
        self.prompt_encoder = PromptEncoder(256)
        self.transform_query = LocationDecoder()
        self.transform_new_query = LocationDecoder()
        self.transformer = LocationDecoder()
        self.class_embed = nn.Linear(256, 2)
        self.bbox_embed = MLP(256, 256, 4, 3)

    def encode(self, features):
        mask = torch.zeros(len(features), 2, 2, dtype=torch.bool)
        return features, mask, torch.zeros_like(features)


def test_auxiliary_supervision():
    torch.manual_seed(22)
    model = TinyLocalizer()
    model.train_stage("adapt")
    inputs = (
        torch.randn(2, 3, 256, 2, 2),
        torch.randn(2, 256, 2, 2),
        torch.randn(2, 256),
        torch.rand(2, 1, 2),
        torch.rand(2, 1, 4),
    )
    first, final = model(*inputs)
    assert "aux_outputs" not in first
    layers = final["aux_outputs"]
    assert len(layers) == 5
    model.eval()
    with torch.no_grad():
        first, final = model(*inputs)
        assert "aux_outputs" not in first and "aux_outputs" not in final
        reference = model.decode(model.encode(inputs[1]), final["query"], auxiliary=True)
        for key in ("boxes", "logits", "box", "state"):
            torch.testing.assert_close(final[key], reference[key], rtol=0, atol=0)
