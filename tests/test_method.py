import torch

from activemopt import Episode, predict


class ExamplePolicy:
    def __init__(self):
        self.stop = torch.tensor([-1.0], requires_grad=True)

    def __call__(self, views, *args):
        x = views[0, -1].item()
        return None, dict(box=torch.tensor([[x, 0.5, 0.2, 0.2]]))

    def policy(self, result, history, available):
        scores = torch.arange(54).float()[None]
        return self.stop, scores.masked_fill(
            ~available.scatter(1, history, False), -torch.inf
        )


def test_closed_loop():
    torch.manual_seed(0)
    model = ExamplePolicy()
    episode = Episode(
        {0: torch.tensor(0.1), 2: torch.tensor(0.5), 3: torch.tensor(0.9)},
        0,
        torch.zeros(1),
        "house",
    )
    assert predict(model, episode)[0] == (0, 3, 2)


def test_prompt_update():
    from activemopt.decoder import LocationDecoder
    from activemopt.prompts import PromptEncoder

    torch.set_num_threads(1)
    tokens = PromptEncoder(256)(
        torch.rand(1, 256), torch.rand(1, 1, 2), torch.rand(1, 1, 4)
    )
    decoder = LocationDecoder().eval()
    features = torch.rand(1, 256, 2, 2)
    mask = torch.zeros(1, 2, 2, dtype=torch.bool)
    state = decoder(features, mask, tokens, torch.zeros_like(features))
    assert state.shape == (1, 4, 256)
    assert torch.isfinite(state).all()


def test_episode_iou_clips_to_image():
    from activemopt.episodes import episode_iou

    boxes = torch.tensor([[0.0, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0]])
    targets = torch.tensor([[0.25, 0.5, 0.5, 1.0], [1.0, 0.5, 1.0, 1.0]])
    torch.testing.assert_close(episode_iou(boxes, targets), torch.tensor([1.0, 0.5]))
