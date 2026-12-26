"""LoRA on small layers, and log entries whose JSON is known."""

import copy
import json
import re

import pytest
import torch
from torch import nn

from nlplabs import finetuning as f


def test_every_value_of_the_answer_can_be_found_in_the_entry():
    for text, answer in f.entries(list(f.LAYOUTS), 200, seed=0):
        assert answer["service"] in text
        assert any(name in text for name in f.LEVELS[answer["level"]])
        assert answer["time"][-5:] in text
        assert answer["code"] is None or str(answer["code"]) in text
        assert answer["seconds"] is None or str(answer["seconds"]) in text


def test_training_shows_none_of_the_tested_services():
    names = {answer["service"] for _, answer in f.entries(["plain"], 400, seed=0, services=f.TRAINING_SERVICES)}
    assert len(names) == 40
    assert not names & set(f.SERVICES)


def test_other_ways_of_writing_the_time_change_nothing_else():
    plain = f.entries(list(f.LAYOUTS)[:3], 36, seed=0)
    varied = f.entries(list(f.LAYOUTS)[:3], 36, seed=0, vary_time=True)
    assert [answer for _, answer in plain] == [answer for _, answer in varied]
    time = re.compile(r"2026-\d\d-\d\d[ T]\d\d:\d\d|\d\d\.\d\d\.2026 \d\d:\d\d")
    assert [time.sub("", text) for text, _ in plain] == [time.sub("", text) for text, _ in varied]
    assert sum("T" in time.search(text).group() for text, _ in varied) == 12
    assert not any("T" in time.search(text).group() for text, _ in plain)


def test_an_exact_copy_of_the_answer_is_right_in_every_field():
    _, answer = f.entries(["plain"], 1, seed=0)[0]
    assert all(f.right_fields(json.dumps(answer), answer).values())
    assert all(f.right_fields(f"Here it is:\n```json\n{json.dumps(answer)}\n```", answer).values())


def test_a_number_written_as_text_is_wrong():
    _, answer = next(pair for pair in f.entries(["plain"], 20, seed=0) if pair[1]["code"])
    marks = f.right_fields(json.dumps({**answer, "code": str(answer["code"])}), answer)
    assert marks == {"time": True, "level": True, "service": True, "code": False, "seconds": True}


@pytest.mark.parametrize("reply", ["", "no JSON here", '{"time": ', "[1, 2]"])
def test_replies_without_an_object(reply):
    assert f.read_json(reply) is None


def test_lora_changes_nothing_at_the_start_and_after_forgetting():
    torch.manual_seed(0)
    layer, x = nn.Linear(6, 4), torch.randn(5, 6)
    lora = f.LoRA(copy.deepcopy(layer), rank=2)
    torch.testing.assert_close(lora(x), layer(x))
    nn.init.normal_(lora.b)
    assert not torch.allclose(lora(x), layer(x))
    lora.forget()
    torch.testing.assert_close(lora(x), layer(x))


def test_only_the_chosen_layers_are_trained():
    class Small(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj = nn.Linear(8, 8), nn.Linear(8, 8)

        def forward(self, x):
            return self.k_proj(self.q_proj(x))

    torch.manual_seed(0)
    model = Small()
    before = copy.deepcopy(model.state_dict())
    f.add_lora(model, rank=2)
    assert f.trainable(model) == (2 * 2 * 8, 2 * 72 + 2 * 2 * 8)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], 0.1)
    for _ in range(5):
        optimizer.zero_grad()
        (model(torch.randn(16, 8)) - 1).pow(2).mean().backward()
        optimizer.step()
    torch.testing.assert_close(model.q_proj.base.weight, before["q_proj.weight"])
    torch.testing.assert_close(model.k_proj.weight, before["k_proj.weight"])
    assert model.q_proj.b.abs().sum() > 0
    f.forget(model)
    assert model.q_proj.b.abs().sum() == 0
