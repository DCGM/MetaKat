from types import SimpleNamespace

import pytest

from metakat.chapter.engines.core.chapter_extraction.openrouter_guard import GuardedOpenRouterClient
from metakat.common.vlm.client import VLMConfig, VLMPrompt, VLMResponseError


@pytest.mark.parametrize(("finish", "attempts"), [("length", 1), ("stop", 2)])
def test_paid_failure_limit_persists_across_clients(tmp_path, finish, attempts):
    sent = []

    def create(**request):
        sent.append(request)
        message = SimpleNamespace(content="incomplete JSON", refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)])

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    config = VLMConfig(api_url="https://openrouter.ai/api/v1", model="luna", api_key="fixture", max_attempts=3)
    file = tmp_path / "guard.json"
    for _ in range(attempts):
        with pytest.raises(VLMResponseError):
            GuardedOpenRouterClient(config, sdk, file).request([VLMPrompt("user", "OCR")])
    with pytest.raises(RuntimeError, match="blocked"):
        GuardedOpenRouterClient(config, sdk, file).request([VLMPrompt("user", "OCR")])
    assert len(sent) == attempts


def test_output_limit_blocks_responses_api_even_with_valid_json(tmp_path):
    sent = []

    def create(**request):
        sent.append(request)
        return SimpleNamespace(
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            output_text='{"entries": []}',
        )

    sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
    config = VLMConfig(api_url="https://openrouter.ai/api/v1", model="luna", api_key="fixture", api="responses")
    client = GuardedOpenRouterClient(config, sdk, tmp_path / "guard.json")
    with pytest.raises(VLMResponseError, match="max_output_tokens"):
        client.request([VLMPrompt("user", "OCR")])
    with pytest.raises(RuntimeError, match="blocked"):
        client.request([VLMPrompt("user", "OCR")])
    assert len(sent) == 1
