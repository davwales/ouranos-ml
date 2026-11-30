from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from ouranos_ml.features.images.animate_images.service import handle, open_stream
from tests.ouranos_ml.shared.factories.images_factories import (
    LLM_MODELS,
    PNG_B64,
    VIDEO_MODEL,
    make_animate_images_request,
    make_swarmui_client,
    make_video_model_description,
    use_llm_backend,
)

GET_CLIENT = "ouranos_ml.features.images.generation.get_swarmui_client"
GET_SETTINGS = "ouranos_ml.features.images.generation.get_settings"


def _settings() -> MagicMock:
    settings = MagicMock()
    settings.swarmui_default_model = "flux-2-klein-9b"
    settings.swarmui_generation_timeout_seconds = 600.0
    return settings


def _sent_payload(client: MagicMock) -> dict:
    return client.open_generation.await_args.args[1]


@pytest.mark.asyncio
async def test_handle_when_animation_succeeds_should_hand_untouched_image_to_video_model():
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())
    request = make_animate_images_request(frames=49, fps=24, steps=20, cfg_scale=3.5, seed=7, negative_prompt="blur")

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        response = await handle(request)

    # Assert
    payload = _sent_payload(client)
    assert payload["initimage"] == request.image
    assert payload["initimagecreativity"] == 0
    assert (payload["width"], payload["height"]) == (1184, 880)
    assert payload["videomodel"] == VIDEO_MODEL
    assert (payload["videoframes"], payload["videofps"]) == (49, 24)
    assert (payload["videosteps"], payload["videocfg"]) == (20, 3.5)
    assert (payload["prompt"], payload["negativeprompt"], payload["seed"]) == ("the fox looks around", "blur", 7)
    assert response.model == VIDEO_MODEL
    assert response.data[0].b64_json == PNG_B64


@pytest.mark.asyncio
async def test_handle_when_video_steps_given_should_not_set_image_model_sampling():
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())
    request = make_animate_images_request(steps=30, cfg_scale=5)

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        await handle(request)

    # Assert
    payload = _sent_payload(client)
    assert (payload["steps"], payload["cfgscale"]) == (10, 1.0)
    assert (payload["videosteps"], payload["videocfg"]) == (30, 5)


@pytest.mark.asyncio
async def test_handle_when_save_false_should_not_save_and_forward_raw_params():
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())
    request = make_animate_images_request(save=False, params={"videoboomerang": True})

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        await handle(request)

    # Assert
    payload = _sent_payload(client)
    assert payload["donotsave"] is True
    assert payload["videoboomerang"] is True


@pytest.mark.asyncio
async def test_open_stream_when_animation_succeeds_should_stream_generation_events():
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())
    request = make_animate_images_request(stream=True)

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        events = [event async for event in await open_stream(request)]

    # Assert
    assert _sent_payload(client)["videomodel"] == VIDEO_MODEL
    assert events[-1].type == "image_generation.done"
    assert events[-1].model == VIDEO_MODEL


@pytest.mark.asyncio
async def test_handle_when_llm_has_loaded_models_should_unload_them_before_generating(llm_backend):
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())
    llm_requests_before_swarmui: list[int] = []

    async def new_session() -> str:
        llm_requests_before_swarmui.append(len(llm_backend))
        return "session-1"

    client.new_session = AsyncMock(side_effect=new_session)

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        await handle(make_animate_images_request())

    # Assert
    assert [(request.method, str(request.url)) for request in llm_backend] == [
        ("GET", "http://localhost:11434/models"),
        ("POST", "http://localhost:11434/models/unload"),
    ]
    assert llm_backend[1].content == b'{"model":"chat"}'
    assert llm_requests_before_swarmui == [2]


@pytest.mark.asyncio
async def test_open_stream_when_llm_has_loaded_models_should_unload_them(llm_backend):
    # Arrange
    client = make_swarmui_client(video_model=make_video_model_description())

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        await open_stream(make_animate_images_request(stream=True))

    # Assert
    assert [request.url.path for request in llm_backend] == ["/models", "/models/unload"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "respond",
    [
        lambda request: httpx.Response(404, json={"error": "not found"}),
        lambda request: httpx.Response(200, json={"models": []}),
        lambda request: httpx.Response(200, json={"data": [{"id": "chat"}]}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")),
    ],
    ids=["no-route", "other-shape", "no-status", "not-json", "unreachable"],
)
async def test_handle_when_llm_backend_cannot_unload_should_still_animate(monkeypatch, respond):
    # Arrange
    use_llm_backend(monkeypatch, respond)
    client = make_swarmui_client(video_model=make_video_model_description())

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        response = await handle(make_animate_images_request())

    # Assert
    assert response.data[0].b64_json == PNG_B64


@pytest.mark.asyncio
async def test_handle_when_unload_is_refused_should_still_animate(monkeypatch):
    # Arrange
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/models":
            return httpx.Response(200, json={"data": LLM_MODELS})
        return httpx.Response(400, json={"error": {"message": "model is not running"}})

    use_llm_backend(monkeypatch, respond)
    client = make_swarmui_client(video_model=make_video_model_description())

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        response = await handle(make_animate_images_request())

    # Assert
    assert response.data[0].b64_json == PNG_B64
