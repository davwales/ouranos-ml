from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ouranos_ml.features.images.animate_images.service import handle, open_stream
from tests.ouranos_ml.shared.factories.images_factories import (
    PNG_B64,
    VIDEO_MODEL,
    make_animate_images_request,
    make_swarmui_client,
    make_video_model_description,
)
from tests.ouranos_ml.shared.factories.single_machine_factories import enable_single_machine_mode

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
async def test_handle_when_single_machine_mode_should_unload_the_other_models_before_generating(monkeypatch):
    # Arrange
    unloaded = enable_single_machine_mode(monkeypatch)
    client = make_swarmui_client(video_model=make_video_model_description())
    unloaded_before_swarmui: list[list[str]] = []

    async def new_session() -> str:
        unloaded_before_swarmui.append(list(unloaded))
        return "session-1"

    client.new_session = AsyncMock(side_effect=new_session)

    # Act
    with patch(GET_CLIENT, return_value=client), patch(GET_SETTINGS, return_value=_settings()):
        await handle(make_animate_images_request())

    # Assert
    assert unloaded_before_swarmui == [["text", "swarmui"]]
