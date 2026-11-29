import pytest

from pydantic import ValidationError
from tests.ouranos_ml.shared.factories.images_factories import make_animate_images_request, make_image_b64


def test_animate_images_request_when_data_url_given_should_store_bare_base64():
    # Arrange
    image = make_image_b64()

    # Act
    request = make_animate_images_request(image=f"data:image/png;base64,{image}")

    # Assert
    assert request.image == image


def test_animate_images_request_when_only_required_fields_should_default_to_webp():
    # Act
    request = make_animate_images_request()

    # Assert
    assert request.output_format == "webp"
    assert (request.frames, request.fps, request.steps, request.cfg_scale) == (None, None, None, None)


@pytest.mark.parametrize("image", ["", "not base64!", "aGVsbG8gd29ybGQ=", make_image_b64(image_format="GIF")])
def test_animate_images_request_when_image_unreadable_should_raise(image):
    # Act & Assert
    with pytest.raises(ValidationError, match="image"):
        make_animate_images_request(image=image)


@pytest.mark.parametrize(
    "overrides",
    [{"model": ""}, {"prompt": ""}, {"frames": 0}, {"fps": 0}, {"fps": 61}, {"output_format": "h264-mp4"}],
)
def test_animate_images_request_when_field_invalid_should_raise(overrides):
    # Act & Assert
    with pytest.raises(ValidationError):
        make_animate_images_request(**overrides)


def test_animate_images_request_when_model_missing_should_raise():
    # Act & Assert
    with pytest.raises(ValidationError, match="model"):
        make_animate_images_request(model=None)
