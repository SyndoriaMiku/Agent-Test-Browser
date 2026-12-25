import pytest

from game_agent.config import Settings, load_settings

def test_defaults():
    s = load_settings(env={})
    assert s.viewport_width == 1280
    assert s.viewport_height == 720
    assert s.confidence_threshold == 0.55
    assert "left" in s.allowed_buttons

def test_env_override():
    s = load_settings(env={"GAME_AGENT_VIEWPORT_WIDTH": "1920",
                           "GAME_AGENT_CONFIDENCE_THRESHOLD": "0.8"})
    assert s.viewport_width == 1920
    assert s.confidence_threshold == 0.8

def test_settings_is_frozen():
    s = Settings()
    try:
        s.viewport_width = 100  # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("Settings must be immutable")

@pytest.mark.parametrize("raw", ["nan", "inf", "-inf"])
def test_non_finite_float_override_rejected(raw):
    with pytest.raises(ValueError, match="confidence_threshold"):
        load_settings(env={"GAME_AGENT_CONFIDENCE_THRESHOLD": raw})

def test_out_of_range_confidence_threshold_rejected():
    with pytest.raises(ValueError, match="confidence_threshold"):
        load_settings(env={"GAME_AGENT_CONFIDENCE_THRESHOLD": "1.5"})


def test_random_delay_bounds_override():
    settings = load_settings(env={"GAME_AGENT_MODEL_DELAY_MIN_S": "1800",
                                 "GAME_AGENT_MODEL_DELAY_MAX_S": "1920"})
    assert settings.model_delay_min_s == 1800.0
    assert settings.model_delay_max_s == 1920.0


@pytest.mark.parametrize("env", [
    {"GAME_AGENT_MODEL_DELAY_MIN_S": "-1"},
    {"GAME_AGENT_MODEL_DELAY_MIN_S": "20", "GAME_AGENT_MODEL_DELAY_MAX_S": "10"},
    {"GAME_AGENT_MODEL_DELAY_MAX_S": "inf"},
])
def test_invalid_random_delay_bounds_rejected(env):
    with pytest.raises(ValueError, match="model_delay"):
        load_settings(env=env)
