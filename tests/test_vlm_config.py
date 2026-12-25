import dataclasses
import pytest
from game_agent import vlm
from game_agent.vlm import VLMConfig, load_vlm_config

def test_defaults():
    c = load_vlm_config(env={})
    assert c.base_url == "https://integrate.api.nvidia.com/v1"
    assert c.model is None and c.api_key is None
    assert (c.timeout_s, c.max_tokens, c.temperature) == (60.0, 512, 0.0)

def test_env_override():
    c = load_vlm_config(env={"NVIDIA_API_KEY": "k", "NVIDIA_MODEL": "m",
                             "NVIDIA_BASE_URL": "http://x/v1", "NVIDIA_MAX_TOKENS": "256",
                             "NVIDIA_TEMPERATURE": "0.2", "NVIDIA_TIMEOUT_S": "5"})
    assert (c.api_key, c.model, c.base_url) == ("k", "m", "http://x/v1")
    assert (c.max_tokens, c.temperature, c.timeout_s) == (256, 0.2, 5.0)

def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        load_vlm_config(env={}).model = "x"  # type: ignore[misc]

def test_env_arg_is_the_only_source(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "from-process")
    assert load_vlm_config(env={}).api_key is None

def test_none_reads_process_env(monkeypatch):
    monkeypatch.setattr(vlm, "dotenv_values", lambda *a, **k: {})  # ignore any real .env
    monkeypatch.setenv("NVIDIA_MODEL", "from-process")
    assert load_vlm_config().model == "from-process"


def test_openai_profile_uses_openai_default_and_falls_back_key_and_model():
    config = load_vlm_config(
        env={
            "OPENAI_BASE_URL": "https://compatible.example/v1",
            "NVIDIA_API_KEY": "legacy-key",
            "NVIDIA_MODEL": "legacy-model",
            "NVIDIA_BASE_URL": "https://nvidia.example/v1",
        }
    )
    assert config.api_key == "legacy-key"
    assert config.model == "legacy-model"
    assert config.base_url == "https://compatible.example/v1"


def test_openai_profile_defaults_to_openai_url_not_nvidia_url():
    config = load_vlm_config(
        env={"OPENAI_API_KEY": "openai-key", "NVIDIA_BASE_URL": "https://nvidia.example/v1"}
    )
    assert config.base_url == "https://api.openai.com/v1"


def test_gui_model_and_key_overrides_preserve_legacy_nvidia_endpoint():
    config = load_vlm_config(
        env={"NVIDIA_API_KEY": "legacy-key", "NVIDIA_MODEL": "legacy-model"},
        api_key="gui-key",
        model="gui-model",
    )
    assert config.api_key == "gui-key"
    assert config.model == "gui-model"
    assert config.base_url == "https://integrate.api.nvidia.com/v1"


def test_gui_model_override_alone_does_not_send_nvidia_key_to_openai():
    config = load_vlm_config(
        env={
            "NVIDIA_API_KEY": "legacy-key",
            "NVIDIA_MODEL": "legacy-model",
            "NVIDIA_BASE_URL": "https://nvidia.example/v1",
        },
        model="gui-model",
    )
    assert config.api_key == "legacy-key"
    assert config.model == "gui-model"
    assert config.base_url == "https://nvidia.example/v1"


def test_gui_overrides_alone_still_use_openai_default():
    config = load_vlm_config(env={}, api_key="gui-key", model="gui-model")
    assert config.api_key == "gui-key"
    assert config.model == "gui-model"
    assert config.base_url == "https://api.openai.com/v1"


def test_openai_values_take_precedence_and_gui_overrides_fields():
    config = load_vlm_config(
        env={
            "OPENAI_API_KEY": "env-key",
            "OPENAI_MODEL": "env-model",
            "OPENAI_BASE_URL": "https://env.example/v1",
            "NVIDIA_API_KEY": "legacy-key",
            "NVIDIA_MODEL": "legacy-model",
        },
        api_key="gui-key",
        model="gui-model",
    )
    assert (config.api_key, config.model) == ("gui-key", "gui-model")
    assert config.base_url == "https://env.example/v1"


def test_openai_request_options_take_precedence():
    config = load_vlm_config(
        env={"OPENAI_API_KEY": "k", "OPENAI_TIMEOUT_S": "3",
             "NVIDIA_TIMEOUT_S": "7", "OPENAI_MAX_TOKENS": "100"}
    )
    assert config.timeout_s == 3.0 and config.max_tokens == 100
