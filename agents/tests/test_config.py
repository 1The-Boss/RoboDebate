import pytest

from agents import config


def test_load_config_parses_log_enabled_boolean():
    assert config.load_config(env={"LOG_ENABLED": "false"}).logging_enabled is False
    assert config.load_config(env={"LOG_ENABLED": "yes"}).logging_enabled is True


def test_load_config_rejects_invalid_log_enabled_value():
    with pytest.raises(ValueError, match="LOG_ENABLED=.*not a valid boolean"):
        config.load_config(env={"LOG_ENABLED": "sometimes"})
