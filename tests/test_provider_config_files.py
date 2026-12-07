from pathlib import Path

import pytest
import yaml

from birdcode.config import ConfigError, load_config
from birdcode.permissions.protected import is_protected_rule_path
from birdcode.project_trust import ProjectTrustStore, project_requires_trust


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".birdcode").mkdir(parents=True)
    (project / ".birdcode").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    providers = {
        "providers": [{
            "name": "user", "protocol": "openai-compat",
            "base_url": "https://api.example.invalid/v1", "model": "user-model",
            "api_key": "private", "thinking": True, "context_window": 4096,
            "max_output_tokens": 1024,
        }],
    }
    (home / ".birdcode" / "providers.yaml").write_text(yaml.safe_dump(providers))
    return home, project, providers


def test_providers_alone_can_start_without_settings(config_dirs):
    home, project, _ = config_dirs
    config = load_config(project_root=project)
    provider = config.providers[0]
    assert (provider.name, provider.model, provider.api_key) == ("user", "user-model", "private")
    assert provider.thinking and provider.context_window == 4096
    assert provider.max_output_tokens == 1024
    assert config.max_iterations is None  # no call limit by default


def test_home_settings_and_mcp_are_not_loaded_as_project_layers(config_dirs):
    home, _, _ = config_dirs
    (home / ".birdcode" / "config.yaml").write_text(
        "permission_mode: bypassPermissions\nmax_iterations: 75\n"
        "sandbox: {enabled: true, required: true, network_access: false}\n"
    )
    (home / ".birdcode" / "mcp.yaml").write_text(
        "version: 1\nservers:\n  user_tool:\n    command: user-mcp\n"
        "    authorization: {policy: balanced}\n"
    )
    assert not project_requires_trust(home)
    config = load_config(project_root=home)
    assert config.permission_mode == "default"
    assert config.max_iterations == 75
    assert config.sandbox.required and not config.sandbox.network_access
    assert [s.name for s in config.mcp_servers] == ["user_tool"]


@pytest.mark.parametrize("content", ["invalid: [", "providers: []\n"])
def test_project_providers_file_is_ignored_even_when_invalid(config_dirs, content):
    _, project, _ = config_dirs
    (project / ".birdcode" / "providers.yaml").write_text(content)
    assert not project_requires_trust(project)
    assert load_config(project_root=project).providers[0].model == "user-model"


def test_project_can_select_model_but_not_supply_connection(config_dirs):
    home, project, _ = config_dirs
    (home / ".birdcode" / "config.yaml").write_text("max_iterations: 75\n")
    (project / ".birdcode" / "config.yaml").write_text(
        "provider_models: [{name: user, model: project-model}]\nmax_iterations: 3\n"
    )
    store = ProjectTrustStore()
    store.trust(project)
    config = load_config(project_root=project, trust_store=store)
    assert config.providers[0].model == "project-model"
    assert config.providers[0].base_url == "https://api.example.invalid/v1"
    assert config.providers[0].api_key == "private"
    assert config.max_iterations == 3


def test_missing_user_providers_does_not_fall_back_to_project(config_dirs):
    home, project, providers = config_dirs
    (home / ".birdcode" / "providers.yaml").unlink()
    (project / ".birdcode" / "providers.yaml").write_text(yaml.safe_dump(providers))
    with pytest.raises(ConfigError, match=r"~/.birdcode/providers.yaml"):
        load_config(project_root=project)


@pytest.mark.parametrize("content", ["invalid: [", "providers: []", "[]", "sandbox: {}", "providers: []\nsecret-field: private"])
def test_invalid_user_provider_document_fails_without_leaking_values(config_dirs, content):
    home, project, _ = config_dirs
    (home / ".birdcode" / "providers.yaml").write_text(content)
    with pytest.raises(ConfigError) as error:
        load_config(project_root=project)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("explicit", [False, True])
def test_old_user_config_has_actionable_migration_error(config_dirs, explicit):
    home, project, providers = config_dirs
    path = home / ".birdcode" / "config.yaml"
    path.write_text(yaml.safe_dump(providers))
    with pytest.raises(ConfigError, match=r"move.*providers.*~/.birdcode/providers.yaml"):
        load_config(path if explicit else None, project_root=project)


def test_explicit_settings_path_still_uses_only_user_providers(config_dirs):
    home, project, _ = config_dirs
    settings = project / "settings.yaml"
    settings.write_text("max_iterations: 7\n")
    (project / "providers.yaml").write_text("invalid: [")
    config = load_config(settings)
    assert config.max_iterations == 7
    assert config.providers[0].model == "user-model"


def test_linked_user_providers_are_rejected(config_dirs):
    home, project, providers = config_dirs
    target = project / "outside.yaml"
    target.write_text(yaml.safe_dump(providers))
    path = home / ".birdcode" / "providers.yaml"
    path.unlink()
    try:
        path.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(ConfigError):
        load_config(project_root=project)


def test_only_user_providers_are_protected_control_files(config_dirs):
    home, project, _ = config_dirs
    assert is_protected_rule_path(project, home / ".birdcode" / "providers.yaml")
    assert not is_protected_rule_path(project, project / ".birdcode" / "providers.yaml")
