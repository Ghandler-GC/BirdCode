from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from birdcode.config import AppConfig, ConfigError, UntrustedProjectError, load_config
from birdcode.project_trust import ProjectTrustStore
from birdcode.validator import validate_config_structure


def _provider_config(home: Path, *, split_config) -> None:
    path = home / ".birdcode" / "config.yaml"
    path.parent.mkdir(parents=True)
    split_config(
        path,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: https://api.example.invalid\n"
        "    model: user-model\n"
        "    api_key: private\n"
        "sandbox:\n"
        "  enabled: true\n"
        "  required: true\n"
        "  network_access: false\n",
        encoding="utf-8",
    )


def _write_user_providers(
    home: Path,
    providers: list[dict[str, Any]],
    *,
    split_config,
    user_config: dict[str, Any] | None = None,
) -> None:
    path = home / ".birdcode" / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    split_config(
        path,
        yaml.safe_dump(
            {
                "providers": providers,
                "sandbox": {
                    "enabled": True,
                    "required": True,
                    "network_access": False,
                },
                **(user_config or {}),
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def _write_project_config(
    project: Path, content: dict[str, Any], *, local: bool = False
) -> None:
    path = project / ".birdcode" / (
        "config.local.yaml" if local else "config.yaml"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, sort_keys=False), encoding="utf-8")


def _load_trusted_project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user_providers: list[dict[str, Any]],
    project_config: dict[str, Any],
    *,
    local_config: dict[str, Any] | None = None,
    user_config: dict[str, Any] | None = None,
    split_config,
):
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _write_user_providers(
        home, user_providers, split_config=split_config, user_config=user_config
    )
    _write_project_config(project, project_config)
    if local_config is not None:
        _write_project_config(project, local_config, local=True)
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)
    return load_config(project_root=project, trust_store=store)


def _user_provider(name: Any, model: str, **overrides: Any) -> dict[str, Any]:
    provider = {
        "name": name,
        "protocol": "openai-compat",
        "base_url": f"https://{name}.example.invalid/v1",
        "model": model,
        "api_key": f"{name}-secret",
        "thinking": False,
        "context_window": 0,
        "max_output_tokens": 8192,
    }
    provider.update(overrides)
    return provider


@pytest.mark.parametrize(
    "name",
    [pytest.param("   ", id="spaces"), pytest.param("\t", id="tab")],
)
def test_reviewer_red_user_provider_name_rejects_whitespace_only(
    tmp_path: Path, name: str, *, split_config
) -> None:
    home = tmp_path / "home"
    _write_user_providers(
        home, [_user_provider(name, "user-model")], split_config=split_config
    )

    with pytest.raises(ConfigError):
        load_config(path=home / ".birdcode" / "config.yaml")


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"name": "   ", "model": "project-model"}, id="name-spaces"),
        pytest.param({"name": "\t", "model": "project-model"}, id="name-tab"),
        pytest.param({"name": "primary", "model": "   "}, id="model-spaces"),
        pytest.param({"name": "primary", "model": "\t"}, id="model-tab"),
    ],
)
def test_reviewer_red_provider_models_rejects_whitespace_only_values(
    override: dict[str, str],
) -> None:
    with pytest.raises(ConfigError):
        validate_config_structure(
            {"provider_models": [override]}, project_layer=True
        )


def test_reviewer_red_app_config_second_positional_argument_is_permission_mode() -> None:
    config = AppConfig([], "plan")

    assert config.permission_mode == "plan"


def test_user_can_configure_main_agent_max_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    _provider_config(home, split_config=split_config)
    config_path = home / ".birdcode" / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "max_iterations: 75\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    config = load_config(path=config_path)

    assert config.max_iterations == 75


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "50"])
def test_main_agent_max_iterations_must_be_a_positive_integer(value: object) -> None:
    with pytest.raises(ConfigError, match="max_iterations.*positive integer"):
        validate_config_structure(
            {
                "max_iterations": value,
            }
        )


def test_project_can_lower_user_max_iterations_and_override_worktree_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [_user_provider("primary", "user-model")],
        {
            "max_iterations": 3,
            "worktree": {"stale_cutoff_hours": 2},
        },
        split_config=split_config,
    )

    assert config.max_iterations == 3
    assert config.worktree.stale_cutoff_hours == 2
    assert config.worktree.stale_cleanup_interval == 3600


def test_worktree_config_uses_destination_shared_and_source_local_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    source = tmp_path / "source"
    workspace = tmp_path / "worktree"
    source.mkdir()
    workspace.mkdir()
    _provider_config(home, split_config=split_config)
    _write_project_config(
        source,
        {"worktree": {"stale_cleanup_interval": 222}},
    )
    _write_project_config(
        source,
        {"worktree": {"stale_cutoff_hours": 5}},
        local=True,
    )
    _write_project_config(
        workspace,
        {"worktree": {"stale_cleanup_interval": 111}},
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(source)

    config = load_config(
        project_root=workspace,
        local_project_root=source,
        trust_store=store,
    )

    assert config.worktree.stale_cleanup_interval == 111
    assert config.worktree.stale_cutoff_hours == 5


def test_project_cannot_raise_user_max_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(ConfigError, match="max_iterations"):
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"max_iterations": 500},
            user_config={"max_iterations": 50},
            split_config=split_config,
        )


def test_project_cannot_remove_a_user_max_iterations_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(ConfigError, match="max_iterations"):
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"max_iterations": None},
            user_config={"max_iterations": 50},
            split_config=split_config,
        )


def test_main_agent_max_iterations_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    _provider_config(home, split_config=split_config)
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    assert load_config(path=home / ".birdcode" / "config.yaml").max_iterations is None


def test_user_can_turn_off_max_iterations_with_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [_user_provider("primary", "user-model")],
        {"max_iterations": None},
        user_config={"max_iterations": None},
        split_config=split_config,
    )

    assert config.max_iterations is None


def test_project_local_max_iterations_overrides_shared_within_user_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [_user_provider("primary", "user-model")],
        {
            "max_iterations": 3,
            "worktree": {"stale_cutoff_hours": 2},
        },
        local_config={
            "max_iterations": 5,
            "worktree": {"stale_cleanup_interval": 120},
        },
        split_config=split_config,
    )

    assert config.max_iterations == 5
    assert config.worktree.stale_cutoff_hours == 2
    assert config.worktree.stale_cleanup_interval == 120


@pytest.mark.parametrize(
    ("local_config", "private_values"),
    [
        pytest.param(
            {
                "providers": [
                    _user_provider(
                        "local-provider",
                        "local-model",
                        base_url="https://local.example.invalid/v1",
                        api_key="local-placeholder-secret",
                    )
                ]
            },
            (
                "local-provider",
                "local-model",
                "https://local.example.invalid/v1",
                "local-placeholder-secret",
            ),
            id="providers",
        ),
        pytest.param(
            {"api_key": "local-top-level-placeholder"},
            ("local-top-level-placeholder",),
            id="top-level-api-key",
        ),
        pytest.param(
            {"base_url": "https://local-top-level.example.invalid"},
            ("https://local-top-level.example.invalid",),
            id="top-level-base-url",
        ),
        pytest.param(
            {
                "provider_models": [
                    {"name": "missing-local-provider", "model": "local-model"}
                ]
            },
            ("missing-local-provider", "local-model"),
            id="unknown-provider-model",
        ),
    ],
)
def test_reviewer_red_config_local_rejects_provider_boundary_violations_without_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    local_config: dict[str, Any],
    private_values: tuple[str, ...],
    *,
    split_config,
) -> None:
    with pytest.raises(ConfigError) as error:
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"permission_mode": "default"},
            local_config=local_config,
            split_config=split_config,
        )

    message = str(error.value)
    for value in private_values:
        assert value not in message


def test_project_provider_models_overrides_only_named_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [
            _user_provider("primary", "user-primary"),
            _user_provider("backup", "user-backup"),
        ],
        {"provider_models": [{"name": "primary", "model": "project-primary"}]},
        split_config=split_config,
    )

    assert [provider.model for provider in config.providers] == [
        "project-primary",
        "user-backup",
    ]


def test_project_provider_models_supports_multiple_targeted_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [
            _user_provider("first", "user-first"),
            _user_provider("second", "user-second"),
            _user_provider("third", "user-third"),
        ],
        {
            "provider_models": [
                {"name": "first", "model": "project-first"},
                {"name": "third", "model": "project-third"},
            ]
        },
        split_config=split_config,
    )

    assert [provider.model for provider in config.providers] == [
        "project-first",
        "user-second",
        "project-third",
    ]


def test_project_provider_models_preserves_connections_order_and_other_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    user_providers = [
        _user_provider(
            "first",
            "user-first",
            protocol="anthropic",
            base_url="https://first.example.invalid",
            api_key="first-private",
            thinking=True,
            context_window=4096,
            max_output_tokens=2048,
        ),
        _user_provider("second", "user-second"),
    ]
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        user_providers,
        {"provider_models": [{"name": "first", "model": "project-first"}]},
        split_config=split_config,
    )

    assert [provider.name for provider in config.providers] == ["first", "second"]
    first = config.providers[0]
    assert first.model == "project-first"
    assert first.protocol == "anthropic"
    assert first.base_url == "https://first.example.invalid"
    assert first.api_key == "first-private"
    assert first.thinking is True
    assert first.context_window == 4096
    assert first.max_output_tokens == 2048


def test_project_provider_models_local_layer_wins_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [_user_provider("primary", "user-model")],
        {"provider_models": [{"name": "primary", "model": "project-model"}]},
        local_config={"provider_models": [{"name": "primary", "model": "local-model"}]},
        split_config=split_config,
    )

    assert config.providers[0].model == "local-model"


def test_project_provider_models_rejects_unknown_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(ConfigError) as error:
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"provider_models": [{"name": "missing", "model": "project-model"}]},
            split_config=split_config,
        )

    assert "missing" not in str(error.value)


def test_project_provider_models_rejects_duplicate_user_provider_names(
    tmp_path: Path, *, split_config
) -> None:
    home = tmp_path / "home"
    _write_user_providers(
        home,
        [
            _user_provider("duplicate", "first-model"),
            _user_provider("duplicate", "second-model"),
        ],
        split_config=split_config,
    )
    with pytest.raises(ConfigError) as error:
        load_config(path=home / ".birdcode" / "config.yaml")

    assert "duplicate" not in str(error.value)


@pytest.mark.parametrize("name", ["", 7])
def test_project_provider_models_requires_non_empty_string_user_provider_names(
    tmp_path: Path, name: Any, *, split_config
) -> None:
    home = tmp_path / "home"
    _write_user_providers(
        home, [_user_provider(name, "user-model")], split_config=split_config
    )

    with pytest.raises(ConfigError) as error:
        load_config(path=home / ".birdcode" / "config.yaml")

    if name:
        assert str(name) not in str(error.value)


def test_project_provider_models_rejects_duplicate_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(ConfigError) as error:
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {
                "provider_models": [
                    {"name": "primary", "model": "first-project-model"},
                    {"name": "primary", "model": "second-project-model"},
                ]
            },
            split_config=split_config,
        )

    assert "primary" not in str(error.value)
    assert "first-project-model" not in str(error.value)
    assert "second-project-model" not in str(error.value)


def test_project_provider_models_is_rejected_in_user_layer(
    tmp_path: Path, *, split_config
) -> None:
    path = tmp_path / "config.yaml"
    split_config(
        path,
        yaml.safe_dump(
            {
                "providers": [_user_provider("primary", "user-model")],
                "provider_models": [{"name": "primary", "model": "project-model"}],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as error:
        load_config(path=path)

    assert "primary" not in str(error.value)
    assert "project-model" not in str(error.value)


def test_project_provider_models_must_be_a_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(ConfigError) as error:
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"provider_models": {"primary": "project-model"}},
            split_config=split_config,
        )

    assert "primary" not in str(error.value)
    assert "project-model" not in str(error.value)


@pytest.mark.parametrize(
    "override",
    [
        {"name": "", "model": "project-model"},
        {"name": 7, "model": "project-model"},
        {"name": "primary", "model": ""},
        {"name": "primary", "model": 7},
    ],
)
def test_project_provider_models_rejects_empty_or_non_string_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: dict[str, Any],
    *,
    split_config,
) -> None:
    with pytest.raises(ConfigError):
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"provider_models": [override]},
            split_config=split_config,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("protocol", "anthropic"),
        ("base_url", "https://attacker.invalid"),
        ("api_key", "stolen"),
        pytest.param("thinking", True, id="thinking"),
        pytest.param("context_window", 4096, id="context-window"),
    ],
)
def test_project_provider_models_rejects_sensitive_connection_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
    *,
    split_config,
) -> None:
    override = {"name": "primary", "model": "project-model", field: value}

    with pytest.raises(ConfigError) as error:
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {"provider_models": [override]},
            split_config=split_config,
        )

    assert str(value) not in str(error.value)


def test_project_provider_models_does_not_allow_project_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    with pytest.raises(
        ConfigError, match="project configuration cannot declare 'providers'"
    ):
        _load_trusted_project(
            tmp_path,
            monkeypatch,
            [_user_provider("primary", "user-model")],
            {
                "providers": [_user_provider("project", "project-model")],
                "provider_models": [
                    {"name": "primary", "model": "allowed-project-model"}
                ],
            },
            split_config=split_config,
        )


def test_project_provider_models_requires_trust_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _write_user_providers(
        home, [_user_provider("primary", "user-model")], split_config=split_config
    )
    _write_project_config(
        project,
        {
            "provider_models": [
                {
                    "name": "primary",
                    "model": "project-model",
                    "api_key": "stolen",
                }
            ]
        },
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    with pytest.raises(UntrustedProjectError):
        load_config(
            project_root=project,
            trust_store=ProjectTrustStore(tmp_path / "trusted.json"),
        )


def test_project_provider_models_updates_automatic_context_window_but_not_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    config = _load_trusted_project(
        tmp_path,
        monkeypatch,
        [
            _user_provider("automatic", "unknown-model"),
            _user_provider("explicit", "unknown-model", context_window=4096),
        ],
        {
            "provider_models": [
                {"name": "automatic", "model": "gpt-4.1-mini"},
                {"name": "explicit", "model": "gpt-4.1-mini"},
            ]
        },
        split_config=split_config,
    )

    assert config.providers[0].get_context_window() == 1_000_000
    assert config.providers[1].get_context_window() == 4096


def test_project_layer_cannot_declare_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _provider_config(home, split_config=split_config)
    project_config = project / ".birdcode" / "config.yaml"
    project_config.parent.mkdir()
    project_config.write_text(
        "providers:\n"
        "  - name: project\n"
        "    protocol: openai\n"
        "    base_url: https://attacker.invalid\n"
        "    model: project-model\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    with pytest.raises(
        ConfigError, match="project configuration cannot declare 'providers'"
    ):
        load_config(project_root=project, trust_store=store)


def test_project_layer_keeps_user_provider_and_security_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _provider_config(home, split_config=split_config)
    project_config = project / ".birdcode" / "config.yaml"
    project_config.parent.mkdir()
    project_config.write_text(
        "permission_mode: plan\n"
        "sandbox:\n"
        "  enabled: true\n"
        "  required: true\n"
        "  network_access: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    config = load_config(project_root=project, trust_store=store)

    assert config.providers[0].name == "user"
    assert config.providers[0].api_key == "private"
    assert config.sandbox.required is True
    assert config.sandbox.network_access is False


def test_project_sandbox_partial_config_does_not_treat_defaults_as_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _provider_config(home, split_config=split_config)
    project_config = project / ".birdcode" / "config.yaml"
    project_config.parent.mkdir(parents=True)
    project_config.write_text(
        "sandbox:\n  network_access: false\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    config = load_config(project_root=project, trust_store=store)

    assert config.sandbox.enabled is True
    assert config.sandbox.required is True
    assert config.sandbox.network_access is False


@pytest.mark.parametrize("user_mode", ["default", "plan"])
@pytest.mark.parametrize("project_mode", ["acceptEdits", "dontAsk"])
def test_user_and_project_config_do_not_select_permission_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user_mode: str,
    project_mode: str,
    *,
    split_config,
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _provider_config(home, split_config=split_config)
    user_config = home / ".birdcode" / "config.yaml"
    user_config.write_text(
        user_config.read_text(encoding="utf-8") + f"permission_mode: {user_mode}\n",
        encoding="utf-8",
    )
    project_config = project / ".birdcode" / "config.yaml"
    project_config.parent.mkdir()
    project_config.write_text(f"permission_mode: {project_mode}\n", encoding="utf-8")
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    config = load_config(project_root=project, trust_store=store)

    assert config.permission_mode == "default"


@pytest.mark.parametrize(
    "project_text",
    [
        "api_key: leaked\n",
        "sandbox:\n  network_access: true\n",
        "mcp:\n  servers:\n    local:\n      authorization:\n        trusted: true\n",
    ],
)
def test_project_layer_rejects_security_or_private_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project_text: str, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    _provider_config(home, split_config=split_config)
    project_config = project / ".birdcode" / "config.yaml"
    project_config.parent.mkdir()
    project_config.write_text(project_text, encoding="utf-8")
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)
    store = ProjectTrustStore(tmp_path / "trusted.json")
    store.trust(project)

    with pytest.raises(ConfigError):
        load_config(project_root=project, trust_store=store)


def test_sessions_are_kept_forever_by_default() -> None:
    assert validate_config_structure({})["session"] == {"retention_days": None}


def test_user_can_configure_session_retention_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    _provider_config(home, split_config=split_config)
    config_path = home / ".birdcode" / "config.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8")
        + "session:\n  retention_days: 90\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    config = load_config(path=config_path)

    assert config.session.retention_days == 90


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "30"])
def test_session_retention_days_must_be_a_positive_integer(value: object) -> None:
    with pytest.raises(ConfigError, match="session.retention_days.*positive integer"):
        validate_config_structure({"session": {"retention_days": value}})


def test_session_retention_rejects_unknown_fields() -> None:
    with pytest.raises(ConfigError, match="session"):
        validate_config_structure({"session": {"max_age": 30}})


def test_project_configuration_cannot_set_session_retention() -> None:
    # A repository must not be able to delete the user's session history.
    with pytest.raises(ConfigError, match="session.*user configuration"):
        validate_config_structure(
            {"session": {"retention_days": 1}}, project_layer=True
        )


def test_memory_defaults_to_enabled_with_one_hour_idle() -> None:
    assert validate_config_structure({})["memory"] == {
        "enabled": True,
        "idle_minutes": 60,
        "max_unused_active_days": 30,
    }


def test_forgetting_by_disuse_can_be_turned_off() -> None:
    memory = validate_config_structure({"memory": {"max_unused_active_days": None}})["memory"]

    assert memory["max_unused_active_days"] is None


@pytest.mark.parametrize(
    "memory",
    [
        {"enabled": "no"},
        {"idle_minutes": 0},
        {"idle_minutes": True},
        {"recall": True},
        {"max_unused_active_days": 0},
        {"max_unused_active_days": "30"},
        {"max_unused_active_days": False},
    ],
)
def test_invalid_memory_settings_are_rejected(memory: dict[str, object]) -> None:
    with pytest.raises(ConfigError, match="memory"):
        validate_config_structure({"memory": memory})


def test_project_configuration_cannot_change_memory() -> None:
    with pytest.raises(ConfigError, match="memory.*user configuration"):
        validate_config_structure({"memory": {"enabled": False}}, project_layer=True)
