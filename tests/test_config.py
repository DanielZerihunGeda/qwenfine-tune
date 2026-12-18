import pytest

from qwenft.config import ConfigError, list_models, load_config


def test_reference_model_uses_notebook_recipe() -> None:
    cfg = load_config("qwen3-14b")

    assert cfg.model.hf_id == "unsloth/Qwen3-14B"
    assert cfg.model.max_seq_len == 2048
    assert cfg.model.load_in_4bit
    assert cfg.model.lora.r == cfg.model.lora.alpha == 32
    assert cfg.model.lora.dropout == 0
    assert cfg.model.lora.target_modules == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert cfg.model.lora.gradient_checkpointing == "unsloth"
    assert cfg.model.lora.random_state == 3407
    assert cfg.data.reasoning_source == "unsloth/OpenMathReasoning-mini"
    assert cfg.data.chat_source == "mlabonne/FineTome-100k"
    assert cfg.data.chat_ratio == 0.25
    assert cfg.data.sample_seed == 2407
    assert cfg.data.seed == cfg.train.seed == 3407
    assert cfg.train.batch == 2
    assert cfg.train.grad_accum == 4
    assert cfg.train.lr == 2e-4
    assert cfg.train.warmup == 5
    assert cfg.train.optim == "adamw_8bit"
    assert cfg.train.weight_decay == 0.01
    assert cfg.train.scheduler == "linear"
    assert cfg.inference.thinking.model_dump() == dict(
        temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=1024
    )
    assert cfg.inference.non_thinking.model_dump() == dict(
        temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=256
    )


def test_run_defaults_monitor_degradation_and_keep_exports_local() -> None:
    cfg = load_config("qwen3-14b")

    assert cfg.train.max_steps == 30
    assert cfg.train.checkpoint_every > 0
    assert cfg.train.eval_every > 0
    assert 0 < cfg.data.heldout_fraction < 1
    assert cfg.data.jsonl_path is None
    assert cfg.degradation.spike_sigma == 3
    assert cfg.degradation.spike_window >= 2
    assert cfg.degradation.spike_patience > 0
    assert cfg.degradation.grad_norm_max > 0
    assert cfg.degradation.eval_drop_rel == 0.05
    assert cfg.degradation.max_rollbacks == 3
    assert cfg.checkpoint.uri
    assert cfg.checkpoint.keep_last == 3
    assert cfg.checkpoint.keep_best
    assert cfg.export.kind == "lora"
    assert cfg.export.quantization == "q4_k_m"
    assert not cfg.export.push_to_hub
    assert cfg.export.repo_id is None
    assert cfg.observability.exporter == cfg.observability.tracker == "none"
    assert not cfg.observability.trace_prompts
    assert cfg.observability.github_issues
    assert cfg.observability.webhook_env is None


def test_all_shipped_model_configs_load() -> None:
    models = list_models()
    assert {"qwen3-14b", "gemma-3-12b", "llama-3.1-8b"} <= set(models)
    for name in models:
        assert load_config(name).model.hf_id


def test_dict_overrides_keep_registry_fields_and_nested_sampling_defaults() -> None:
    cfg = load_config(
        "llama-3.1-8b",
        {
            "model": {"lora": {"r": 16}},
            "inference": {"non_thinking": {"temperature": 0.4}},
            "train.max_steps": 10,
        },
    )
    assert cfg.model.chat_template == "llama-3.1"
    assert cfg.model.lora.r == 16
    assert cfg.model.lora.alpha == 32
    assert cfg.inference.non_thinking.temperature == 0.4
    assert cfg.inference.non_thinking.top_p == 0.8
    assert cfg.train.max_steps == 10


def test_cli_overrides_parse_lists_booleans_numbers_and_uris() -> None:
    cfg = load_config(
        "qwen3-14b",
        [
            "train.lr=1e-5",
            "model.lora.target_modules=[q_proj, k_proj]",
            "model.load_in_4bit=false",
            "checkpoint.uri=memory://run=test",
            "train.batch=16",
            "train.batch=8",
        ],
    )
    assert cfg.train.lr == 1e-5
    assert cfg.model.lora.target_modules == ["q_proj", "k_proj"]
    assert not cfg.model.load_in_4bit
    assert cfg.checkpoint.uri == "memory://run=test"
    assert cfg.train.batch == 8


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"bogus": True}, "bogus"),
        (["train.batch=0"], "train.batch"),
        (["train.batch=true"], "train.batch"),
        (["train.lr=.nan"], "train.lr"),
        (["data.chat_ratio=1"], "data.chat_ratio"),
        (["model.lora.typo=secret-value"], "model.lora.typo"),
        (["observability.webhook_env=https://secret-value"], "observability.webhook_env"),
        (["model.lora.r"], "key=value"),
        (["model.lora.r=["], "model.lora.r"),
        (["model.lora.r=16", "model.lora.r.typo=5"], "model.lora.r"),
    ],
)
def test_invalid_override_names_the_field_without_echoing_values(overrides, field) -> None:
    with pytest.raises(ConfigError) as error:
        load_config("qwen3-14b", overrides)
    assert field in str(error.value)
    assert "secret-value" not in str(error.value)


@pytest.mark.parametrize("name", ["missing", "../models/qwen3-14b"])
def test_unknown_model_names_raise_config_error(name: str) -> None:
    with pytest.raises(ConfigError, match="Unknown model"):
        load_config(name)


def test_equivalent_overrides_have_the_same_config_hash() -> None:
    first = load_config("qwen3-14b", {"train": {"lr": 0.001, "max_steps": 50}})
    second = load_config("qwen3-14b", ["train.max_steps=50", "train.lr=1e-3"])
    assert len(bytes.fromhex(first.config_hash())) == 32
    assert first.config_hash() == second.config_hash()
    assert first.config_hash() != load_config("qwen3-14b").config_hash()


def test_override_evaluation_gate_and_mock_fault_plan_for_offline_run() -> None:
    cfg = load_config(
        "qwen3-14b",
        [
            "observability.github_issues=false",
            "observability.exporter=memory",
            "gate.max_heldout_loss=4",
            "gate.min_exact_match=0.5",
            "gate.max_perplexity=10",
            "gate.min_judge_score=0.3",
            "degradation.primary_metric=exact_match",
            "faults.nan_step=3",
            "faults.spike_start=10",
            "faults.spike_end=13",
            "faults.grad_norm_step=20",
            "faults.oom_step=1",
            "faults.oom_threshold=1",
            "faults.corrupt_step=5",
        ],
    )
    assert not cfg.observability.github_issues
    assert cfg.observability.exporter == "memory"
    assert cfg.gate.min_exact_match == 0.5
    assert cfg.degradation.primary_metric == "exact_match"
    assert cfg.faults.nan_step == 3
    assert cfg.faults.corrupt_step == 5
