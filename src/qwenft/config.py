"""Validated Run configuration and the per-model YAML registry."""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_validator,
)

Name = Annotated[str, Field(pattern=r"\S")]
Probability = Annotated[float, Field(ge=0, le=1)]


class ConfigError(ValueError):
    """A Model Config or override could not be loaded."""


class _Loader(yaml.SafeLoader):
    """Accept scientific notation such as lr=2e-4 as a number, as in YAML 1.2."""


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^[-+]?(?:\d+\.?\d*|\.\d+)[eE][-+]?\d+$"), None
)


class _Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True
    )


class LoraConfig(_Config):
    r: PositiveInt = 32
    alpha: PositiveInt = 32
    dropout: Probability = 0.0
    target_modules: list[Name] = Field(
        default=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        min_length=1,
    )
    gradient_checkpointing: bool | Literal["unsloth"] = "unsloth"
    random_state: NonNegativeInt = 3407


class ModelConfig(_Config):
    hf_id: Name
    max_seq_len: PositiveInt = 2048
    load_in_4bit: bool = True
    chat_template: Name
    lora: LoraConfig = LoraConfig()


class DataConfig(_Config):
    reasoning_source: Name = "unsloth/OpenMathReasoning-mini"
    chat_source: Name = "mlabonne/FineTome-100k"
    chat_ratio: float = Field(default=0.25, ge=0, lt=1)
    heldout_fraction: float = Field(default=0.05, gt=0, lt=1)
    jsonl_path: Name | None = None
    # Offline copies of the pinned evaluation splits (gsm8k.jsonl, math500.jsonl), in row order.
    eval_tasks_dir: Name | None = None
    sample_seed: NonNegativeInt = 2407
    seed: NonNegativeInt = 3407


class TrainConfig(_Config):
    batch: PositiveInt = 2
    grad_accum: PositiveInt = 4
    lr: PositiveFloat = 2e-4
    warmup: NonNegativeInt = 5
    max_steps: PositiveInt = 30
    checkpoint_every: PositiveInt = 5
    eval_every: PositiveInt = 5
    optim: Name = "adamw_8bit"
    weight_decay: float = Field(default=0.01, ge=0)
    scheduler: Name = "linear"
    seed: NonNegativeInt = 3407


class SamplingConfig(_Config):
    temperature: PositiveFloat
    top_p: float = Field(gt=0, le=1)
    top_k: PositiveInt = 20
    max_new_tokens: PositiveInt


class ThinkingSampling(SamplingConfig):
    temperature: PositiveFloat = 0.6
    top_p: float = Field(default=0.95, gt=0, le=1)
    max_new_tokens: PositiveInt = 1024


class NonThinkingSampling(SamplingConfig):
    temperature: PositiveFloat = 0.7
    top_p: float = Field(default=0.8, gt=0, le=1)
    max_new_tokens: PositiveInt = 256


class InferenceConfig(_Config):
    thinking: ThinkingSampling = ThinkingSampling()
    non_thinking: NonThinkingSampling = NonThinkingSampling()


class DegradationConfig(_Config):
    spike_sigma: PositiveFloat = 3.0
    spike_window: int = Field(default=10, ge=2)
    spike_patience: PositiveInt = 3
    grad_norm_max: PositiveFloat = 10.0
    eval_drop_rel: Probability = 0.05
    max_rollbacks: PositiveInt = 3
    primary_metric: Literal["heldout_loss", "perplexity", "exact_match", "judge_score"] = (
        "heldout_loss"
    )


class GateConfig(_Config):
    """The final Evaluation Gate.

    By default it fails when the final eval's degradation.primary_metric is worse than the
    best Checkpoint's by more than degradation.eval_drop_rel. The absolute limits are
    optional.
    """

    fail_on_regression: bool = True
    max_heldout_loss: PositiveFloat | None = None
    max_perplexity: PositiveFloat | None = None
    min_exact_match: Probability | None = None
    min_judge_score: float | None = None


class FaultPlan(_Config):
    """Optional one-based step numbers for the mock Backend. Spike end is exclusive.

    Each oom_step runs out of memory on its first attempt, and on a retry while the
    microbatch still exceeds oom_threshold rows.

    interrupt_after_steps raises KeyboardInterrupt, like Ctrl-C or a lost runtime, once the
    Backend has trained that many steps. A resumed Run has a new Backend that counts again.
    """

    nan_step: PositiveInt | None = None
    spike_start: PositiveInt | None = None
    spike_end: PositiveInt | None = None
    grad_norm_step: PositiveInt | None = None
    oom_step: PositiveInt | list[PositiveInt] | None = None
    oom_threshold: NonNegativeInt = 1
    corrupt_step: PositiveInt | None = None
    interrupt_after_steps: PositiveInt | None = None


class CheckpointConfig(_Config):
    uri: Name = "checkpoints"
    keep_last: PositiveInt = 3
    keep_best: bool = True


QuantMethod = Annotated[str, Field(pattern=r"^[A-Za-z0-9_]+$")]


class ExportConfig(_Config):
    kind: Literal["lora", "merged_16bit", "gguf"] = "lora"
    # GGUF quantization method, or several methods exported side by side.
    quantization: QuantMethod | Annotated[list[QuantMethod], Field(min_length=1)] = "q4_k_m"
    push_to_hub: bool = False
    repo_id: Name | None = None

    @model_validator(mode="after")
    def _push_needs_repo(self) -> Self:
        if self.push_to_hub and self.repo_id is None:
            raise ValueError("export.push_to_hub requires export.repo_id")
        return self


class ObservabilityConfig(_Config):
    exporter: Literal["none", "console", "memory"] = "none"
    tracker: Literal["none", "mlflow"] = "none"
    trace_prompts: bool = False
    github_issues: bool = True
    webhook_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class RetryConfig(_Config):
    """Backoff for network and IO calls such as Hub pushes and GitHub Incident issues.

    Delays grow exponentially from base_seconds, with up to a second of jitter, and never
    exceed cap_seconds. Only errors classified as retryable are retried.
    """

    attempts: PositiveInt = 6
    base_seconds: NonNegativeFloat = 2.0
    cap_seconds: NonNegativeFloat = 300.0


class RunConfig(_Config):
    model: ModelConfig
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    degradation: DegradationConfig = DegradationConfig()
    gate: GateConfig = GateConfig()
    faults: FaultPlan = FaultPlan()
    checkpoint: CheckpointConfig = CheckpointConfig()
    inference: InferenceConfig = InferenceConfig()
    export: ExportConfig = ExportConfig()
    observability: ObservabilityConfig = ObservabilityConfig()
    retry: RetryConfig = RetryConfig()

    def config_hash(self) -> str:
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


_REGISTRY = Path(__file__).parent / "configs/models"
if not _REGISTRY.is_dir():  # Editable installations use the checkout directly.
    _REGISTRY = Path(__file__).resolve().parents[2] / "configs/models"


def list_models() -> list[str]:
    return sorted(path.stem for path in _REGISTRY.glob("*.yaml"))


def _merge(target: dict[str, object], updates: Mapping[str, object], prefix: str = "") -> None:
    for key, value in updates.items():
        if not isinstance(key, str) or not all(key.split(".")):
            raise ConfigError("Expected a dotted field name")
        section, dot, rest = key.partition(".")
        if dot:
            value = {rest: value}
        if isinstance(value, Mapping):
            nested = target.setdefault(section, {})
            if not isinstance(nested, dict):
                raise ConfigError(f"{prefix}{section} is not a section")
            _merge(nested, value, f"{prefix}{section}.")
        else:
            target[section] = value


def load_config(
    name: str, overrides: Mapping[str, object] | Sequence[str] | None = None
) -> RunConfig:
    if name not in list_models():
        raise ConfigError(f"Unknown model {name!r}. Available models: {', '.join(list_models())}")
    try:
        raw = yaml.load((_REGISTRY / f"{name}.yaml").read_text(encoding="utf-8"), Loader=_Loader)
    except (OSError, UnicodeError, yaml.YAMLError):
        raise ConfigError(f"Could not read Model Config {name}.yaml") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Expected a mapping in {name}.yaml")
    return _validated(raw, overrides)


def with_overrides(
    cfg: RunConfig, overrides: Mapping[str, object] | Sequence[str] | None
) -> RunConfig:
    """Apply overrides to an existing Run config, such as the one recorded in run.json."""
    return _validated(cfg.model_dump(), overrides)


def _validated(
    raw: dict[str, object], overrides: Mapping[str, object] | Sequence[str] | None
) -> RunConfig:
    if isinstance(overrides, Mapping):
        _merge(raw, overrides)
    else:
        for item in overrides or ():
            key, sep, value = item.partition("=")
            if not sep or not key.strip() or not value.strip():
                raise ConfigError("Expected key=value override")
            try:
                parsed = yaml.load(value, Loader=_Loader)
            except yaml.YAMLError:
                raise ConfigError(f"Invalid YAML value for {key}") from None
            _merge(raw, {key.strip(): parsed})
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from None
