"""Unsloth and TRL on a single GPU. Imported safely without the gpu extra."""

import json
import math
from pathlib import Path
from typing import Any

from qwenft.config import LoraConfig, ModelConfig, SamplingConfig, TrainConfig
from qwenft.resilience import with_backoff

from .base import Batch, ExportKind, Messages, StepResult, microbatches


class UnslothBackend:
    def __init__(self, train: TrainConfig | None = None) -> None:
        self._train = train or TrainConfig()
        self._base_lr = self._train.lr
        self._step = 0
        self._trainer: Any = None
        self._model: Any
        self._tokenizer: Any

    @with_backoff()
    def load(self, model_cfg: ModelConfig) -> None:
        from unsloth import FastLanguageModel
        from unsloth.chat_templates import get_chat_template

        self._max_length = model_cfg.max_seq_len
        self._model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_cfg.hf_id,
            max_seq_length=self._max_length,
            load_in_4bit=model_cfg.load_in_4bit,
            load_in_8bit=False,
            full_finetuning=False,
        )
        # The reference Qwen3 recipe keeps the native thinking-aware template.
        self._tokenizer = (
            tokenizer
            if model_cfg.chat_template == "qwen3"
            else get_chat_template(tokenizer, chat_template=model_cfg.chat_template)
        )

    def prepare_lora(self, lora_cfg: LoraConfig) -> None:
        from unsloth import FastLanguageModel

        self._model = FastLanguageModel.get_peft_model(
            self._model,
            r=lora_cfg.r,
            target_modules=lora_cfg.target_modules,
            lora_alpha=lora_cfg.alpha,
            lora_dropout=lora_cfg.dropout,
            bias="none",
            use_gradient_checkpointing=lora_cfg.gradient_checkpointing,
            random_state=lora_cfg.random_state,
            use_rslora=False,
            loftq_config=None,
        )

    def _encode(self, messages: Messages) -> dict[str, list[int]]:
        text = self._tokenizer.apply_chat_template(messages, tokenize=False)
        tokens = self._tokenizer(
            text, add_special_tokens=False, truncation=True, max_length=self._max_length
        )
        return {"input_ids": tokens["input_ids"]}

    def _start_trainer(self, rows: list[dict[str, list[int]]]) -> None:
        import torch
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        cfg = self._train
        bf16 = torch.cuda.is_bf16_supported()
        trainer = SFTTrainer(
            model=self._model,
            processing_class=self._tokenizer,
            # TRL inspects the first row even when we supply tokenized batches.
            train_dataset=Dataset.from_list(rows),
            args=SFTConfig(
                dataset_kwargs={"skip_prepare_dataset": True},
                max_length=self._max_length,
                padding_free=False,
                per_device_train_batch_size=cfg.batch,
                gradient_accumulation_steps=cfg.grad_accum,
                warmup_steps=cfg.warmup,
                max_steps=cfg.max_steps,
                learning_rate=self._base_lr,
                optim=cfg.optim,
                weight_decay=cfg.weight_decay,
                lr_scheduler_type=cfg.scheduler,
                seed=cfg.seed,
                bf16=bf16,
                fp16=not bf16,
                report_to="none",
                save_strategy="no",
                logging_steps=1,
            ),
        )
        trainer.create_optimizer_and_scheduler(num_training_steps=cfg.max_steps)
        trainer.model, trainer.optimizer = trainer.accelerator.prepare(
            trainer.model, trainer.optimizer
        )
        self._trainer = trainer
        if self._step:
            self._restore_schedule()

    def train_step(
        self, batch: Batch, *, microbatch_size: int | None = None, grad_accum: int | None = None
    ) -> StepResult:
        size = self._train.batch if microbatch_size is None else microbatch_size
        parts = microbatches(batch, size, grad_accum)
        inputs = [[self._encode(row["messages"]) for row in part] for part in parts]
        if self._trainer is None:
            self._start_trainer(inputs[0])
        trainer = self._trainer
        # Transformers 4.57 divides loss by this value and runs backward.
        trainer.current_gradient_accumulation_steps = len(parts)
        lr = float(trainer.optimizer.param_groups[0]["lr"])
        loss = 0.0
        trainer.optimizer.zero_grad()
        try:
            for rows in inputs:
                loss += float(trainer.training_step(trainer.model, trainer.data_collator(rows)))
                if not math.isfinite(loss):
                    return StepResult(loss, 0.0, lr)
            norm = trainer.accelerator.clip_grad_norm_(
                trainer.model.parameters(), trainer.args.max_grad_norm
            )
            trainer.optimizer.step()
            if not trainer.accelerator.optimizer_step_was_skipped:
                trainer.lr_scheduler.step()
                self._step += 1
                trainer.state.global_step = self._step
            return StepResult(loss, float(norm), lr)
        finally:
            # A failed microbatch must leave no partial gradients for an OOM retry.
            trainer.optimizer.zero_grad(set_to_none=True)

    def set_lr(self, lr: float) -> None:
        """Change the base LR, retaining the current warmup or decay factor."""
        if self._trainer is not None:
            for group in self._trainer.optimizer.param_groups:
                group["lr"] *= lr / self._base_lr
                group["initial_lr"] = lr
            scheduler = self._trainer.lr_scheduler
            scheduler.base_lrs = [lr] * len(scheduler.base_lrs)
        self._base_lr = lr

    def save_adapter(self, path: Path) -> None:
        self._model.save_pretrained(str(path))
        self._tokenizer.save_pretrained(str(path))
        (path / "schedule.json").write_text(
            json.dumps({"step": self._step, "base_lr": self._base_lr}), encoding="utf-8"
        )

    def _restore_schedule(self) -> None:
        self._trainer.state.global_step = self._step
        self._trainer.lr_scheduler.step(self._step)

    def load_adapter(self, path: Path) -> None:
        from peft import set_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights

        weights = load_peft_weights(str(path), device="cpu")
        set_peft_model_state_dict(self._model, weights)
        schedule = json.loads((path / "schedule.json").read_text(encoding="utf-8"))
        self._step = schedule["step"]
        self.set_lr(schedule["base_lr"])
        if self._trainer is not None:
            # Adapter-only Checkpoints cannot recover Adam moments.
            self._trainer.optimizer.state.clear()
            self._restore_schedule()

    def loss_on(self, batch: Batch) -> float:
        import torch

        training = self._model.training
        self._model.eval()
        loss = 0.0
        tokens = 0
        try:
            with torch.no_grad():
                for row in batch:
                    ids = self._encode(row["messages"])["input_ids"]
                    inputs = torch.tensor([ids], device=self._model.device)
                    output = self._model(input_ids=inputs, labels=inputs, use_cache=False)
                    loss += float(output.loss) * (len(ids) - 1)
                    tokens += len(ids) - 1
        finally:
            self._model.train(training)
        if not tokens:
            raise ValueError("Held-out batch has no prediction targets")
        return loss / tokens

    def _prompt(self, messages: Messages, thinking: bool) -> str:
        return str(
            self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
            )
        )

    def generate(self, messages: Messages, *, thinking: bool, sampling: SamplingConfig) -> str:
        import torch
        from unsloth import FastLanguageModel

        inputs = self._tokenizer(
            self._prompt(messages, thinking), add_special_tokens=False, return_tensors="pt"
        ).to(self._model.device)
        width = inputs["input_ids"].shape[1]
        training = self._model.training
        FastLanguageModel.for_inference(self._model)
        try:
            with torch.inference_mode():
                output = self._model.generate(**inputs, do_sample=True, **sampling.model_dump())
                return str(self._tokenizer.decode(output[0, width:], skip_special_tokens=True))
        finally:
            if training:
                FastLanguageModel.for_training(self._model)

    def token_counts(
        self, messages: Messages, completion: str, *, thinking: bool
    ) -> tuple[int, int]:
        prompt = self._prompt(messages, thinking)
        return (
            len(self._tokenizer.encode(prompt, add_special_tokens=False)),
            len(self._tokenizer.encode(completion, add_special_tokens=False)),
        )

    def export(self, kind: ExportKind, path: Path, *, quantization: str = "q4_k_m") -> None:
        if kind == "lora":
            self.save_adapter(path)
        elif kind == "merged_16bit":
            self._model.save_pretrained_merged(str(path), self._tokenizer, save_method=kind)
        elif kind == "gguf":
            self._model.save_pretrained_gguf(
                str(path), self._tokenizer, quantization_method=quantization
            )
