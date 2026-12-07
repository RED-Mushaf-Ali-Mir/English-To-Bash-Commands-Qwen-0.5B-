# Model/model.py — load the base model, add LoRA, or load a trained adapter.

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel
from Config import (MODEL_NAME, ADAPTER_DIR,
                    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def load_base():
    """Base model in fp16 on the GPU (~1 GB)."""
    return AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16).to("cuda")


def add_lora(model):
    """Attach fresh LoRA adapters (B = 0, so behaviour is unchanged at first)."""
    cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def load_trained(adapter_dir=ADAPTER_DIR):
    """Base model + our saved adapter, ready for evaluation."""
    return PeftModel.from_pretrained(load_base(), str(adapter_dir))


def base_param_count(model):
    """Parameters of the original model only (excludes LoRA A/B)."""
    return sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)