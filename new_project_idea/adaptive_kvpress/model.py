"""Model and tokenizer loading helpers."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(name: str, device: str = "cuda:0", dtype: str = "float16"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Set model.device to cpu for a smoke run.")
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"Unsupported dtype: {dtype}")
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype, low_cpu_mem_usage=True)
    model.to(device).eval()
    return model, tokenizer
