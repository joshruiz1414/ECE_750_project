"""Single-example inference and efficiency measurements."""
import time
from contextlib import nullcontext
import torch

def synchronize(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()

def run_example(model, tokenizer, row, *, device: str, max_new_tokens: int,
                press=None, repeats: int = 1, warmups: int = 0) -> dict:
    prompt = f"Use the context to answer the question.\nContext: {row['context']}\nQuestion: {row['question']}\nAnswer:"
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=16384)
    encoded = {key: value.to(device) for key, value in encoded.items()}
    def generate():
        context = press(model) if press is not None else nullcontext()
        with context, torch.inference_mode():
            return model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id, use_cache=True)
    for _ in range(warmups):
        generate()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    timings, output = [], None
    for _ in range(repeats):
        synchronize(device); started = time.perf_counter(); output = generate(); synchronize(device)
        timings.append(time.perf_counter() - started)
    mean = sum(timings) / len(timings)
    new_tokens = output[0, encoded["input_ids"].shape[1]:]
    return {"prediction": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
            "prompt_tokens": int(encoded["input_ids"].shape[1]), "generated_tokens": int(new_tokens.numel()),
            "latency_seconds": mean, "latency_std_seconds": (sum((x-mean)**2 for x in timings)/len(timings))**0.5,
            "tokens_per_second": new_tokens.numel()/max(mean, 1e-12),
            "peak_memory_bytes": int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else None}
