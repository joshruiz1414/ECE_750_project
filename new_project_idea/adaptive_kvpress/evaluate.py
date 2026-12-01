import time
import torch

from model import load_model
from adaptive_knorm import AdaptiveKnormPress
from kvpress.presses.knorm_press import KnormPress

MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
DEVICE = "cuda:0"


def make_context(target_tokens=4000):
    paragraph = (
        "The University of Waterloo is a public research university "
        "located in Waterloo, Ontario, Canada. It is known for engineering, "
        "computer science, mathematics, and cooperative education. "
    )

    # Build a long context.
    text = paragraph * 500

    tokens = tokenizer(
        text,
        truncation=True,
        max_length=target_tokens,
        return_tensors="pt",
    )

    return tokenizer.decode(
        tokens["input_ids"][0],
        skip_special_tokens=True,
    )


def run_model(model, tokenizer, prompt, press=None):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    )

    inputs = {
        k: v.to(DEVICE)
        for k, v in inputs.items()
    }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    if press is not None:
        context = press(model)
    else:
        from contextlib import nullcontext
        context = nullcontext()

    with context:
        with torch.inference_mode():
            torch.cuda.synchronize()
            start = time.perf_counter()

            output = model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

    generated = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    memory = torch.cuda.max_memory_allocated() / (1024 ** 3)

    return {
        "answer": answer,
        "input_tokens": inputs["input_ids"].shape[1],
        "latency": elapsed,
        "memory_gb": memory,
    }


def main():
    global tokenizer

    print("Loading model...")

    model, tokenizer = load_model(
        MODEL_NAME,
        device=DEVICE,
        dtype="float16",
    )

    context = make_context(4000)

    prompt = f"""Use the context to answer the question.

Context:
{context}

Question:
Where is the University of Waterloo located?

Answer:"""

    print(
        f"\nPrompt tokens: "
        f"{tokenizer(prompt, return_tensors='pt')['input_ids'].shape[1]}"
    )

    configurations = [
        ("No compression", None),

        (
            "Knorm 25%",
            KnormPress(compression_ratio=0.25),
        ),

        (
            "Knorm 50%",
            KnormPress(compression_ratio=0.50),
        ),

        (
            "Knorm 75%",
            KnormPress(compression_ratio=0.75),
        ),

        (
            "Adaptive Knorm",
            AdaptiveKnormPress(
                candidate_ratios=(0.25, 0.50, 0.75),
                medium_threshold=0.0053278200794011,
                high_threshold=0.010715276934206451,
            ),
        ),
    ]

    for name, press in configurations:

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        result = run_model(
            model,
            tokenizer,
            prompt,
            press,
        )

        print("Answer:", result["answer"])
        print("Input tokens:", result["input_tokens"])
        print(f"Latency: {result['latency']:.3f} seconds")
        print(f"Peak GPU memory: {result['memory_gb']:.3f} GB")

        if isinstance(press, AdaptiveKnormPress):
            ratios = [
                s["compression_ratio"]
                for s in press.statistics
            ]

            print("Adaptive ratios:", ratios)

            print(
                "Average removal ratio:",
                sum(ratios) / len(ratios),
            )

            print("\nAdaptive layer statistics:")

            for s in press.statistics:
                print(
                    f"Layer {s['layer_index']:2d}: "
                    f"separation={s['score_separation']:.6f}, "
                    f"removal={s['compression_ratio']:.2f}"
                )


if __name__ == "__main__":
    main()