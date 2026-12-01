import torch

from model import load_model
from adaptive_knorm import AdaptiveKnormPress


MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"


def main():
    device = "cuda:0"

    print("Loading model...")

    model, tokenizer = load_model(
        MODEL_NAME,
        device=device,
        dtype="float16",
    )

    print(f"Model loaded on: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    prompt = """Use the context to answer the question.

Context:
The University of Waterloo is a public research university located in Waterloo, Ontario, Canada. It is known for its programs in engineering, computer science, mathematics, and co-operative education.

Question:
Where is the University of Waterloo located?

Answer:"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    press = AdaptiveKnormPress(
        candidate_ratios=(0.25, 0.50, 0.75),

        # TEMPORARY VALUES.
        # These are only for testing that the adaptive
        # mechanism works with a real model.
        medium_threshold=0.005,
        high_threshold=0.01,
    )

    print()
    print("Running generation...")

    with press(model):
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

    generated = output[
        0,
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    print()
    print("Answer:")
    print(answer)

    print()
    print("Adaptive compression statistics:")

    for stat in press.statistics:
        print(stat)

    print()
    print(f"Number of layers compressed: {len(press.statistics)}")


if __name__ == "__main__":
    main()