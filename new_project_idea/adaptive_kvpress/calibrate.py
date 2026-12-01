import csv
import torch

from model import load_model
from adaptive_knorm import AdaptiveKnormPress


MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"

PROMPTS = [
    """The capital of France is Paris. The Eiffel Tower is located in Paris.
Question: What is the capital of France?
Answer:""",

    """Waterloo is a city in Ontario, Canada. The University of Waterloo
is located in Waterloo.
Question: Where is the University of Waterloo?
Answer:""",

    """Python is a programming language commonly used for machine learning,
data science, and software development.
Question: What is Python commonly used for?
Answer:""",

    """The Earth orbits the Sun. One complete orbit takes approximately
365 days.
Question: How long does Earth take to orbit the Sun?
Answer:""",

    """TCP is a transport-layer protocol that provides reliable,
ordered delivery of data between networked applications.
Question: What does TCP provide?
Answer:""",
]


def main():
    device = "cuda:0"

    print("Loading model...")

    model, tokenizer = load_model(
        MODEL_NAME,
        device=device,
        dtype="float16",
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows = []

    for prompt_id, prompt in enumerate(PROMPTS):
        print(f"\nRunning calibration prompt {prompt_id + 1}/{len(PROMPTS)}")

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

        # Thresholds are irrelevant for calibration because
        # we only need to measure the score separation.
        press = AdaptiveKnormPress(
            candidate_ratios=(0.25, 0.50, 0.75),
            medium_threshold=999.0,
            high_threshold=1000.0,
        )

        with press(model):
            with torch.inference_mode():
                model.generate(
                    **inputs,
                    max_new_tokens=20,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.eos_token_id,
                )

        for stat in press.statistics:
            rows.append({
                "prompt_id": prompt_id,
                "layer": stat["layer_index"],
                "separation": stat["score_separation"],
            })

        print("Collected statistics.")

    with open("calibration_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["prompt_id", "layer", "separation"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Saved calibration data to calibration_results.csv")

    separations = [
        row["separation"]
        for row in rows
    ]

    separations.sort()

    print()
    print("Separation statistics:")
    print(f"Count : {len(separations)}")
    print(f"Min   : {separations[0]:.6f}")
    print(f"Median: {separations[len(separations)//2]:.6f}")
    print(f"Max   : {separations[-1]:.6f}")


if __name__ == "__main__":
    main()