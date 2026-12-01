import torch

from adaptive_knorm import AdaptiveKnormPress


class DummyModule:
    head_dim = 64
    layer_idx = 0


def run_test(medium, high):
    device = "cuda"

    keys = torch.randn(
        1, 4, 100, 64,
        device=device,
        dtype=torch.float16,
    )

    values = torch.randn(
        1, 4, 100, 64,
        device=device,
        dtype=torch.float16,
    )

    press = AdaptiveKnormPress(
        candidate_ratios=(0.25, 0.50, 0.75),
        medium_threshold=medium,
        high_threshold=high,
    )

    new_keys, new_values = press.compress(
        module=DummyModule(),
        hidden_states=None,
        keys=keys,
        values=values,
        attentions=None,
        kwargs={},
    )

    stats = press.statistics[-1]

    print(
        f"thresholds=({medium}, {high}) "
        f"separation={stats['score_separation']:.6f} "
        f"ratio={stats['compression_ratio']} "
        f"KV={keys.shape[2]}->{new_keys.shape[2]}"
    )


def main():
    print("GPU:", torch.cuda.get_device_name(0))
    print()

    # Very easy to trigger aggressive compression
    run_test(0.0, 0.0)

    # Moderate thresholds
    run_test(0.5, 1.0)

    # Extremely high thresholds
    run_test(100.0, 200.0)


if __name__ == "__main__":
    main()