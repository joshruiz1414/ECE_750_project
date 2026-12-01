import torch

from adaptive_knorm import AdaptiveKnormPress


class DummyModule:
    head_dim = 64
    layer_idx = 0


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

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
        medium_threshold=0.5,
        high_threshold=1.0,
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

    print()
    print("Original KV length :", keys.shape[2])
    print("Compressed KV length:", new_keys.shape[2])
    print("Selected ratio     :", stats["compression_ratio"])
    print("Score separation   :", stats["score_separation"])
    print("Retention ratio    :", stats["retention_ratio"])
    print("Layer               :", stats["layer_index"])


if __name__ == "__main__":
    main()