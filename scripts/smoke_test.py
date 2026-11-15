"""Tinker smoke test: check auth, list models, and sample one C++ solution.

Usage:
    python scripts/smoke_test.py                      # list models only
    python scripts/smoke_test.py Qwen/Qwen3.5-4B      # also sample once from that model
"""

import sys

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

PROBLEM = """Read an integer n (1 <= n <= 10^5) followed by n integers a_i (|a_i| <= 10^9).
Print the maximum sum of a non-empty contiguous subarray.
Write a complete C++17 solution that reads stdin and writes stdout, in a single ```cpp code block."""


def main() -> None:
    service = tinker.ServiceClient()  # reads TINKER_API_KEY
    caps = tinker.RestClient().get_server_capabilities().result()
    print(f"{'model':45} {'ctx':>8} train sample")
    for m in sorted(caps.supported_models, key=lambda m: m.model_name or ""):
        print(f"{m.model_name:45} {m.max_context_length or 0:>8} {str(m.trainable):5} {m.sampleable}")

    if len(sys.argv) < 2:
        return

    model = sys.argv[1]
    renderer = renderers.get_renderer(
        model_info.get_recommended_renderer_name(model), get_tokenizer(model), model_name=model
    )
    sampler = service.create_sampling_client(base_model=model)
    prompt = renderer.build_generation_prompt([{"role": "user", "content": PROBLEM}])
    params = tinker.SamplingParams(
        max_tokens=4096, temperature=0.6, stop=renderer.get_stop_sequences()
    )
    resp = sampler.sample(prompt=prompt, num_samples=1, sampling_params=params).result()
    msg, _ = renderer.parse_response(resp.sequences[0].tokens)
    print("\n===== sample =====\n", msg["content"])


if __name__ == "__main__":
    main()
