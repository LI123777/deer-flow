# Live DashScope Long-Prefix (>= 2,000 Tokens) Explicit vs Implicit Cache Probe

- **Model**: `qwen-plus` (isolated per-arm system prompt salt to prevent cross-arm cache leakage)

| Arm | Overall Hit Rate | Warm-Turn Hit Rate (T2-T4) | Total Input / Cache Read / Output | Real Bill (CNY) | Non-Invasive |
| --- | ---: | ---: | ---: | ---: | :---: |
| `implicit` (`explicit_cache_breakpoints=False`) | 23.8% | 31.4% | 16137 / 3840 / 195 | ¥0.010842 | True |
| `explicit` (`explicit_cache_breakpoints=True`) | 74.0% | 97.7% | 16128 / 11933 / 199 | ¥0.005663 | True |
