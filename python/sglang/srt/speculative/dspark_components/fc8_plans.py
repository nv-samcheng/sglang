"""Private DS7 FC8 configurations, precomputed for the observed shapes."""

METHOD = "matched"
SPEC_SHA = "5d235631752d79e6ea50f5177d845570dc998ac590c6f7c4436e5285eaf64745"
PLANS = {
    64: {"tile": 18, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    96: {"tile": 33, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    128: {"tile": 24, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    160: {"tile": 502, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    192: {"tile": 232, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    224: {"tile": 509, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    240: {"tile": 511, "cluster": 4, "stages": 35, "custom": 1, "splits": 3},
    256: {"tile": 587, "cluster": 6, "stages": 35, "custom": 3, "splits": 3},
    272: {"tile": 500, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    288: {"tile": 502, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    304: {"tile": 502, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    320: {"tile": 232, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    352: {"tile": 232, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    384: {"tile": 232, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    448: {"tile": 513, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
    512: {"tile": 513, "cluster": 6, "stages": 35, "custom": 3, "splits": 1},
}
