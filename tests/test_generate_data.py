import numpy as np

import generate_data


def test_large_catalogs_get_unique_names():
    products = generate_data.build_catalog(np.random.default_rng(0), "2022-01", "2025-09", 1200)
    assert len({p["handle"] for p in products}) == 1200
