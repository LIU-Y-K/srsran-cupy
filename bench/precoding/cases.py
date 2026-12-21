"""Unified layer, port and transform timings."""
from functools import partial


def workloads(xp):
    import numpy as np
    from srsran_cupy import precoding as pc

    host = np.random.default_rng(81221).choice([1, -1, 1j, -1j], 1200).astype(np.complex64)
    word = xp.asarray(host)
    layers = word.reshape(-1, 2).T.copy()
    weights = pc.PrecodingWeightMatrix(2, 2, xp.asarray([[1, 1j], [1, -1j]], dtype=xp.complex64))
    ports = xp.stack([layers[0] + layers[1], 1j * (layers[0] - layers[1])])
    yield "2 layers 2 ports", [2, 2, 600], {
        "map_layers": (word, partial(pc.map_layers, [word], num_layers=2),
                       lambda out: xp.testing.assert_array_equal(out, layers)),
        "demap_layers": (layers, lambda: pc.demap_layers(layers, num_codewords=1, input_layout="layer_first")[0],
                         lambda out: xp.testing.assert_array_equal(out, word)),
        "apply_precoding": ((layers, weights.data), partial(pc.apply_precoding, layers, weights),
                            lambda out: xp.testing.assert_array_equal(out, ports)),
    }
    transform = pc.TransformPrecoder()
    spectrum = xp.asarray(np.fft.fft(host, norm="ortho"), dtype=xp.complex64)
    yield "DFT 100 RB", [100], {
        "transform": (word, partial(transform.precode_ofdm_symbol, word),
                      lambda out: xp.testing.assert_allclose(out, spectrum, rtol=1e-5, atol=1e-5)),
        "inverse_transform": (spectrum, partial(transform.deprecode_ofdm_symbol, spectrum),
                              lambda out: xp.testing.assert_allclose(out, word, rtol=1e-5, atol=1e-5)),
    }
