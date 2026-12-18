"""Group 4 scrambling through groups 2, 8 and 5 back to the original bits."""
import numpy as np
import pytest

from srsran_cupy import channel_estimation, modulation, precoding, sequences
from srsran_cupy.common.backend import to_host, xp


def check_array(value, shape, dtype):
    assert isinstance(value, xp.ndarray) and value.dtype == dtype and value.shape == shape
    if xp.__name__ == "cupy":
        assert value.device.id == xp.cuda.runtime.getDevice()


@pytest.mark.integration
@pytest.mark.parametrize("scheme", list(modulation.ModulationScheme), ids=lambda scheme: scheme.name)
def test_scrambled_two_layer_round_trip(scheme):
    n_re = 257
    nbits = 2 * n_re * scheme.bits_per_symbol
    c_init, offset = 0x12345678, 37
    original = np.random.default_rng(20261216).integers(0, 2, nbits, dtype=np.uint8)
    bits = xp.asarray(original)
    scrambled = sequences.gold_xor(bits, c_init, offset)
    check_array(scrambled, (nbits,), xp.uint8)
    packed = modulation.BitBuffer.from_unpacked(scrambled)
    word = modulation.ModulationMapper().modulate(packed, scheme)
    check_array(word, (2 * n_re,), xp.complex64)
    layers = precoding.map_layers([word], num_layers=2)
    check_array(layers, (2, n_re), xp.complex64)

    # Different gains expose a variance permutation even in the absence of AWGN.
    gains = xp.asarray([1, 2j], dtype=xp.complex64)
    equalized, noise = channel_estimation.equalize(
        gains[:, None] * layers, xp.diag(gains), 1 / 256, algorithm="ZF")
    check_array(equalized, layers.shape, xp.complex64)
    check_array(noise, layers.shape, xp.float32)
    recovered, = precoding.demap_layers(equalized, num_codewords=1, input_layout="layer_first")
    variances = noise.T.reshape(-1)
    check_array(recovered, word.shape, xp.complex64)
    check_array(variances, word.shape, xp.float32)
    llrs = modulation.DemodulationMapper().demodulate_soft(recovered, variances, scheme)
    check_array(llrs, (nbits,), xp.int8)
    soft = modulation.Descrambler().descramble_soft(llrs, c_init=c_init, offset=offset)
    check_array(soft, (nbits,), xp.int8)
    decision = modulation.hard_decision(soft)
    check_array(decision.bits, (nbits,), xp.uint8)

    reference = modulation.Scrambler().scramble_bits(bits, c_init=c_init, offset=offset)
    check_array(reference, (nbits,), xp.uint8)
    xp.testing.assert_array_equal(scrambled, reference)
    np.testing.assert_array_equal(to_host(packed.to_packed_aligned()), np.packbits(to_host(scrambled)))
    xp.testing.assert_array_equal(layers, word.reshape(-1, 2).T)
    xp.testing.assert_array_equal(recovered, equalized.T.reshape(-1))
    np.testing.assert_array_equal(to_host(variances), np.tile([1 / 256, 1 / 1024], n_re))
    assert bool(xp.all((llrs >= -120) & (llrs <= 120) & (llrs != 0)))
    xp.testing.assert_array_equal(llrs < 0, scrambled)
    assert decision.has_no_zeros and decision.length_bits == nbits
    np.testing.assert_array_equal(to_host(soft) < 0, original)
    np.testing.assert_array_equal(to_host(decision.bits), original)
