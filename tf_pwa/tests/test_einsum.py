import numpy as np

from tf_pwa.einsum import einsum


def test_einsum():

    args = (
        np.random.random((2, 3, 4)),
        np.random.random((4, 3)),
        np.random.random((3, 2, 4)),
    )
    a = einsum("abc,cd,def->abef", *args)
    b = np.einsum("abc,cd,def->abef", *args)
    assert np.allclose(a, b)

    args = (
        np.random.random((2, 3, 4)),
        np.random.random((4, 3)),
        np.random.random((3, 3, 2, 4)),
        np.random.random((2, 3)),
    )
    a = einsum("abc,cd,bdef,eg->agf", *args)
    b = np.einsum("abc,cd,bdef,eg->agf", *args)
    assert np.allclose(a, b)

    args = (
        np.random.random((2, 3, 2, 3, 2, 3)),
        np.random.random((2, 2, 3, 3, 2)),
    )
    b = np.einsum("abcdef,cedba->f", *args)
    a = einsum("abcdef,cedba->f", *args)
    assert np.allclose(a, b)
