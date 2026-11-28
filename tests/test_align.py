import numpy as np

from face_align.align import fit_similarity, warp_affine

def test_identity_fit():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    m = fit_similarity(pts, pts)
    np.testing.assert_allclose(m[:2, :2], np.eye(2), atol=1e-6)

def test_warp_keeps_shape():
    img = np.arange(64, dtype=np.uint8).reshape(8, 8)
    out = warp_affine(img, np.eye(3), size=(8, 8))
    assert out.shape == (8, 8)
    np.testing.assert_array_equal(out, img)
