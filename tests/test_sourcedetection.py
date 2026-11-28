import pytest
from .conftest import TEST_CONFIG

# iop4lib config
import iop4lib.config
iop4conf = iop4lib.Config(config_path=TEST_CONFIG)

# other imports
from pytest import approx

# logging
import logging
logger = logging.getLogger(__name__)


def test_star_like_fwhm():
    """ The image fwhm is estimated from star-like detections only (no cosmic rays or satellite trails) """
    import warnings
    import numpy as np
    import astropy.units as u
    from photutils.psf import fit_fwhm
    from iop4lib.utils.sourcedetection import get_segmentation, get_cat_sources_from_segment_map, is_star_like

    rng = np.random.default_rng(0)
    y, x = np.mgrid[:400, :400]
    sigma = 4/2.355 # stars with fwhm 4 px (2" at 0.5"/px)
    data = rng.normal(0, 1, x.shape)
    for x0, y0 in rng.uniform(20, 380, (10, 2)):
        data += 300*np.exp(-((x-x0)**2+(y-y0)**2)/(2*sigma**2))
    for x0, y0 in rng.integers(10, 390, (40, 2)): # cosmic rays, more numerous than the stars
        data[y0, x0] += 500
    data += 50*np.exp(-(y-0.5*x-50)**2/(2*1.5**2)) # satellite trail

    segment_map, convolved_data = get_segmentation(data, fwhm=1, npixels=6, threshold=4)
    _, positions, tb = get_cat_sources_from_segment_map(segment_map, data, convolved_data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fwhms = fit_fwhm(data, xypos=positions, fwhm=6, fit_shape=13) * u.pix

    with u.set_enabled_equivalencies(u.pixel_scale(0.5*u.arcsec/u.pix)):
        star_like = is_star_like(fwhms, tb['elongation'])

    assert np.nanmedian(fwhms).value < 2 # all detections: dominated by the cosmic rays
    assert np.sum(star_like) == 10 # only the stars
    assert np.nanmedian(fwhms[star_like]).value == approx(4, rel=0.1)


def test_near_saturated():
    """ Detections on or near a saturated star are flagged, scaled by its size; saturated pixels without detections (e.g. a bad row) are ignored """
    import numpy as np
    from iop4lib.utils.sourcedetection import near_saturated

    saturated = np.zeros((400, 400), dtype=bool)
    saturated[98:103, 98:103] = True # saturated star of 25 px: excluded within 8*5 = 40 px
    saturated[0, :] = True # bad row, no detection on it

    positions = np.array([[100, 100], # the saturated star
                          [130, 100], # halo or spike piece, 30 px away
                          [160, 100], # star 60 px away
                          [200, 10]]) # star 9 px from the bad row
    assert list(near_saturated(positions, saturated)) == [True, True, False, False]
