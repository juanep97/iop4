import pytest
from pathlib import Path

from .conftest import TEST_CONFIG

# iop4lib config
import iop4lib.config
iop4conf = iop4lib.Config(config_path=TEST_CONFIG)

# other imports
import os
from pytest import approx

# logging
import logging
logger = logging.getLogger(__name__)

# fixtures
from .fixtures import load_test_catalog


@pytest.mark.django_db(transaction=True)
def test_testdata(testdata):
    """Test that the test data is available"""
    assert (os.path.exists(Path(iop4conf.datadir) / "raw" / "OSN-T090"))

@pytest.mark.django_db(transaction=True)
def test_testconfig_testdb(load_test_catalog):
    """ Check that the DB is clean (it should be the test database), if it is not, all test will fail """
    from iop4lib.db import Epoch, RawFit, ReducedFit, MasterBias, MasterFlat, AperPhotResult, PhotoPolResult, AstroSource
    assert (hasattr(iop4conf, "basedir"))
    assert (hasattr(iop4conf, "datadir"))
    assert (hasattr(iop4conf, "db_path"))
    assert (hasattr(iop4conf, "config_path"))
    assert (Path(iop4conf.datadir).name == "iop4testdata")
    assert (Path(iop4conf.config_path).name == "config.tests.yaml")
    assert ("test" in Path(iop4conf.db_path).name)
    assert (Epoch.objects.count() == 0)
    assert (RawFit.objects.count() == 0)
    assert (ReducedFit.objects.count() == 0)
    assert (MasterBias.objects.count() == 0)
    assert (MasterFlat.objects.count() == 0)
    assert (AperPhotResult.objects.count() == 0)
    assert (PhotoPolResult.objects.count() == 0)

    # there should be some test sources in the DB, and their calibrators
    assert AstroSource.objects.count() > 0

@pytest.mark.django_db(transaction=True)
def test_catalog(load_test_catalog):
    """Test that test catalog
    Check that reference values we are using in other tests did not change since
    we included them.
    """
    from iop4lib.db import AstroSource
    src = AstroSource.objects.get(name="Hiltner960")
    assert src.mag_R == approx(9.786)
    assert src.p == approx(5.21/100)
    assert src.chi == approx(54.54)

def test_astrosource_metadata_validation():
    """ Check the validation of AstroSource metadata keys and values """
    from iop4lib.db import AstroSource

    for valid in [
        {"DIPOL.polarimetry.only_pair": "O"},
        {"polarimetry.sigma_clip": False},
        {"mask_other_sources": True},
        {"other_masks": [{"ra": "10h31m22.21s", "dec": "+74d41m54.28s", "r": "3 arcsec"}]},
        {"fit_centroid": False},
        {"aperture_radius": "2 arcsec"},
    ]:
        AstroSource.validate_metadata(valid)

    for invalid in [
        {"DIPOL.polarimetry.only_pair": "X"},
        {"polarimetry.sigma_clip": "no"},
        {"mask_other_sources": "no"},
        {"fit_centroid": "no"},
        {"other_masks": [{"ra": "10h31m22.21s", "dec": "+74d41m54.28s"}]},
        {"aperture_radius": "2 pix"},
        {"unknown_key": True},
    ]:
        with pytest.raises(ValueError):
            AstroSource.validate_metadata(invalid)

    with pytest.raises(TypeError):
        AstroSource.validate_metadata(["fit_centroid"])

def test_polarimetry_sigma_clip():
    """ The polarimetry fit ignores nan points and discards outliers, unless called with sigma_clip=False """
    import numpy as np
    from iop4lib.utils.polarization import compute_stokes_HWP_fit_full

    theta = np.arange(0, 360, 22.5)
    F = 0.03*np.cos(np.deg2rad(4*theta)) - 0.02*np.sin(np.deg2rad(4*theta))
    F = F + np.random.default_rng(0).normal(0, 0.002, len(theta))
    FO, FE = 1e4*(1+F), 1e4*(1-F)
    FO[2] = np.nan # missing point
    FO[3] *= 1.2 # outlier
    dFO = dFE = np.full(len(theta), 20.0)

    # fit_full, since its model depends on the position of the points in the array.
    # Guards against regressions where a nan or discarded point shifts the O/E
    # split of get_func (E points fitted with the O model), see #222.
    _, stats_clip = compute_stokes_HWP_fit_full(theta=theta, FO=FO, FE=FE, dFO=dFO, dFE=dFE)
    _, stats_noclip = compute_stokes_HWP_fit_full(theta=theta, FO=FO, FE=FE, dFO=dFO, dFE=dFE, sigma_clip=False)

    _, q_clip, u_clip = stats_clip["popt"]
    _, q_noclip, u_noclip = stats_noclip["popt"]

    # the outlier biases the fit only if it is not discarded
    assert np.hypot(q_clip-0.03, u_clip+0.02) < 0.003
    assert np.hypot(q_noclip-0.03, u_noclip+0.02) > 0.005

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

@pytest.mark.django_db(transaction=True)
def test_host_correction_data_load(load_test_catalog):
    r""" Check that the host correction data can be correctly loaded """
    from iop4lib.db import AstroSource
    from iop4lib.utils.photometry import get_host_correction

    val, err = get_host_correction(AstroSource.objects.get(name="2200+420"), 6, 4)

    assert val is not None
    assert val == approx(1.22)
    assert err == approx(0.03)

@pytest.mark.django_db(transaction=True)
def test_iop4_script():
    """ Test that the iop4 script is available """
    import subprocess
    assert subprocess.run(["iop4", "--help"]).returncode == 0, "iop4 help invokation"
    assert subprocess.run(["iop4", "--check-config"]).returncode == 0, "iop4 configuration check"


def _load_version_module_from(dest):
    """ Copy iop4lib/version.py to `dest` and import it from there """
    import shutil
    import importlib.util
    import iop4lib.version

    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(iop4lib.version.__file__, dest)

    spec = importlib.util.spec_from_file_location("version_copy", dest)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_version_without_git(tmp_path, monkeypatch):
    """ Without git (e.g. non-editable installs), use the installed version.

    Regression test for PR #141 (git was required at import time).
    """
    monkeypatch.setenv("PATH", "")
    version = _load_version_module_from(tmp_path / "iop4lib" / "version.py")

    assert version.GIT_COMMIT_HASH is None
    assert version.GIT_BRANCH is None
    assert version.GIT_DESCRIBE == version.__version__

def test_version_in_unrelated_git_repo(tmp_path):
    """ The git info of an unrelated repo containing IOP4 must not be used.

    See `test_version_without_git`.
    """
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@test",
         "commit", "-q", "--allow-empty", "-m", "init"],
        cwd=tmp_path, check=True,
    )

    dest = tmp_path / "venv" / "site-packages" / "iop4lib" / "version.py"
    version = _load_version_module_from(dest)

    assert version.GIT_COMMIT_HASH is None
    assert version.GIT_DESCRIBE == version.__version__
