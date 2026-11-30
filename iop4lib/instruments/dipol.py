# iop4lib config
import iop4lib.config
iop4conf = iop4lib.Config(config_db=False)

# django imports

# other imports
import os
from pathlib import Path
import re
import astrometry
import numpy as np
import matplotlib as mplt
import matplotlib.patheffects
import astropy.units as u
from photutils.aperture import CircularAperture
from astropy.wcs.utils import fit_wcs_from_points
from astropy.coordinates import SkyCoord, Angle
import itertools
import yaml
from importlib import resources
from collections.abc import Iterable
import random
from astropy.time import Time

# iop4lib imports
from iop4lib.enums import IMGTYPES, BANDS, OBSMODES, SRCTYPES
from .instrument import InstrumentHWP
from iop4lib.utils import get_angle_from_history, build_wcs_centered_on, get_simbad_sources
from iop4lib.utils.sourcedetection import get_segmentation, get_cat_sources_from_segment_map, get_bkg
from iop4lib.utils.plotting import imshow_w_sources, plot_preview_astrometry
from iop4lib.utils.astrometry import BuildWCSResult
from iop4lib.telescopes import OSNT090
from iop4lib.utils.polarization import (
    compute_stokes_HWP_fit_rel_nonideal,
    compute_stokes_HWP_fit_1pair_rel,
)

# logging
import logging
logger = logging.getLogger(__name__)

from iop4lib.typing import *

class DIPOL(InstrumentHWP):

    name = "DIPOL"
    telescope = OSNT090.name

    instrument_kw_L = ["ASI Camera (1)"]

    reference_binning = 2 # 2x2
    arcsec_per_pix = 0.134
    field_width_arcmin = 9.22
    field_height_arcmin = 6.28 
    
    gain_e_adu = 1

    saturation_level = 65000 # saturates at 65532; a bit lower to include stars peaking just below it

    required_masters = ['masterbias', 'masterflat', 'masterdark']

    # pre computed pairs distances to use in the astrometric calibrations
    # obtained from calibrated photometry fields (see CAFOS comments on how to 
    # recompute)
    
    disp_sign_mean = np.array([-209,  13]) # actually median
    disp_sign_std = np.array([12, 16]) # actually approx 0.05, 0.95 pcts
    disp_mean, disp_std = np.abs(disp_sign_mean), np.abs(disp_sign_std)

    # pre computed image angle from ~500 full photometric fields (which dont need it as input)
    # In [19]: np.quantile(angle_L,[(1-0.9973)/2,(1-0.9545)/2,(1-0.6827)/2])
    # Out[19]: array([176.85992732, 177.06814576, 177.34785346])

    # In [20]: np.quantile(angle_L,[1-(1-0.9973)/2,1-(1-0.9545)/2,1-(1-0.6827)/2])
    # Out[20]: array([181.73222701, 181.51777191, 181.36541356])

    # In [21]: np.mean(angle_L), np.median(angle_L), np.std(angle_L)
    # Out[21]: (179.08971366048235, 177.6282921156412, 1.9341471640122656)

    default_pol_method = compute_stokes_HWP_fit_rel_nonideal, compute_stokes_HWP_fit_1pair_rel

    rot_angles_expected = {0.0, 22.5, 45.0, 67.5, 90.0, 112.5, 135.0, 157.5, 180.0, 202.5, 225.0, 247.5, 270.0, 292.5, 315.0, 337.5}
    min_rot_angles_required = 8

    default_sky_angle = 177.6
    default_sky_angle_std = 2.3

    @classmethod
    def classify_juliandate_rawfit(cls, rawfit: 'RawFit'):
        """
        DIPOL files have JD keyword
        """
        import astropy.io.fits as fits
        jd = fits.getheader(rawfit.filepath, ext=0)["JD"]
        rawfit.juliandate = jd


    @classmethod
    def classify_imgtype_rawfit(cls, rawfit: 'RawFit'):
        """
        DIPOL files have IMAGETYP keyword: Light Frame (it can b, Bias Frame

        """
        from iop4lib.db.rawfit import RawFit
        import astropy.io.fits as fits

        with fits.open(rawfit.filepath) as hdul:
            if hdul[0].header['IMAGETYP'] == 'Bias Frame':
                rawfit.imgtype = IMGTYPES.BIAS
            elif hdul[0].header['IMAGETYP'] == 'Dark Frame':
                rawfit.imgtype = IMGTYPES.DARK
            elif hdul[0].header['IMAGETYP'] == 'Flat Field':
                rawfit.imgtype = IMGTYPES.FLAT
            elif hdul[0].header['IMAGETYP'] == 'Light Frame':
                if 'skyflat' in rawfit.header['OBJECT'].lower():
                    rawfit.imgtype = IMGTYPES.FLAT
                else:
                    rawfit.imgtype = IMGTYPES.LIGHT
            else:
                logger.error(f"Unknown image type for {rawfit.fileloc}.")
                rawfit.imgtype = IMGTYPES.ERROR
                raise ValueError

    @classmethod
    def classify_band_rawfit(cls, rawfit: 'RawFit'):
        """
            .. warning: 
                Red is in a differnt photometric system.
        """

        from iop4lib.db.rawfit import RawFit

        if 'FILTER' not in rawfit.header:
            if rawfit.imgtype == IMGTYPES.BIAS or rawfit.imgtype == IMGTYPES.DARK:
                rawfit.band = BANDS.NONE
            else:
                rawfit.band = BANDS.ERROR
                raise ValueError(f"Missing FILTER keyword for {rawfit.fileloc} which is not a bias or dark (it is a {rawfit.imgtype}).")
        elif rawfit.header['FILTER'] == "Red":  # TODO: they are not exacty red, they are in a different photometric system. Conversion must be implemented.
            rawfit.band = BANDS.R
        elif rawfit.header['FILTER'] == "Green":
            rawfit.band = BANDS.V
        elif rawfit.header['FILTER'] == "Blue":
            rawfit.band = BANDS.B
        else:
            rawfit.band = BANDS.ERROR
            raise ValueError(f"Unknown FILTER keyword for {rawfit.fileloc}: {rawfit.header['FILTER']}.")
    

    @classmethod
    def classify_obsmode_rawfit(cls, rawfit: 'RawFit'):
        """
        As of 2023-10-28, DIPOL polarimetry files have NOTES keyword with the angle like 'xxxx deg',
        photometry files have empty NOTES keyword.
        """

        if 'NOTES' in rawfit.header and not 'deg' in rawfit.header['NOTES']:
            rawfit.obsmode = OBSMODES.PHOTOMETRY
        else:
            rawfit.obsmode = OBSMODES.POLARIMETRY
            try:
                rawfit.rotangle = float(rawfit.header['NOTES'].split(' ')[0])
            except Exception as e:
                logger.error(f"Error parsing NOTES keyword for {rawfit.fileloc} as a float: {e}.")


    @classmethod
    def request_master(cls, rawfit, model, other_epochs=False):
        r""" Overriden to handle polarymetry subcuts.
        
        For DIPOL PHOTOMETRY files, everything should be the same as in the 
        parent class.

        For some DIPOL POLARIMETRY files (full field ones), also.
        
        However, there are some that are a subcut of the full field, so when 
        associating master calibration files, we need to search a different 
        size of images, then apply the right subcut.
        
        The cut position is saved in the raw image headers as 
            XORGSUBF 	0
            YORGSUBF 	0
        """

        master = super().request_master(rawfit, model, other_epochs=other_epochs)
        
        if rawfit.obsmode == OBSMODES.PHOTOMETRY:
            return master
        
        # POLARIMETRY (see docstring)
        # Sometimes, polarimetry images are a subcut of the full field.
        # In those cases, we will search for a full-field image.
        # But if there was some with the same size, we can just return them, too.

        if master:
            return master

        logger.warning("I could not find a master with same size, searching for any size")

        from iop4lib.db import RawFit

        rf_vals = RawFit.objects.filter(id=rawfit.id).values().get()
        args = {k:rf_vals[k] for k in rf_vals if k in model.margs_kwL}
        
        args.pop("exptime", None) # exptime might be a building keyword (for flats and darks), but masters with different exptime can be applied
        args["epoch"] = rawfit.epoch # from .values() we only get epoch__id 

        if rawfit.header.get("XORGSUBF") or rawfit.header.get("YORGSUBF"):
            logger.warning("Checking for flats of any imgsize")
            args.pop("imgsize")

        master = model.objects.filter(**args, flags__hasnot=model.FLAGS.IGNORE).first()
        
        if master is None and other_epochs == True:
            args.pop("epoch")

            master_other_epochs = np.array(model.objects.filter(**args, flags__hasnot=model.FLAGS.IGNORE).all())

            if len(master_other_epochs) == 0:
                logger.debug(f"No {model._meta.verbose_name} for {args} in DB, None will be returned.")
                return None
            
            master_other_epochs_jyear = np.array([md.epoch.jyear for md in master_other_epochs])
            master = master_other_epochs[np.argsort(np.abs(master_other_epochs_jyear - rawfit.epoch.jyear))[0]]
            
            if (master.epoch.jyear - rawfit.epoch.jyear) > 7/365:
                logger.warning(f"{model._meta.verbose_name} from epoch {master.epoch} is more than 1 week away from epoch {rawfit.epoch}.")
                        
        return master

    @classmethod
    def apply_masters(cls, reducedfit):
        """ Overriden for DIPOL (see DIPOL.request_master).
        
        The cut position is saved in the raw fit header as:
            XORGSUBF 	1500
            YORGSUBF 	1000
        """

        # XORGSUBF might be 1-indexed, but 1px offset does not matter

        x_start = reducedfit.rawfit.header['XORGSUBF']
        y_start = reducedfit.rawfit.header['YORGSUBF']

        x_end = x_start + reducedfit.rawfit.header['NAXIS1']
        y_end = y_start + reducedfit.rawfit.header['NAXIS2']

        idx = np.s_[y_start:y_end, x_start:x_end]

        import astropy.io.fits as fits

        logger.debug(f"{reducedfit}: applying masters")

        rf_data = fits.getdata(reducedfit.rawfit.filepath)
        mb_data = fits.getdata(reducedfit.masterbias.filepath)

        if reducedfit.obsmode == OBSMODES.PHOTOMETRY:
            mf_data = fits.getdata(reducedfit.masterflat.filepath)
        elif cls.get_rawfit_hint_field_width_arcmin(reducedfit.rawfit) > 6.0:
            # it should not matter much since we are using *_rel methods, but it
            # matters for photometry and zero-points
            mf_data = fits.getdata(reducedfit.masterflat.filepath)
        else: # no flat fielding for polarimetry-only
            mf_data = 1.0

        if reducedfit.masterdark is not None:
            md_dark = fits.getdata(reducedfit.masterdark.filepath)
        else :
            logger.warning(f"{reducedfit}: no masterdark found, assuming dark current = 0, is this a CCD camera and it's cold?")
            md_dark = 0.0

        if hasattr(mb_data, 'shape') and rf_data.shape != mb_data.shape:
            mb_data = mb_data[idx]
            
        if hasattr(mf_data, 'shape') and rf_data.shape != mf_data.shape:
            mf_data = mf_data[idx]

        if hasattr(md_dark, 'shape') and rf_data.shape != md_dark.shape:
            md_dark = md_dark[idx]
            
        data_new = (rf_data - mb_data - md_dark*reducedfit.rawfit.exptime) / mf_data

        header_new = fits.Header()

        if not os.path.exists(os.path.dirname(reducedfit.filepath)):
            logger.debug(f"{reducedfit}: creating directory {os.path.dirname(reducedfit.filepath)}")
            os.makedirs(os.path.dirname(reducedfit.filepath))
        
        fits.writeto(reducedfit.filepath, data_new, header=header_new, overwrite=True)


    @classmethod
    def get_header_hintobject(self, rawfit: 'RawFit'):
        r""" Overriden for DIPOL, which are using the convention for the other_names field. 
        
        The regex used has been obtained from the notebook checking all keywords.
        """
        

        from iop4lib.db import AstroSource

        # # update: from ~ 01/2025, dipol has TELRA and TELDEC fields, bu they are not correct until ??
        # header = rawfit.header
        # if 'TELRA' in header and 'TELDEC' in header:
        #     hint_coord = SkyCoord(Angle(rawfit.header['TELRA'], unit=u.deg), Angle(rawfit.header['TELDEC'], unit=u.deg), frame='icrs')
        #     cat = list(AstroSource.objects.filter(is_calibrator=False).all())
        #     cat_coords = SkyCoord([src.ra_hms for src in cat], [src.dec_dms for src in cat], unit=(u.hourangle, u.deg))
        #     idx, sep3d, _ = match_coordinates_sky(hint_coord, cat_coords)
        #     return cat[idx]

        catalog = AstroSource.objects.exclude(is_calibrator=True).all()

        #pattern = re.compile(r"^([a-zA-Z0-9]{4,}|[a-zA-Z0-9]{1,3}(_[a-zA-Z0-9]+)?)(?=_|$)")
        pattern = re.compile(r"^([a-zA-Z0-9]{1,3}_[a-zA-Z0-9]+|[a-zA-Z0-9]{4,})(?=_|$)")
        
        obj_kw = rawfit.header['OBJECT']
        
        match = pattern.match(obj_kw)

        def get_invariable_str(s):
            return s.replace(' ', '').replace('-','').replace('+','').replace('_','').upper()

        if match:
            
            search_str = match.group(0)
            
            for source in catalog:
                if not source.other_names_list:
                    continue
                if any([get_invariable_str(search_str) in get_invariable_str(other_name) for other_name in source.other_names_list]):
                    return source
 
            for source in catalog:
                if get_invariable_str(search_str) in get_invariable_str(source.name):
                    return source
                
        return None
      
    
    @classmethod
    def get_header_hintcoord(cls, rawfit):
        """ Overriden for DIPOL

        As of 2023-10-23, DIPOL does not inclide RA and DEC in the header, RA and DEC will be derived from the object name.
        """

        from iop4lib.db import AstroSource
        
        # From ~ 01/2025, DIPOL files should have TELRA and TELDEC fields
        header = rawfit.header
        if 'TELRA' in header and 'TELDEC' in header:
            return SkyCoord(Angle(rawfit.header['TELRA'], unit=u.hour), Angle(rawfit.header['TELDEC'], unit=u.deg), frame='icrs')
        
        return rawfit.header_hintobject.coord            
            
        
    @classmethod
    def get_astrometry_size_hint(cls, rawfit: 'RawFit'):
        """ Implement Instrument.get_astrometry_size_hint for DIPOL.

            For DIPOL in OSN-T090, according to preliminary investigation of OSN crew is:
                Las posiciones que he tomado y el ángulo de rotación en cada caso son estos:
                Dec= -10º HA=+3h  rotación=-177.3º
                Zenit rotación=-177.3º
                Dec=+60º HA=-6h rotación=-177.7º
                Dec=+70º HA=+5h rotación=-177.2º

                El campo es de 9.22 x 6.28 arcmin y el tamaño de pixel de 0.134"/pix

                El ángulo de la imagen cambia muy poco entre las posiciones muy separadas del telescopio, y es de 177.5º ± 0.3º
                Así que como mucho se produce un error de ± 0.3º en las imágenes, y el punto cero es de 2.5º.
        """
    
        rawfit_arcsec_per_pix = cls.get_rawfit_hint_arcsec_per_pix(rawfit)

        return astrometry.SizeHint(
            lower_arcsec_per_pixel=rawfit_arcsec_per_pix*0.95, 
            upper_arcsec_per_pixel=rawfit_arcsec_per_pix*1.05,
        )
    
    @classmethod
    def get_astrometry_position_hint(cls, rawfit: 'RawFit', n_field_width=1.5, hintsep=None):
        """ Get the position hint from the FITS header as an astrometry.PositionHint.
        
        Parameters
        ----------
        n_field_width: float, optional
            The search radius in units of field width. Default is 1.5.
        hintsep: Quantity, optional
            The search radius in units of degrees.
        """        

        hintcoord = cls.get_header_hintobject(rawfit).coord #cls.get_header_hintcoord(rawfit)
        
        if hintsep is None:
            hintsep = (n_field_width * cls.get_rawfit_hint_field_width_arcmin(rawfit)*u.Unit("arcmin"))

        return astrometry.PositionHint(ra_deg=hintcoord.ra.deg, dec_deg=hintcoord.dec.deg, radius_deg=hintsep.to_value(u.deg))
    
    @classmethod
    def has_pairs(cls, fit_instance: Union['ReducedFit', 'RawFit']) -> bool:
        """ DIPOL ALWAYS HAS PAIRS """
        return True





    @classmethod
    def _estimate_positions_from_segments(cls, redf=None, data=None, fwhm=None, npixels=64, n_seg_threshold=3.0, centering=2/3):

        if fwhm is None:
            if redf is not None and redf.header_hintobject.srctype == SRCTYPES.STAR and redf.exptime <= 5:
                # the star might be too bright, we need to smooth the image not to get too fake sources
                fwhm = 80.0
            else:
                fwhm = 1.0

        # get the sources positions

        if data is None:
            data = redf.mdata
 
        height, width = data.shape

        bkg = get_bkg(data, filter_size=5, box_size=width//10)
        imgdata_bkg_substracted = data - bkg.background
        seg_threshold = n_seg_threshold * bkg.background_rms
        
        segment_map, convolved_data = get_segmentation(imgdata_bkg_substracted, fwhm=fwhm, npixels=npixels, threshold=seg_threshold)
        if segment_map is None:
            return list()
        else:
            seg_cat, positions, tb = get_cat_sources_from_segment_map(segment_map, imgdata_bkg_substracted, convolved_data)
        
        if centering:
            # select only the sources in the center
            cx, cy = width//2, height//2
            idx = np.abs(positions[:,0]-cx) < centering * width / 2
            idx = idx & (np.abs(positions[:,1]-cy) < centering * height / 2)
            positions = positions[idx]

        return positions

    @classmethod
    def build_wcs(cls, reducedfit: 'ReducedFit', summary_kwargs : dict = None, method=None):
        """ Overriden Instrument build_wcs.
        
        While for PHOTOMETRY observations, DIPOL has a wide field which can be astrometrically calibrated, 
        POLARIMETRY files are small with only the source field ordinary and extraordianty images in the center (to save up space).
        In some ocassions, there might be some close source also in the field.

        Therefore, to calibrate polarimetry files, we just give it a WCS centered on the source.

        For PHOTOMETRY files, we use the parent class method, but we set some custom params_to_try to account
        for the low flux and big size of the images.

        """

        if summary_kwargs is None:
            summary_kwargs = {'build_summary_images':True, 'with_simbad':True}

        if method is not None:
            logger.warning(f"Calling {method} for {reducedfit}.")
            return method(reducedfit, summary_kwargs=summary_kwargs)

        from iop4lib.db import ReducedFit, AstroSource

        target_src = reducedfit.header_hintobject


        if reducedfit.obsmode == OBSMODES.PHOTOMETRY or (
            reducedfit.obsmode == OBSMODES.POLARIMETRY and cls.get_rawfit_hint_field_width_arcmin(reducedfit.rawfit) > 6.0
        ):
            return super().build_wcs(reducedfit)
        elif reducedfit.obsmode == OBSMODES.POLARIMETRY:

            # Gather some info to perform a good decision on which methods to use

            n_estimate = len(cls._estimate_positions_from_segments(
                redf=reducedfit, n_seg_threshold=1.3, npixels=64, centering=None,
            ))

            n_estimate_centered = len(cls._estimate_positions_from_segments(
                redf=reducedfit, n_seg_threshold=1.3, npixels=64, centering=2/3,
            ))

            redf_phot = ReducedFit.objects.filter(
                instrument=reducedfit.instrument,
                sources_in_field__in=[reducedfit.header_hintobject],
                obsmode=OBSMODES.PHOTOMETRY,
                flags__has=ReducedFit.FLAGS.BUILT_REDUCED,
            ).order_by('-juliandate').first()

            n_expected_simbad_sources = None
            if iop4conf.get('use_simbad', False):
                try:
                    simbad_sources = get_simbad_sources(
                        reducedfit.header_hintobject.coord,
                        radius=reducedfit.width*cls.arcsec_per_pix*u.arcsec,
                    )
                    n_expected_simbad_sources = len(simbad_sources)
                except Exception as e:
                    logger.error(
                        f"Error getting simbad sources for {reducedfit}: {e}"
                    )

            n_expected_calibrators = AstroSource.objects.filter(
                calibrates__in=[reducedfit.header_hintobject],
            ).count()

            # log the variables above

            logger.debug(f"{target_src.srctype=}")
            logger.debug(f"{n_estimate=}")
            logger.debug(f"{n_estimate_centered=}")
            logger.debug(f"{redf_phot=}")
            logger.debug(f"{n_expected_simbad_sources=}")
            logger.debug(f"{n_expected_calibrators=}")
            
            with open(resources.files("iop4lib.instruments") / "dipol_astrometry.yaml") as f:
                dipol_astrometry = yaml.safe_load(f)

            def apply_comparison(val1, val2, op):
                if op == "eq":
                    return val1 == val2
                elif op == "ne":
                    return val1 != val2
                elif op == "gt":
                    return val1 > val2
                elif op == "gte":
                    return val1 >= val2
                elif op == "lt":
                    return val1 < val2
                elif op == "lte":
                    return val1 <= val2
                elif op is None or op == "":
                    return val1 == val2

            def check_conditions(branch, context):
                if 'conds' in branch and len(branch['conds']) > 0:
                    keys, ops, vals = zip(*[(*k.split('__'),v) if '__' in k else (k,None,v) for k,v in branch['conds'].items()])
                    satisfies_conds = all([apply_comparison(context[k], v, op) for k,op,v in zip(keys, ops, vals)])
                else:
                    satisfies_conds = True
                return satisfies_conds

            def find_attempts(rules, context):
                for rule in rules:
                    if check_conditions(rule, context):
                        if 'attempts' in rule:
                            # get the attempts as a list, fetching the definitions if necessary
                            attempts = [dipol_astrometry['attempt_defs'][attempt] if isinstance(attempt, str) else attempt for attempt in rule['attempts']]
                            # filter the attempts by the conditions
                            return list(filter(lambda attempt: check_conditions(attempt, context), attempts))
                        else:
                            return find_attempts(rule['rules'], context)
                return None
        
            attempts = find_attempts(dipol_astrometry['rules'], context = {
                'n_estimate': n_estimate,
                'n_estimate_centered': n_estimate_centered,
                'n_expected_simbad_sources': n_expected_simbad_sources,
                'n_expected_calibrators': n_expected_calibrators,
                'exptime': reducedfit.exptime,
                'srctype': target_src.srctype,
                'srcname': target_src.name,
                'redf_phot': redf_phot,
            })

            
            for attempt in attempts:
                logger.debug(f"Trying attempt: {attempt} for {reducedfit}.")

                m = getattr(cls, attempt['method'])
                args = attempt['args']

                args_keys = list(args.keys())
                args_values_list = list(itertools.product(*args.values()))
                args_dict_list = [dict(zip(args_keys, args_vals)) for args_vals in args_values_list]

                build_wcs = False

                for args_dict in args_dict_list:
                    logger.info(f"Attempt: {attempt}: {m.__name__} with {args_dict} for {reducedfit}.")
                    if (build_wcs := m(reducedfit, summary_kwargs=summary_kwargs, **args_dict)):
                        break
                
                build_wcs.info["attempt"] = attempt
                build_wcs.info["m.__name__"] = m.__name__
                build_wcs.info["args"] = args_dict
                build_wcs.info["n_estimate"] = n_estimate
                build_wcs.info["n_estimate_centered"] = n_estimate_centered
                build_wcs.info["n_expected_simbad_sources"] = n_expected_simbad_sources
                build_wcs.info["n_expected_calibrators"] = n_expected_calibrators

                if build_wcs:
                    break

            return build_wcs
        
        else:
            logger.error(f"Unknown obsmode {reducedfit.obsmode} for {reducedfit}.")
            raise ValueError
            
        
    @classmethod
    def build_shotgun_params(cls, redf: 'ReducedFit', params_to_try: dict = None):

        from iop4lib.utils.astrometry import build_shotgun_param_combinations

        params = dict()

        params["keep_n_seg"] = [300]
        params["border_margin_px"] = [20]
        params["output_logodds_threshold"] = [14]
        params["n_rms_seg"] = [1.5, 1.2, 1.0]
        params["bkg_filter_size"] = [11] 
        params["bkg_box_size"] = [32]
        params["seg_fwhm"] = [1.0]
        params["npixels"] = [32, 8]
        params["seg_kernel_size"] = [None]

        params["position_hint"] = [redf.get_astrometry_position_hint()]
        params["size_hint"] = [redf.get_astrometry_size_hint()]

        disp_sign_mean = redf.hint_disp_sign_mean
        disp_std = cls.get_binning_independent_px(redf.rawfit, cls.disp_std)

        params["disp_sign_mean"] = [disp_sign_mean]
        params["disp_sign_err"] = [disp_std]

        if params_to_try:
            for k, v in params_to_try.items():
                params[k] = v if isinstance(v,Iterable) else [v]

        param_dicts_L = [dict(zip(params.keys(), values)) for values in itertools.product(*params.values())]

        param_dicts_L.append(dict(
            output_logodds_threshold=14,
            position_hint=redf.get_astrometry_position_hint(),
            size_hint=redf.get_astrometry_size_hint(),
            bkg_filter_size = 7,
            bkg_box_size = 64,
            seg_kernel_size = None,
            npixels = 64,
            seg_fwhm = 3.0, 
            n_rms_seg = 0.6, 
            keep_n_seg = 200,
            border_margin_px = 20,
            disp_sign_mean=disp_sign_mean,
            disp_sign_err=disp_std,
        ))

        param_dicts_L.append(dict(
            output_logodds_threshold=14,
            position_hint=redf.get_astrometry_position_hint(),
            size_hint=redf.get_astrometry_size_hint(),
            bkg_filter_size = 7,
            bkg_box_size = 64,
            seg_kernel_size = None,
            npixels = 64,
            seg_fwhm = 3.0, 
            n_rms_seg = 0.5, 
            keep_n_seg = 200,
            border_margin_px = 20,
            disp_sign_mean=disp_sign_mean,
            disp_sign_err=disp_std,
        ))

        param_dicts_L.append(dict(
            output_logodds_threshold=14,
            position_hint=redf.get_astrometry_position_hint(),
            size_hint=redf.get_astrometry_size_hint(),
            bkg_filter_size = 7,
            bkg_box_size = 64,
            seg_kernel_size = None,
            npixels = 128,
            seg_fwhm = 3.0, 
            n_rms_seg = 0.33, 
            keep_n_seg = 200,
            border_margin_px = 20,
            disp_sign_mean=disp_sign_mean,
            disp_sign_err=disp_std,
        ))

        random.shuffle(param_dicts_L)

        return param_dicts_L


    @classmethod
    def _build_wcs_for_polarimetry_images_photo_quads(cls, redf: 'ReducedFit', summary_kwargs : dict = None, n_seg_threshold=1.5, npixels=32, min_quad_distance=4.0, fwhm=None, centering=None, max_quad_t=1400, min_quad_area=0.03):
        
        if summary_kwargs is None:
            summary_kwargs = {'build_summary_images':True, 'with_simbad':True}

        from iop4lib.db import ReducedFit

        if (target_src := redf.header_hintobject) is None:
            raise Exception("No target source found in header, cannot build WCS.")

        # the polarimetry field

        redf_pol = redf

        # select an already solved photometry field 
        # (prefer newer with similar exptime)
        
        from django.db.models import F, ExpressionWrapper, FloatField
        from django.db.models.functions import Abs

        redf_phot = ReducedFit.objects.filter(
            instrument=redf_pol.instrument, 
            sources_in_field__in=[target_src], 
            obsmode=OBSMODES.PHOTOMETRY, 
            flags__has=ReducedFit.FLAGS.BUILT_REDUCED
        ).annotate(
            exptime_diff=Abs(ExpressionWrapper(F('exptime') - redf_pol.exptime, output_field=FloatField()))
        ).order_by('exptime_diff', '-juliandate').first()
        
        if redf_phot is None:
            logger.error(f"No astro-calibrated photometry field found for {redf_pol}.")
            return BuildWCSResult(success=False)

        logger.debug(f"Invoked with {n_seg_threshold=}, {npixels=}")

        # get the subframe of the photometry field that corresponds to this polarimetry field, (approx)
        x_start = redf_pol.rawfit.header['XORGSUBF']
        y_start = redf_pol.rawfit.header['YORGSUBF']

        x_end = x_start + redf_pol.rawfit.header['NAXIS1']
        y_end = y_start + redf_pol.rawfit.header['NAXIS2']

        idx = np.s_[y_start:y_end, x_start:x_end]

        photdata_subframe = redf_phot.mdata[idx] # if we use the hash_ish_old, which is not invariant under fliiping, we need to flip the image in y (redf_phot.mdata[idx][::-1,:])

        # find 10 brightest sources in each field

        sets_L = list()

        for redf, data in zip([redf_pol, redf_phot], [redf_pol.mdata, photdata_subframe]):

            positions = cls._estimate_positions_from_segments(redf=redf, data=data, n_seg_threshold=n_seg_threshold, npixels=npixels, centering=centering, fwhm=fwhm)
            positions = positions[:10]

            sets_L.append(positions)
        
        logger.debug(f"Using {len(sets_L[0])} sources in polarimetry field and {len(sets_L[1])} in photometry field.")

        if summary_kwargs['build_summary_images']:
            logger.debug(f"Building summary image for astrometry detected sources.")

            fig = mplt.figure.Figure(figsize=(12,6), dpi=iop4conf.mplt_default_dpi)
            axs = fig.subplots(nrows=1, ncols=2)

            for ax, data, positions in zip(axs, [redf_pol.mdata, photdata_subframe], sets_L):
                imshow_w_sources(data, pos1=positions, ax=ax)
                candidates_aps = CircularAperture(positions[:2], r=10.0)
                candidates_aps.plot(ax, color="b")
                for i, (x,y) in enumerate(positions):
                    ax.text(x, y, f"{i}", color="orange", fontdict={"size":14, "weight":"bold"})#, verticalalignment="center", horizontalalignment="center") 
                ax.plot([data.shape[1]//2], [data.shape[0]//2], '+', color='y', markersize=10)
                
            axs[0].set_title("Polarimetry field")
            axs[1].set_title("Photometry field")
            fig.savefig(Path(redf_pol.filedpropdir) / "astrometry_detected_sources.png", bbox_inches="tight")
            fig.clf()

        # Build the quads for each field
        quads_1 = np.array(list(itertools.combinations(sets_L[0], 4)))
        quads_2 = np.array(list(itertools.combinations(sets_L[1], 4)))

        # remove quads of points that have an area less than min_quad_area * area of the image

        def PolyArea(x,y):
            # order points clockwise
            idx = np.argsort(np.arctan2(y-y.mean(), x-x.mean()))
            x, y = x[idx], y[idx]
            return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
        
        quads_1 = np.array([quad for quad in quads_1 if PolyArea(quad[:,0], quad[:,1]) > min_quad_area*(redf_pol.width*redf_pol.height)])
        quads_2 = np.array([quad for quad in quads_2 if PolyArea(quad[:,0], quad[:,1]) > min_quad_area*(redf_pol.width*redf_pol.height)])

        if len(quads_1) == 0 or len(quads_2) == 0:
            logger.error(f"No quads found in {redf_pol} and {redf_phot}, returning success = False.")
            return BuildWCSResult(success=False)

        # Compute the hashes of the quads
      
        from iop4lib.utils.quadmatching import hash_ish, distance, order, qorder_ish
        hash_func, qorder = hash_ish, qorder_ish

        hashes_1 = np.array([hash_func(quad) for quad in quads_1])
        hashes_2 = np.array([hash_func(quad) for quad in quads_2])

        # Get the distance (in the hash space) between all quads

        all_indices = np.array(list(itertools.product(range(len(quads_1)),range(len(quads_2)))))
        all_distances = np.array([distance(hashes_1[i], hashes_2[j]) for i,j in all_indices])

        idx = np.argsort(all_distances)
        all_indices = all_indices[idx]
        all_distances = all_distances[idx]

        # select some nice indices (the best 5 that have less than min_quad_distance of error per quad)
 
        idx_selected = np.where(all_distances < min_quad_distance)[0] 
        indices_selected = all_indices[idx_selected]
        distances_selected = all_distances[idx_selected]
        
        if len(idx_selected) == 0:
            logger.error(f"No quads with distance < {min_quad_distance}, minimum at {min(all_distances)=} returning success = False.")
            return BuildWCSResult(success=False, wcslist=None, info={'redf_phot__pk':redf_phot.pk, 'redf_phot__fileloc':redf_phot.fileloc}) 
        else:
            idx_selected = np.argsort(distances_selected)[:5]
            indices_selected = all_indices[idx_selected]
            distances_selected = all_distances[idx_selected]


        # save the flipped status of both images

        is_redf_pol_flipped = 'FLIPSTAT' in redf_pol.rawfit.header and redf_pol.rawfit.header['FLIPSTAT'] == "Flip"
        is_redf_phot_flipped = 'FLIPSTAT' in redf_phot.rawfit.header and redf_phot.rawfit.header['FLIPSTAT'] == "Flip"

        # logger.debug(f"{is_redf_pol_flipped=}")
        # logger.debug(f"{is_redf_phot_flipped=}")

        # Get the appropiate transformation depending on whether both images are flipped or not

        from iop4lib.utils.quadmatching import find_best_transformation, distance_to_y_flip, distance_to_identity
        
        if is_redf_pol_flipped != is_redf_phot_flipped:
            dist_func =  distance_to_y_flip
            R0 = np.array([[1,0],[0,-1]])
        else:
            dist_func =  distance_to_identity
            R0 = np.array([[1,0],[0,1]])

        # get linear transforms
        logger.debug(f"Selected {len(indices_selected)} quads with distance < {min_quad_distance}. I will get the one with less deviation from the median linear transform.")

        R_L, t_L, perm_L = zip(*[find_best_transformation(quads_1[i], quads_2[j], dist_func) for i,j in indices_selected])

        # logger.debug(f"{t_L=}")
        # logger.debug(f"{R_L=}")
        

        logger.debug(f"Filtering out big translations (<{max_quad_t} px)")

        _indices_selected = indices_selected[np.array([np.linalg.norm(t) < max_quad_t for t in t_L])]

        logger.debug(f"Filtering large transformations")

        # for R, t in zip(R_L, t_L):
        #     logger.debug(f"{np.linalg.norm(t)=}, {np.linalg.norm(R-R0)=}")

        _indices_selected = indices_selected[np.array([np.linalg.norm(R-R0) < 2*np.sqrt(1-np.cos(np.deg2rad(5))) for R in R_L])]


        logger.debug(f"Filtered to {len(_indices_selected)} quads with distance < {min_quad_distance} and translation < {max_quad_t} px.")

        if len(_indices_selected) == 0:
            logger.error(f"No quads with distance < {min_quad_distance} and translation < {max_quad_t} px, building summary image of the 3 best quads and returning success = False.")

            colors = [color for color in mplt.rcParams["axes.prop_cycle"].by_key()["color"]]

            fig = mplt.figure.Figure(figsize=(12,6), dpi=iop4conf.mplt_default_dpi)
            axs = fig.subplots(nrows=1, ncols=2)

            for (i, j), color in list(zip(indices_selected, colors))[:3]: 

                tij = find_best_transformation(quads_1[i], quads_2[j], dist_func)[1]

                for ax, data, quad, positions in zip(axs, [redf_pol.mdata, photdata_subframe], [quads_1[i], quads_2[j]], sets_L):
                    imshow_w_sources(data, pos1=positions, ax=ax)
                    x, y = np.array(order(quad)).T
                    ax.fill(x, y, edgecolor='k', fill=True, facecolor=mplt.colors.to_rgba(color, alpha=0.2))
                    for pi, p in enumerate(np.array((qorder(quad)))):
                        xp = p[0]
                        yp = p[1]
                        ax.text(xp, yp, f"{pi}", fontsize=16, color=color, path_effects=[mplt.patheffects.Stroke(linewidth=1, foreground='black'), mplt.patheffects.Normal()])

                fig.suptitle(f"dist({i},{j})={distance(hash_func(quads_1[i]),hash_func(quads_2[j])):.3f}, norm(t) = {np.linalg.norm(tij):.0f} px", y=0.83)

            axs[0].set_title("Polarimetry")
            axs[1].set_title("Photometry")
            
            fig.savefig(Path(redf_pol.filedpropdir) / "astrometry_matched_quads.png", bbox_inches="tight")
            fig.clf()

            return BuildWCSResult(success=False, wcslist=None, info={'redf_phot__pk':redf_phot.pk, 'redf_phot__fileloc':redf_phot.fileloc})
        else:
            indices_selected = _indices_selected
        
        R_L, t_L, perm_L = zip(*[find_best_transformation(quads_1[i], quads_2[j], dist_func) for i,j in indices_selected])


        # get the closest one to the t_L mean
        median_t = np.median(t_L, axis=0)

        logger.debug(f"{median_t=}")

        delta_t = np.array([np.linalg.norm(t - median_t) for t in t_L])
        indices_selected = indices_selected[np.argsort(delta_t)]
        best_i, best_j = indices_selected[0]
        
        logger.debug(f"Selected the quads [{best_i},{best_j}]")

        t = t_L[np.argmin(delta_t)]
        R = R_L[np.argmin(delta_t)]
        logger.debug(f"t = {t}, R = {R}")
        logger.debug(f"det R = {np.linalg.det(R)}")

        # build_summary_images, replace indices_selected by all_indices if no R,t filtering was done.
        if summary_kwargs['build_summary_images']:
            logger.debug(f"Building summary image for quad matching.")

            colors = [color for color in mplt.rcParams["axes.prop_cycle"].by_key()["color"]]

            fig = mplt.figure.Figure(figsize=(12,6), dpi=iop4conf.mplt_default_dpi)
            axs = fig.subplots(nrows=1, ncols=2)

            for (i, j), color in list(zip(indices_selected, colors))[:1]: 
                
                tij = find_best_transformation(quads_1[i], quads_2[j], dist_func)[1]

                for ax, data, quad, positions in zip(axs, [redf_pol.mdata, photdata_subframe], [quads_1[i], quads_2[j]], sets_L):
                    imshow_w_sources(data, pos1=positions, ax=ax)
                    x, y = np.array(order(quad)).T
                    ax.fill(x, y, edgecolor='k', fill=True, facecolor=mplt.colors.to_rgba(color, alpha=0.2))
                    for pi, p in enumerate(np.array((qorder(quad)))):
                        xp = p[0]
                        yp = p[1]
                        ax.text(xp, yp, f"{pi}", fontsize=16, color=color, path_effects=[mplt.patheffects.Stroke(linewidth=1, foreground='black'), mplt.patheffects.Normal()])

                fig.suptitle(f"dist({i},{j})={distance(hash_func(quads_1[i]),hash_func(quads_2[j])):.3f}, norm(t) = {np.linalg.norm(tij):.0f} px", y=0.83)

            axs[0].set_title("Polarimetry")
            axs[1].set_title("Photometry")
            
            fig.savefig(Path(redf_pol.filedpropdir) / "astrometry_matched_quads.png", bbox_inches="tight")
            fig.clf()

        # Build the WCS

        # give an unique ordering to the quads

        quads_1 = [qorder_ish(quad) for quad in quads_1]
        quads_2 = [qorder_ish(quad) for quad in quads_2]

        # get the pre wcs with the target in the center of the image (if the image is flipped, the angle is negative)

        angle_mean, angle_std = get_angle_from_history(redf_pol, target_src)
        if is_redf_pol_flipped:
            angle = - angle_mean
        else:
            angle = angle_mean

        logger.debug(f"Using {angle=} for pre wcs.")

        # fit a wcs centered on the target source

        pre_wcs = build_wcs_centered_on((redf_pol.width//2,redf_pol.height//2), redf=redf_phot, angle=angle)

        # Get the pixel position of the quad points in the (small) polarimetry field
        pix_array_1 = np.array(list(zip(*[(x,y) for x,y in quads_1[best_i]])))

        # Get pixel positions of the quad points in the (full) photometry field
        #pix_array_2 = np.array(list(zip(*[(x+x_start,y+y_start) for x,y in quads_2[best_j]])))
        # instead of quads_2[best_j], transform quads_1[best_i] with the linear transformation, to avoid
        # incorrect permutations
        pix_array_2 = np.array(list(zip(*[(x+x_start,y+y_start) for x,y in (np.dot(R, np.array(quads_1[best_i]).T).T + t)])))

        # fit the WCS so the pixel arrays in 1 correspond to the ra/dec of the pixel array in 2
        wcs1 = fit_wcs_from_points(pix_array_1,  redf_phot.wcs1.pixel_to_world(*pix_array_2), projection=pre_wcs)
        wcs2 = fit_wcs_from_points(pix_array_1,  redf_phot.wcs2.pixel_to_world(*pix_array_2), projection=pre_wcs)

        wcslist = [wcs1, wcs2]

        if summary_kwargs['build_summary_images']:
            logger.debug(f"Building summary image for astrometry.")
            fig = mplt.figure.Figure(figsize=(6,6), dpi=iop4conf.mplt_default_dpi)
            ax = fig.subplots(nrows=1, ncols=1, subplot_kw={'projection': wcslist[0]})
            plot_preview_astrometry(redf_pol, with_simbad=True, has_pairs=True, wcs1=wcslist[0], wcs2=wcslist[1], ax=ax, fig=fig) 
            fig.savefig(Path(redf_pol.filedpropdir) / "astrometry_summary.png", bbox_inches="tight")
            fig.clear()            


        result = BuildWCSResult(success=True, wcslist=wcslist, info={'redf_phot__pk':redf_phot.pk, 'redf_phot__fileloc':redf_phot.fileloc, 'n_seg_threshold':n_seg_threshold, 'npixels':npixels})

        return result    



    @classmethod
    def _build_wcs_for_polarimetry_from_target_O_and_E(cls, redf: 'ReducedFit', summary_kwargs : dict = None, n_seg_threshold=3.0, npixels=64, fwhm=None, centering=2/3) -> BuildWCSResult:
        r""" Deprecated. Build WCS for DIPOL polarimetry images by matching the found sources positions with the catalog.

        .. warning::
            This method is deprecated and will be removed in the future. It is kept here for reference. Do not use, unless you know what you are doing.

            When there are some DB sources in the field it probably works, but when there are not, it might give a result that is centered on the wrong source!
        
            It is safer to use the method _build_wcs_for_polarimetry_images_photo_quads, which uses the photometry field and quad matching to build the WCS.
            
        """

        if summary_kwargs is None:
            summary_kwargs = {'build_summary_images':True, 'with_simbad':True}

        disp_sign_mean = redf.hint_disp_sign_mean
        disp_std = cls.get_binning_independent_px(redf.rawfit, cls.disp_std)

        disp_allowed_err = 1.5*disp_std

        from iop4lib.db import AstroSource
        from iop4lib.utils.sourcepairing import get_best_pairs
        from iop4lib.utils.quadmatching import distance

        logger.debug(f"{redf}: building WCS for DIPOL polarimetry images from target_O and target_E with {npixels=}, {n_seg_threshold=}.")
        
        # definitions

        target_src = redf.header_hintobject

        if target_src is None:
            raise Exception("No target source found in header, cannot build WCS.")
    
        data = redf.mdata
        
        # get the sources positions

        cx, cy = redf.width//2, redf.height//2
        positions = cls._estimate_positions_from_segments(redf=redf, n_seg_threshold=n_seg_threshold, npixels=npixels, fwhm=fwhm, centering=centering)

        if len(positions) == 0:
            logger.error(f"{redf}: Found no sources in the field, cannot build WCS.")
            return BuildWCSResult(success=False)

        if summary_kwargs['build_summary_images']:
            # plot summary of detected sources
            fig = mplt.figure.Figure(figsize=(6,6), dpi=iop4conf.mplt_default_dpi)
            ax = fig.subplots(nrows=1, ncols=1)
            imshow_w_sources(data, pos1=positions, ax=ax)
            candidates_aps = CircularAperture(positions[:2], r=10.0)
            candidates_aps.plot(ax, color="b")
            for i, (x,y) in enumerate(positions[:15]):
                ax.text(x, y, f"{i}", color="orange", fontdict={"size":14, "weight":"bold"})#, verticalalignment="center", horizontalalignment="center") 
            ax.plot([cx], [cy], '+', color='y', markersize=10)
            if centering:
                ax.axhline(cy-centering*redf.height/2, xmin=0, xmax=redf.width, color='y', linestyle='--')
                ax.axhline(cy+centering*redf.height/2, xmin=0, xmax=redf.width, color='y', linestyle='--')
                ax.axvline(cx-centering*redf.width/2, ymin=0, ymax=redf.height, color='y', linestyle='--')
                ax.axvline(cx+centering*redf.width/2, ymin=0, ymax=redf.height, color='y', linestyle='--')
            fig.savefig(Path(redf.filedpropdir) / "astrometry_detected_sources.png", bbox_inches="tight")
            fig.clear()
            
        if len(positions) == 1:
            logger.error(f"{redf}: Found only one source in the field, cannot build WCS.")
            return BuildWCSResult(success=False)
        
        if len(positions) > 2:
            logger.warning(f"{redf}: {len(positions)} sources found, expected 2. Maybe after looking at pairs only, we can find the right ones.")

            pre_list1, pre_list2 = zip(*itertools.product(positions, positions))

            # log some debug info about the pairs diference and the difference with respect the expected disp_sign_mean
            for i, (pos1, pos2) in enumerate(zip(pre_list1, pre_list2)):
                dist = distance(pos1, pos2)
                disp = np.abs(np.subtract(pos1, pos2))
                diff = np.abs(np.subtract(pos1, pos2))-np.abs(disp_sign_mean)
                with np.printoptions(precision=1, suppress=True):
                    logger.debug(f"{i=}, {pos1=!s}, {pos2=!s}, dist={dist:.2f}, {disp=!s}, {diff=!s}")

            list1, list2, d0_new, disp_sign_new = get_best_pairs(pre_list1, pre_list2, disp_sign_mean, disp_sign_err=disp_allowed_err)

            logger.debug(f"{list1=}, {list2=}, {d0_new=}, {disp_sign_new=}")

            if len(list1) == 0:
                list1, list2, d0_new, disp_sign_new = get_best_pairs(pre_list1, pre_list2, -disp_sign_mean, disp_sign_err=disp_allowed_err)
                logger.debug(f"{list1=}, {list2=}, {d0_new=}, {disp_sign_new=}")
            
            if len(list1) != 1:
                logger.error(f"We expected exactly one source, but we found {len(list1)} pairs, returning success = False.")
                return BuildWCSResult(success=False)
            else:
                positions = [list1[0], list2[0]]
            

        # Check that the sources are pairs
        if not np.isclose(np.abs(positions[0][0]-positions[1][0]), abs(disp_sign_mean[0]), atol=disp_allowed_err[0]):
            logger.error(f"These are not pairs, x mismatch detected according to hard-coded pair distance: disp x = {np.abs(positions[0][0]-positions[1][0]):.0f} px")
            return BuildWCSResult(success=False, info={'n_bright_sources':len(positions)})
        if not np.isclose(np.abs(positions[0][1]-positions[1][1]), abs(disp_sign_mean[1]), atol=disp_allowed_err[1]):
            logger.error(f"These are not pairs, y mismatch detected according to hard-coded pair distance: disp y = {np.abs(positions[0][1]-positions[1][1]):.0f} px")
            return BuildWCSResult(success=False, info={'n_bright_sources':len(positions)})

        # define the targets to be the two positions found, with the ordinary on the right
        target_O, target_E = positions

        if target_O[0] < target_E[0]:
            target_O, target_E = target_E, target_O

        # get the right angle
        angle_mean, angle_std = get_angle_from_history(redf, target_src)
        logger.debug(f"Using angle {angle_mean:.2f} +- {angle_std:.2f} deg")

        # DIPOL polarimery images seem to be flipped vertically, which results in negative angle
        if 'FLIPSTAT' in redf.rawfit.header and redf.rawfit.header['FLIPSTAT'] == "Flip":
            angle = - angle_mean
        else:
            angle = angle_mean

        # Build the WCS with the mean angle, and the right source in the center
        wcs1 = build_wcs_centered_on(target_O, target_src=target_src, redf=redf, angle=angle)
        wcs2 = build_wcs_centered_on(target_E, target_src=target_src, redf=redf, angle=angle)

        # TODO: try to improve wcs by finding other weaker sources and fitting a wcs with them
        # comparing them to a photometry field or DB or simbad

        if summary_kwargs['build_summary_images']:
            logger.debug(f"Building summary images for {redf}.")
            # plot summary of astrometry
            fig = mplt.figure.Figure(figsize=(6,6), dpi=iop4conf.mplt_default_dpi)
            ax = fig.subplots(nrows=1, ncols=1, subplot_kw={'projection': wcs1})
            plot_preview_astrometry(redf, with_simbad=True, has_pairs=True, wcs1=wcs1, wcs2=wcs2, ax=ax, fig=fig) 
            fig.savefig(Path(redf.filedpropdir) / "astrometry_summary.png", bbox_inches="tight")
            fig.clear()

        return BuildWCSResult(success=True, wcslist=[wcs1,wcs2],  info={'n_bright_sources':len(positions)})
    

    @classmethod
    def get_instrumental_polarization(cls, reducedfit) -> InstrumentalPolarizationDict:
        """ Returns the instrumental polarization for to be used for a given reducedfit.

        The instrumental polarization is a dictionary with the following keys:
            - Q_inst: instrumental Q Stokes parameter (0-1)
            - dQ_inst: instrumental Q error (0-1)
            - U_inst: instrumental U Stokes parameter (0-1)
            - dU_inst: instrumental U error (0-1)
            - CPA: zero-angle (deg)
        """

        # Values in R (used for all bands; B and V have too few standards) from
        # polarization standards 2023-09 .. 2026-11. Periods are change points
        # (Bayesian blocks, p0 = 0.1) of the nightly averages of q_inst and of
        # u_inst, computed with one CPA for all; blocks with < 3 different
        # standards are merged into the neighbour with the closer u_inst. After
        # blocks are formed, q_inst, u_inst and CPA are fitted together to the
        # results of each period, and each error is scaled by sqrt(rchi2) of the
        # nightly values around the fitted value (if rchi2 > 1). Manual tweaks:
        # - Forced a boundary at 2023-09-28 by hand (known mirror cleaning
        #   date), although it leaves the period with 2 standards. The merging
        #   rule was joining the nights after it with those before it
        #   (rchi2 > 50 in q_inst).
        # - The night 2024-05-03 was automatically merged with the next period
        #   (rchi2 ~30 in u_inst); it was changed to merge with the previous
        #   one, with which it agrees better.
        # Mirrors were possibly also cleaned on 2024-01-23, but no standards
        # were observed between 2024-01-12 and 2024-05-03.
        periods = [
            # Values in % and degrees.
            # start (UTC)        q_inst  dq    u_inst  du    CPA   dCPA
            ("2000-01-01 12:00", +0.17, 0.04, -3.79, 0.05, 43.0, 0.3),
            ("2023-09-28 12:00", +0.08, 0.07, -3.74, 0.04, 41.5, 0.4),  # mirror cleaning
            ("2023-10-25 12:00", +0.14, 0.03, -4.10, 0.02, 42.2, 0.1),
            ("2024-08-07 12:00", -0.15, 0.05, -4.06, 0.04, 44.1, 0.3),
            ("2024-09-23 12:00", -0.03, 0.07, -4.28, 0.04, 43.6, 0.2),
            ("2025-10-18 12:00", +0.12, 0.08, -4.52, 0.10, 42.5, 0.7),
            ("2025-10-24 12:00", -0.10, 0.05, -4.55, 0.06, 43.8, 0.3),
            ("2026-09-20 12:00", -0.15, 0.05, -4.97, 0.02, 44.0, 0.2),
            ("2026-10-28 12:00", -0.29, 0.04, -4.93, 0.04, 44.3, 0.3),
        ]

        _, q, dq, u, du, cpa, dcpa = [p for p in periods if Time(p[0]).jd <= reducedfit.juliandate][-1]

        # compute_stokes_HWP_fit_rel_nonideal:
        instr_pol_dict = {
            'q_inst' :  q / 100,
            'dq_inst':  dq / 100,
            'u_inst' :  u / 100,
            'du_inst':  du / 100,
            'CPA'    :  cpa,
            'dCPA'   :  dcpa,
        }

        return instr_pol_dict
