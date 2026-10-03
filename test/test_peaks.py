import unittest

import numpy as np

from asari import peaks
from asari.chromatograms import smooth_moving_average
# Double-leading-underscore names are only name-mangled when they appear
# textually inside a class body, so this alias is imported at module scope
# to keep it usable, unmangled, from within TestPeaks methods below.
from asari.peaks import __peaks_cSelectivity_stats_ as compute_cselectivity_stats

# audit_mass_track's rescale ceiling (asari/peaks.py's local `HIGH`), re-typed
# here from the docstring/source-constant rather than imported, so tests stay
# an independent check on the implementation instead of trusting it blindly.
RESCALE_CEILING = 1e8


class TestPeaks(unittest.TestCase):

    # ------------------------------------------------------------------
    #  Helpers

    def _make_gaussian_track(self, length, apex, height, sigma, baseline=0.0):
        """Build a synthetic 1-D intensity array with a single clean Gaussian
        bump, so peak-shape/area/detection logic can be tested against a
        known-exact ground truth instead of real noisy chromatography data.
        """
        x = np.arange(length)
        return baseline + peaks.gaussian_function__(x, height, apex, sigma)

    def _make_double_gaussian_track(self, length, apex, height, sigma, baseline=0.0):
        """Build a synthetic 1-D intensity array with a single clean Gaussian
        bump, so peak-shape/area/detection logic can be tested against a
        known-exact ground truth instead of real noisy chromatography data.
        """
        x = np.arange(length)
        # return baseline + peaks.gaussian_function__(x, height, apex, sigma)
        return (baseline + 
                peaks.gaussian_function__( x[:len(x)//2], height, apex, sigma) + 
                peaks.gaussian_function__(
                    x[len(x)//2:], height, 120 + apex, sigma-2)
                )


    def _make_mass_track(self, id_number=1, mz=200.1234, intensity=None, rt_scan_numbers=None):
        """Return the {'id_number', 'mz', 'rt_scan_numbers', 'intensity'} dict
        shape expected by stats_detect_elution_peaks/iter_peak_detection_parameters,
        so tests don't need real MassTrack/Sample/Experiment objects.
        """
        if intensity is None:
            intensity = np.zeros(100)
        intensity = np.asarray(intensity, dtype=float)
        if rt_scan_numbers is None:
            rt_scan_numbers = list(range(len(intensity)))
        return {
            'id_number': id_number,
            'mz': mz,
            'rt_scan_numbers': rt_scan_numbers,
            'intensity': intensity,
        }

    def _make_parameters(self, **overrides):
        """Return a minimal parameters dict with every key
        stats_detect_elution_peaks/ROI functions read, mirroring
        asari/default_parameters.py's values (and main.py's derived
        min_prominence_threshold = 0.33 * min_peak_height), overridable
        per test so each test only states what it deviates from defaults.
        """
        params = {
            'min_peak_height': 100000,
            'min_peak_ratio': 0.001,
            'min_timepoints': 6,
            'min_intensity_threshold': 1000,
            'wlen': 25,
            'signal_noise_ratio': 2,
            'gaussian_shape': 0.5,
            'min_prominence_threshold': 33000,
        }
        params.update(overrides)
        return params

    def _make_peak(self, left_base, right_base, apex=None, height=100):
        """Quick builder for the minimal peak-dict shape (left_base,
        right_base, apex, height) used by the overlap/cluster/cSelectivity/
        noise-flank helper functions.
        """
        if apex is None:
            apex = (left_base + right_base) // 2
        return {'left_base': left_base, 'right_base': right_base, 'apex': apex, 'height': height}

    # ------------------------------------------------------------------
    # gaussian_function__

    def test_gaussian_function_peak_at_mu_equals_a(self):
        self.assertAlmostEqual(peaks.gaussian_function__(50, 1000.0, 50, 5), 1000.0)

    def test_gaussian_function_symmetric_falloff(self):
        left = peaks.gaussian_function__(45, 1000.0, 50, 5)
        right = peaks.gaussian_function__(55, 1000.0, 50, 5)
        self.assertAlmostEqual(left, right)
        self.assertLess(left, 1000.0)

    def test_gaussian_function_zero_sigma_at_mu_is_nan(self):
        # x must be a numpy value (as it is in real callers, via np.arange)
        # so 0/0 yields nan through numpy semantics rather than raising
        # Python's ZeroDivisionError.
        with np.errstate(divide='ignore', invalid='ignore'):
            value = peaks.gaussian_function__(np.float64(50), 1000.0, 50, 0)
        self.assertTrue(np.isnan(value))

    def test_gaussian_function_zero_sigma_off_mu_is_zero(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            value = peaks.gaussian_function__(np.float64(51), 1000.0, 50, 0)
        self.assertEqual(value, 0.0)

    # ------------------------------------------------------------------
    # goodness_fitting__

    def test_goodness_fitting_perfect_fit_is_one(self):
        y = np.array([1.0, 5.0, 10.0, 5.0, 1.0])
        self.assertAlmostEqual(peaks.goodness_fitting__(y, y), 1.0)

    def test_goodness_fitting_constant_input_is_nan(self):
        # SS_tot is 0 for a constant series, so a "perfect" fit to it is 0/0.
        y = np.full(5, 7.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            result = peaks.goodness_fitting__(y, y)
        self.assertTrue(np.isnan(result))

    # ------------------------------------------------------------------
    # gaussian_peak_height

    def test_gaussian_peak_height_inverts_area_formula(self):
        height, sigma = 5000.0, 4.0
        area = height * np.sqrt(2 * np.pi * sigma ** 2)
        self.assertAlmostEqual(peaks.gaussian_peak_height(area, mu=0, sigma=sigma), height)

    def test_gaussian_peak_height_zero_sigma_is_inf(self):
        with np.errstate(divide='ignore', invalid='ignore'):
            result = peaks.gaussian_peak_height(100.0, mu=0, sigma=0)
        self.assertTrue(np.isinf(result))

    # ------------------------------------------------------------------
    # evaluate_gaussian_peak_on_intensity_list

    def test_evaluate_gaussian_peak_good_fit(self):
        track = self._make_gaussian_track(length=101, apex=50, height=50000, sigma=5)
        goodness_fitting, sigma = peaks.evaluate_gaussian_peak_on_intensity_list(
            track, height=50000, apex=50, left=30, right=70
        )
        self.assertGreater(goodness_fitting, 0.99)
        self.assertAlmostEqual(sigma, 5.0, delta=0.5)

    def test_evaluate_gaussian_peak_fit_failure_returns_zero(self):
        # left == right leaves a single-point xx; curve_fit cannot fit 3
        # Gaussian parameters to 1 data point and raises, which is caught.
        # The single-point std()==0 initial guess also triggers a harmless
        # numpy divide warning inside curve_fit's own evaluation, silenced here.
        track = self._make_gaussian_track(length=101, apex=50, height=50000, sigma=5)
        with np.errstate(divide='ignore', invalid='ignore'):
            goodness_fitting, sigma = peaks.evaluate_gaussian_peak_on_intensity_list(
                track, height=50000, apex=50, left=50, right=50
            )
        self.assertEqual(goodness_fitting, 0)

    # ------------------------------------------------------------------
    # get_gaussian_peakarea_on_intensity_list
    # ------------------------------------------------------------------

    def test_get_gaussian_peakarea_recovers_known_area(self):
        height, sigma = 50000.0, 5.0
        track = self._make_gaussian_track(length=101, apex=50, height=height, sigma=sigma)
        expected_area = height * np.sqrt(2 * np.pi * sigma ** 2)
        area = peaks.get_gaussian_peakarea_on_intensity_list(track, left=30, right=71)
        self.assertAlmostEqual(area, expected_area, delta=expected_area * 0.05)

    def test_get_gaussian_peakarea_fit_failure_returns_zero(self):
        track = self._make_gaussian_track(length=101, apex=50, height=50000, sigma=5)
        area = peaks.get_gaussian_peakarea_on_intensity_list(track, left=50, right=50)
        self.assertEqual(area, 0)

    def test_get_gaussian_peakarea_right_bound_is_exclusive(self):
        # get_gaussian_peakarea_on_intensity_list builds xx = np.arange(left, right),
        # so index `right` itself is never read -- unlike
        # evaluate_gaussian_peak_on_intensity_list, which uses right+1 (inclusive).
        # This locks in that (documented-by-code, not by docstring) behavior.
        base = self._make_gaussian_track(length=10, apex=3, height=1000, sigma=1.2)
        area_baseline = peaks.get_gaussian_peakarea_on_intensity_list(base.copy(), left=0, right=6)

        perturbed = base.copy()
        perturbed[6] = 1e6  # index 6 must be excluded when right=6
        area_perturbed = peaks.get_gaussian_peakarea_on_intensity_list(perturbed, left=0, right=6)

        self.assertAlmostEqual(area_baseline, area_perturbed, delta=1e-6)

    # ------------------------------------------------------------------
    # audit_mass_track
    # ------------------------------------------------------------------

    def test_audit_mass_track_clean_track_uses_quartile_baseline(self):
        # Mostly-flat track (~1030) with one clean peak reaching 2e6: stays
        # under every special-case ceiling (no rescale, no detrend, no
        # smoothing), so the result should be exactly `original - baseline`.
        intensity = np.full(300, 1030.0)
        intensity[150] = 2_000_000.0
        min_peak_height, min_peak_ratio, min_fwhm = 100_000, 0.001, 3 
        # ^ The defaults in default_parameters
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold=1000,
            min_peak_height=min_peak_height, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertEqual(noise_level, 1000)
        self.assertTrue(np.allclose(cleaned, intensity - baseline))
        expected_min_peak_height = max(min_peak_height, intensity.max() * min_peak_ratio) - baseline
        self.assertAlmostEqual(new_min_peak_height, expected_min_peak_height)

    def test_audit_mass_track_rescales_above_ceiling(self):
        # Regression test: audit_mass_track must reset max_intensity to the
        # RESCALE_CEILING after rescaling list_intensity down to it. This
        # function previously shipped a bug where that reassignment was
        # missing, so max_intensity stayed at the raw (pre-rescale) value --
        # which silently doubled the adapted min_peak_height below (using
        # 2e8*ratio instead of 1e8*ratio). We re-derive the expected value
        # from RESCALE_CEILING directly (not by calling audit_mass_track's
        # own internals) so this test fails if that bug ever comes back.
        min_peak_height, min_peak_ratio = 100000, 0.001
        intensity = np.full(300, 1030.0)
        intensity[150] = 2e8  # exactly 2x RESCALE_CEILING
        baseline, _, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm=3, min_intensity_threshold=1000,
            min_peak_height=min_peak_height, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 2.0)
        self.assertEqual(len(cleaned), len(intensity))
        expected_min_peak_height = max(min_peak_height, RESCALE_CEILING * min_peak_ratio) - baseline
        self.assertAlmostEqual(new_min_peak_height, expected_min_peak_height)

    def test_audit_mass_track_no_rescale_exactly_at_ceiling(self):
        # max_intensity == RESCALE_CEILING must NOT rescale (strict `>` in
        # the source): scaling_factor stays exactly 1 and the cleaned array
        # is exactly `original - baseline`, with no smoothing/detrend
        # triggered at these thresholds (min_peak_height=100000 puts the
        # smoothing boundaries exactly at this same ceiling too).
        min_peak_height, min_peak_ratio = 100000, 0.001
        intensity = np.full(300, 1030.0)
        intensity[150] = RESCALE_CEILING
        baseline, _, scaling_factor, _, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm=3, min_intensity_threshold=1000,
            min_peak_height=min_peak_height, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertTrue(np.allclose(cleaned, intensity - baseline))

    def test_audit_mass_track_extreme_rescale_magnitudes(self):
        # Generalizes the ceiling-bug regression across several magnitudes
        # (not just 2x), so a fix that only special-cases one multiple can't
        # slip back through.
        min_peak_height, min_peak_ratio = 100000, 0.001
        for multiple in (2, 100, 1e7):
            with self.subTest(multiple=multiple):
                intensity = np.full(300, 1030.0)
                intensity[150] = multiple * RESCALE_CEILING
                baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
                    intensity.copy(), min_fwhm=3, min_intensity_threshold=1000,
                    min_peak_height=min_peak_height, min_peak_ratio=min_peak_ratio,
                )
                self.assertAlmostEqual(scaling_factor, multiple)
                expected_min_peak_height = max(min_peak_height, RESCALE_CEILING * min_peak_ratio) - baseline
                self.assertAlmostEqual(new_min_peak_height, expected_min_peak_height)
                self.assertTrue(np.all(np.isfinite(cleaned)))
                self.assertTrue(np.isfinite(baseline) and np.isfinite(noise_level))

    def test_audit_mass_track_heavy_smoothing_regime_via_min_peak_height(self):
        # Same fixed data (a single spike on a zero baseline), only
        # min_peak_height changes: small enough that
        # max_intensity > 1000*min_peak_height triggers the *heavy*
        # smoothing window (min_fwhm*3). The zero-median track also forces
        # the low-intensity fallback (baseline_ = noise_level = LOW), so
        # the expected array is fully closed-form.
        min_fwhm, min_intensity_threshold = 3, 1000
        intensity = np.zeros(300)
        intensity[150] = 500000.0
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100, min_peak_ratio=0.001,
        )
        self.assertEqual(baseline, min_intensity_threshold)
        self.assertEqual(noise_level, min_intensity_threshold)
        expected = smooth_moving_average(intensity.copy(), size=min_fwhm * 3) - baseline
        self.assertTrue(np.allclose(cleaned, expected))
        self.assertAlmostEqual(new_min_peak_height, max(100, 500000 * 0.001) - baseline)

    def test_audit_mass_track_no_smoothing_regime_via_min_peak_height(self):
        # Same data as above; a moderate min_peak_height lands between the
        # heavy- and light-smoothing thresholds, so neither branch fires and
        # the array is untouched apart from the baseline subtraction.
        min_fwhm, min_intensity_threshold = 3, 1000
        intensity = np.zeros(300)
        intensity[150] = 500000.0
        baseline, _, _, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=1000, min_peak_ratio=0.001,
        )
        self.assertTrue(np.allclose(cleaned, intensity - baseline))
        self.assertAlmostEqual(new_min_peak_height, max(1000, 500000 * 0.001) - baseline)

    def test_audit_mass_track_light_smoothing_regime_via_min_peak_height(self):
        # Same data again; a large min_peak_height makes
        # max_intensity < 10*min_peak_height true, triggering the *light*
        # smoothing window (min_fwhm+2).
        min_fwhm, min_intensity_threshold = 3, 1000
        intensity = np.zeros(300)
        intensity[150] = 500000.0
        baseline, _, _, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100000, min_peak_ratio=0.001,
        )
        expected = smooth_moving_average(intensity.copy(), size=min_fwhm + 2) - baseline
        self.assertTrue(np.allclose(cleaned, expected))
        self.assertAlmostEqual(new_min_peak_height, max(100000, 500000 * 0.001) - baseline)

    def test_audit_mass_track_detrend_triggered_changes_baseline(self):
        # A perfectly constant track (median > LOW, all points above LOW,
        # median > 10*min_peak_height) triggers scipy.signal.detrend, which
        # flattens a constant series to ~0 before the bottom-quartile
        # baseline/noise stats are computed from it -- so baseline_ comes out
        # at the LOW floor (1000) instead of the track's own value (1500).
        # Both regimes land in the same (light) smoothing branch, since
        # max_intensity (frozen pre-detrend at 1500) is tiny next to
        # 100*noise_level either way -- isolating the detrend effect alone.
        min_fwhm, min_intensity_threshold, min_peak_ratio = 3, 1000, 0.001
        intensity = np.full(300, 1500.0)  # median(1500) > 10*min_peak_height(100) -> detrends
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertAlmostEqual(baseline, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(noise_level, min_intensity_threshold, delta=1e-6)
        self.assertTrue(np.allclose(cleaned, -1000.0, atol=1e-6))
        self.assertAlmostEqual(new_min_peak_height, max(100, 1500 * min_peak_ratio) - baseline, delta=1e-6)

    def test_audit_mass_track_detrend_triggered_non_constant(self):
        # A non constant track (median > LOW, half points above LOW,
        # median > 10*min_peak_height) triggers scipy.signal.detrend, which
        min_fwhm, min_intensity_threshold, min_peak_ratio = 3, 1000, 0.001
        intensity = np.full(300, 0.0)  # median(1500) > 10*min_peak_height(100) -> detrends
        intensity[150:] = np.full(150, 1500.0)  # median(1500) > 10*min_peak_height(100) -> detrends
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertAlmostEqual(baseline, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(noise_level, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(new_min_peak_height, max(100, 1500 * min_peak_ratio) - baseline, delta=1e-6)

    def test_audit_mass_track_detrend_triggered_realistic_masstrack_singleROI(self):
        # A non constant track (median > LOW, half points above LOW,
        # median > 10*min_peak_height) triggers scipy.signal.detrend, which
        min_fwhm, min_intensity_threshold, min_peak_ratio = 3, 1000, 0.001
        val = 1e4
        n = 300
        x = np.arange(n)
        baseline_drift = val/10 + (val*1.5e-3*x) # Linear increase of drift with x
        noise = np.random.normal(0, val/40, n) # Remove val here to make just a small noise
        peak_center = 160
        peak = val*np.exp(-((x-peak_center)**2)/32)
        intensity = baseline_drift + noise + peak
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertAlmostEqual(baseline, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(noise_level, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(new_min_peak_height, max(100, 1500 * min_peak_ratio) - baseline, delta=1e-6)

    def test_audit_mass_track_detrend_triggered_realistic_peak_multipleROIs(self):
        # A non constant track (median > LOW, half points above LOW,
        # median > 10*min_peak_height) triggers scipy.signal.detrend, which
        min_fwhm, min_intensity_threshold, min_peak_ratio = 3, 1000, 0.001
        val = 1e5
        n = 300
        x = np.arange(n)
        baseline_drift = val/10 + (val*1.5e-3*x) # Linear increase of drift with x
        noise = np.random.normal(0, val/40, n) # Remove val here to make just a small noise
        peak1 = val*np.exp(-((x-160)**2)/32)
        peak2 = val*np.exp(-((x-25)**2)/32)
        intensity = baseline_drift + noise + peak1
        intensity[20:30] = peak2[20:30]
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=100, min_peak_ratio=min_peak_ratio,
        )
        # breakpoint()
        # TODO: Because the intenisty gets many negative values and the std is big, I don't know
        # if this is supposed to be the expected behaviour
        # That's the reason the noise level is not the min_intensity_threshold
        # std (noise level) can never be negative
        # Is there a combination of threshold and values that will actualy make the noise level
        # so big (due to positive std) and miss a peak when there is actually one?
        self.assertEqual(scaling_factor, 1)
        self.assertAlmostEqual(baseline, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(noise_level, min_intensity_threshold, delta=1e-6)
        self.assertAlmostEqual(new_min_peak_height, max(100, 1500 * min_peak_ratio) - baseline, delta=1e-6)
        # TODO: No tests for the cleaned intensity list. What do we except? There are two clear peaks
        # TODO: In general, I don't really have expectations for the cleaned intensity list
        # and this is the most important.
        # Also, I don't evaluate if noise level and _baseline_ make sense

    def test_audit_mass_track_detrend_not_triggered_keeps_baseline(self):
        # Same constant track, but median(1500) is no longer > 10*min_peak_height
        # (1000*10=10000), so detrend is skipped: the bottom-quartile
        # baseline/noise are computed on the *untouched* constant track,
        # giving baseline_ = 1500 (the track's own value) instead of the
        # LOW floor -- the opposite of the case above, for the same data.
        min_fwhm, min_intensity_threshold, min_peak_ratio = 3, 1000, 0.001
        intensity = np.full(300, 1500.0)
        baseline, noise_level, scaling_factor, new_min_peak_height, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm, min_intensity_threshold,
            min_peak_height=1000, min_peak_ratio=min_peak_ratio,
        )
        self.assertEqual(scaling_factor, 1)
        self.assertAlmostEqual(baseline, 1500.0, delta=1e-6)
        self.assertAlmostEqual(noise_level, min_intensity_threshold, delta=1e-6)
        self.assertTrue(np.allclose(cleaned, 0.0, atol=1e-6))
        self.assertAlmostEqual(new_min_peak_height, max(1000, 1500 * min_peak_ratio) - baseline, delta=1e-6)

    def test_audit_mass_track_low_intensity_track_falls_back(self):
        # median intensity below min_intensity_threshold -> baseline/noise
        # both fall back to min_intensity_threshold rather than being
        # computed from data.
        intensity = np.zeros(300)
        intensity[150:160] = np.full(10, 800)
        min_intensity_threshold = 1000
        baseline, noise_level, scaling_factor, _, cleaned = peaks.audit_mass_track(
            intensity.copy(), min_fwhm=3, min_intensity_threshold=min_intensity_threshold,
            min_peak_height=100000, min_peak_ratio=0.001,
        )
        
        # self.assertTrue(np.allclose(intensity, cleaned))
        # The cleaned has all negative values TODO: Come back here later
        self.assertEqual(baseline, min_intensity_threshold)
        self.assertEqual(noise_level, min_intensity_threshold)
        self.assertEqual(scaling_factor, 1)

    # ------------------------------------------------------------------
    # compute_noise_by_flanks
    # ------------------------------------------------------------------

    def test_compute_noise_by_flanks_averages_flank_points(self):
        intensity = np.full(300, 500.0)
        peak = self._make_peak(left_base=145, right_base=155, apex=150)
        noise_data_points = [x for x in range(300) if not (145 <= x <= 155)]
        noise = peaks.compute_noise_by_flanks(
            peak, intensity, noise_data_points,
            min_intensity_threshold=100, old_noise_level=1,
        )
        self.assertAlmostEqual(noise, 501.0)

    def test_compute_noise_by_flanks_floors_at_min_intensity_threshold(self):
        intensity = np.full(300, 50.0)
        peak = self._make_peak(left_base=145, right_base=155, apex=150)
        noise_data_points = [x for x in range(300) if not (145 <= x <= 155)]
        noise = peaks.compute_noise_by_flanks(
            peak, intensity, noise_data_points,
            min_intensity_threshold=1000, old_noise_level=1,
        )
        self.assertEqual(noise, 1000)

    def test_compute_noise_by_flanks_falls_back_when_no_flank_points(self):
        peak = self._make_peak(left_base=0, right_base=0, apex=0)
        noise = peaks.compute_noise_by_flanks(
            peak, np.zeros(1), noise_data_points=[],
            min_intensity_threshold=1000, old_noise_level=777,
        )
        self.assertEqual(noise, 777)

    # ------------------------------------------------------------------
    # detect_evaluate_peaks_on_roi
    # ------------------------------------------------------------------

    def test_detect_evaluate_peaks_on_roi_finds_single_gaussian_peak(self):
        roi = self._make_gaussian_track(length=61, apex=30, height=50000, sigma=4)
        rt_numbers_roi = list(range(1000, 1061))
        found = peaks.detect_evaluate_peaks_on_roi(
            roi, rt_numbers_roi,
            min_peak_height=1000, min_peak_ratio=0.001, min_fwhm=3,
            min_prominence_threshold=100, wlen=25, snr=2, peakshape=0.5,
            min_prominence_ratio=0.02, noise_level=10,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['apex'], rt_numbers_roi[30])
        # `height` is scipy's raw sampled value at the apex, not a fitted
        # parameter, so on a noise-free synthetic Gaussian it's exactly the
        # generating height (apex sits exactly at index 30 == mu).
        self.assertEqual(found[0]['height'], 50000)

    def test_detect_evaluate_peaks_on_roi_flat_roi_returns_no_peaks(self):
        roi = np.full(61, 50.0)
        rt_numbers_roi = list(range(1000, 1061))
        found = peaks.detect_evaluate_peaks_on_roi(
            roi, rt_numbers_roi,
            min_peak_height=1000, min_peak_ratio=0.001, min_fwhm=3,
            min_prominence_threshold=100, wlen=25, snr=2, peakshape=0.5,
            min_prominence_ratio=0.02, noise_level=10,
        )
        self.assertEqual(found, [])

    def test_detect_evaluate_peaks_on_roi_relaxes_wlen_when_needed(self):
        # A narrow wlen window only sees the local shoulder (~900) around the
        # spike, giving too little prominence; the unrestricted retry
        # (wlen=None) sees the true baseline (0) at the ROI edges instead.
        n, apex = 81, 40
        roi = np.zeros(n)
        roi[:apex] = np.linspace(0, 900, apex)
        roi[apex:] = np.linspace(900, 0, n - apex)
        roi[apex - 2:apex + 3] = 1000.0
        rt_numbers_roi = list(range(2000, 2000 + n))
        found = peaks.detect_evaluate_peaks_on_roi(
            roi, rt_numbers_roi,
            min_peak_height=200, min_peak_ratio=0.001, min_fwhm=2,
            min_prominence_threshold=500, wlen=10, snr=2, peakshape=-999,
            min_prominence_ratio=0.02, noise_level=10,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]['apex'], rt_numbers_roi[apex])

    def test_detect_evaluate_peaks_on_roi_filters_narrow_base_width(self):
        # A 2-point plateau whose scipy-measured `width` clears min_fwhm but
        # whose left/right prominence bases sit only 3 scans apart, under
        # the module's own (right_base - left_base) >= min_fwhm + 2 gate.
        roi = np.array([0.0, 1000.0, 1000.0, 0.0])
        rt_numbers_roi = [500, 501, 502, 503]
        found = peaks.detect_evaluate_peaks_on_roi(
            roi, rt_numbers_roi,
            min_peak_height=100, min_peak_ratio=0.001, min_fwhm=2,
            min_prominence_threshold=100, wlen=25, snr=2, peakshape=-999,
            min_prominence_ratio=0.02, noise_level=10,
        )
        self.assertEqual(found, [])

    # ------------------------------------------------------------------
    # evaluate_roi_peak_json_
    # ------------------------------------------------------------------

    def test_evaluate_roi_peak_json_good_shape_returns_peak(self):
        roi = self._make_gaussian_track(length=121, apex=60, height=50000, sigma=6)
        rt_numbers_roi = list(range(3000, 3121))
        fake_peaks = np.array([60])
        fake_properties = {
            'left_bases': np.array([30]), 'right_bases': np.array([90]),
            'peak_heights': np.array([50000.0]),
        }
        result = peaks.evaluate_roi_peak_json_(
            0, roi, rt_numbers_roi, fake_peaks, fake_properties, peakshape=0.5, min_fwhm=3
        )
        self.assertIsNotNone(result)
        self.assertEqual(result['apex'], rt_numbers_roi[60])
        self.assertEqual(result['left_base'], rt_numbers_roi[30])
        self.assertEqual(result['right_base'], rt_numbers_roi[90])
        self.assertGreater(result['goodness_fitting'], 0.9)

    def test_evaluate_roi_peak_json_poor_shape_returns_none(self):
        roi = np.zeros(121)
        roi[59:62] = [100.0, 5000.0, 100.0]  # a near-spike, not Gaussian-shaped
        roi += np.abs(np.sin(np.arange(121)) * 50)  # jagged, non-Gaussian noise
        rt_numbers_roi = list(range(3000, 3121))
        fake_peaks = np.array([60])
        fake_properties = {
            'left_bases': np.array([30]), 'right_bases': np.array([90]),
            'peak_heights': np.array([5000.0]),
        }
        result = peaks.evaluate_roi_peak_json_(
            0, roi, rt_numbers_roi, fake_peaks, fake_properties, peakshape=0.999, min_fwhm=3
        )
        self.assertIsNone(result)

    def _expected_evaluate_roi_peak_json(self, roi, rt_numbers_roi, apex, left_base, right_base,
                                          height, min_fwhm):
        """Independently re-derive evaluate_roi_peak_json_'s clamp/area logic
        from its documented formula, using the function's *own* reported
        sigma (via evaluate_gaussian_peak_on_intensity_list, which is
        separately tested) as the oracle input -- so the assertion is exact
        instead of an approximation around the assumed/generating sigma.
        """
        goodness_fitting, sigma = peaks.evaluate_gaussian_peak_on_intensity_list(
            roi, height, apex, left_base, right_base
        )
        halfwidth = int(max(abs(sigma), min_fwhm) * 6)
        left_index = max(left_base, apex - halfwidth)
        right_index = min(right_base, apex + halfwidth)
        peak_area = int(roi[left_index: right_index + 1].sum())
        return {
            'apex': rt_numbers_roi[apex],
            'peak_area': peak_area,
            'height': int(height),
            'left_base': rt_numbers_roi[left_index],
            'right_base': rt_numbers_roi[right_index],
            'goodness_fitting': goodness_fitting,
        }

    def test_evaluate_roi_peak_json_min_fwhm_floor_governs_halfwidth(self):
        # A narrow spike (sigma ~ 1) with wide initial bases (10, 110):
        # without the min_fwhm floor the 6*sigma half-width would clamp the
        # window down to ~6 scans; the floor (min_fwhm=5 -> halfwidth 30)
        # keeps it much wider.
        roi = self._make_gaussian_track(length=121, apex=60, height=50000, sigma=1)
        rt_numbers_roi = list(range(4000, 4121))
        apex, left_base, right_base, height, min_fwhm = 60, 10, 110, 50000.0, 5
        fake_peaks = np.array([apex])
        fake_properties = {
            'left_bases': np.array([left_base]), 'right_bases': np.array([right_base]),
            'peak_heights': np.array([height]),
        }
        result = peaks.evaluate_roi_peak_json_(
            0, roi, rt_numbers_roi, fake_peaks, fake_properties, peakshape=0.5, min_fwhm=min_fwhm
        )
        expected = self._expected_evaluate_roi_peak_json(
            roi, rt_numbers_roi, apex, left_base, right_base, height, min_fwhm
        )
        self.assertEqual(result, expected)

    def test_evaluate_roi_peak_json_large_sigma_governs_halfwidth(self):
        # A broad peak (sigma ~ 15) with wide initial bases (100, 300):
        # 6*sigma (~90) is well above the min_fwhm floor (3), so the fitted
        # sigma -- not the floor -- should determine the clamp.
        roi = self._make_gaussian_track(length=401, apex=200, height=50000, sigma=15)
        rt_numbers_roi = list(range(5000, 5401))
        apex, left_base, right_base, height, min_fwhm = 200, 100, 300, 50000.0, 3
        fake_peaks = np.array([apex])
        fake_properties = {
            'left_bases': np.array([left_base]), 'right_bases': np.array([right_base]),
            'peak_heights': np.array([height]),
        }
        result = peaks.evaluate_roi_peak_json_(
            0, roi, rt_numbers_roi, fake_peaks, fake_properties, peakshape=0.5, min_fwhm=min_fwhm
        )
        expected = self._expected_evaluate_roi_peak_json(
            roi, rt_numbers_roi, apex, left_base, right_base, height, min_fwhm
        )
        self.assertEqual(result, expected)
        # Sanity: confirm sigma (not the min_fwhm floor) actually governed
        # this clamp, i.e. the window is well beyond the floor's 6*min_fwhm=18.
        self.assertGreater(expected['right_base'] - expected['left_base'], 12 * min_fwhm)

    # ------------------------------------------------------------------
    # __peaks_cSelectivity_stats_
    # ------------------------------------------------------------------

    def test_cselectivity_no_peaks(self):
        result, datapoints = compute_cselectivity_stats(np.zeros(10), [])
        self.assertEqual(result, [])
        self.assertEqual(datapoints, set())

    def test_cselectivity_single_isolated_peak_is_near_one(self):
        intensity = np.zeros(100)
        intensity[45:56] = 1000.0
        peak = self._make_peak(left_base=45, right_base=55, apex=50, height=1000)
        result, _ = compute_cselectivity_stats(intensity, [peak])
        self.assertAlmostEqual(result[0], 1.0)

    def test_cselectivity_zero_when_no_datapoints_above_threshold(self):
        intensity = np.zeros(20)
        peak = self._make_peak(left_base=5, right_base=10, apex=7, height=100)
        result, _ = compute_cselectivity_stats(intensity, [peak])
        self.assertEqual(result, [0])

    def test_cselectivity_two_overlapping_peaks_bounded_by_one(self):
        intensity = np.zeros(100)
        intensity[40:71] = 1000.0
        peak1 = self._make_peak(left_base=40, right_base=60, apex=50, height=1000)
        peak2 = self._make_peak(left_base=50, right_base=70, apex=60, height=1000)
        result, datapoints = compute_cselectivity_stats(intensity, [peak1, peak2])
        self.assertEqual(len(result), 2)
        for value in result:
            self.assertGreater(value, 0)
            self.assertLessEqual(value, 1.0)
        self.assertEqual(datapoints, set(range(40, 71)))

    # ------------------------------------------------------------------
    # _check_overlap
    # ------------------------------------------------------------------

    def test_check_overlap_exactly_three_is_false(self):
        peak1 = self._make_peak(90, 100)
        peak2 = self._make_peak(97, 110)
        self.assertFalse(peaks._check_overlap(peak1, peak2))

    def test_check_overlap_four_is_true(self):
        peak1 = self._make_peak(90, 100)
        peak2 = self._make_peak(96, 110)
        self.assertTrue(peaks._check_overlap(peak1, peak2))

    def test_check_overlap_no_overlap_is_false(self):
        peak1 = self._make_peak(0, 10)
        peak2 = self._make_peak(150, 160)
        self.assertFalse(peaks._check_overlap(peak1, peak2))

    def test_check_overlap_is_order_independent(self):
        peak1 = self._make_peak(97, 110)
        peak2 = self._make_peak(90, 100)
        self.assertFalse(peaks._check_overlap(peak1, peak2))

    # ------------------------------------------------------------------
    # _merge_peak_cluster
    # ------------------------------------------------------------------

    def test_merge_peak_cluster_single_peak_passthrough(self):
        peak = self._make_peak(10, 20, height=100)
        self.assertEqual(peaks._merge_peak_cluster([peak]), peak)

    def test_merge_peak_cluster_extends_bases_from_largest(self):
        peak1 = self._make_peak(10, 20, height=100)
        peak2 = self._make_peak(15, 30, height=50)
        merged = peaks._merge_peak_cluster([peak1, peak2])
        self.assertEqual(merged['left_base'], 10)
        self.assertEqual(merged['right_base'], 30)
        self.assertEqual(merged['height'], 50)  # inherited from the larger-span peak2

    # ------------------------------------------------------------------
    # cleanup_peak_cluster
    # ------------------------------------------------------------------

    def test_cleanup_peak_cluster_size_one_passthrough(self):
        peak = self._make_peak(10, 20)
        self.assertEqual(peaks.cleanup_peak_cluster([peak]), [peak])

    def test_cleanup_peak_cluster_size_two_splits_bases(self):
        peak1 = self._make_peak(10, 20, apex=15)
        peak2 = self._make_peak(18, 30, apex=25)
        result = peaks.cleanup_peak_cluster([peak1, peak2])
        self.assertEqual((result[0]['left_base'], result[0]['right_base']), (10, 18))
        self.assertEqual((result[1]['left_base'], result[1]['right_base']), (20, 30))
        self.assertEqual(result[0]['apex'], 15)  # unchanged: still within (10, 18)
        self.assertEqual(result[1]['apex'], 25)  # unchanged: still within (20, 30)

    def test_cleanup_peak_cluster_size_two_recenters_out_of_bounds_apex(self):
        peak1 = self._make_peak(10, 20, apex=19)  # will end up outside new (10, 18)
        peak2 = self._make_peak(18, 30, apex=25)
        result = peaks.cleanup_peak_cluster([peak1, peak2])
        self.assertEqual(result[0]['apex'], 14)  # recentered to midpoint(10, 18)

    def test_cleanup_peak_cluster_size_three_merges_to_one(self):
        cluster = [
            self._make_peak(10, 20, height=100),
            self._make_peak(15, 25, height=50),
            self._make_peak(18, 40, height=200),
        ]
        result = peaks.cleanup_peak_cluster(cluster)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['left_base'], 10)
        self.assertEqual(result[0]['right_base'], 40)

    # ------------------------------------------------------------------
    # check_overlap_peaks
    # ------------------------------------------------------------------

    def test_check_overlap_peaks_fewer_than_two_passthrough(self):
        self.assertEqual(peaks.check_overlap_peaks([]), [])
        peak = self._make_peak(0, 10)
        self.assertEqual(peaks.check_overlap_peaks([peak]), [peak])

    def test_check_overlap_peaks_merges_overlapping_cluster(self):
        cluster = [self._make_peak(0, 20), self._make_peak(15, 40)]
        result = peaks.check_overlap_peaks(cluster)
        self.assertEqual(len(result), 2)  # cleanup_peak_cluster splits size-2 clusters

    def test_check_overlap_peaks_keeps_separate_peaks_apart(self):
        far_apart = [self._make_peak(0, 10), self._make_peak(100, 110)]
        result = peaks.check_overlap_peaks(far_apart)
        self.assertEqual(result, far_apart)

    # ------------------------------------------------------------------
    # extend_ROI
    # ------------------------------------------------------------------

    def test_extend_roi_in_middle_of_track(self):
        roi = list(range(50, 61))
        result = peaks.extend_ROI(roi, number_of_scans=1000)
        self.assertEqual(result, [47, 48, 49] + roi + [61, 62, 63])

    def test_extend_roi_no_left_extension_at_start(self):
        roi = [0, 1, 2]
        result = peaks.extend_ROI(roi, number_of_scans=100)
        self.assertEqual(result, roi + [3, 4, 5])

    def test_extend_roi_no_right_extension_at_end(self):
        roi = [97, 98, 99]
        result = peaks.extend_ROI(roi, number_of_scans=100)
        self.assertEqual(result, [94, 95, 96] + roi)

    def test_extend_roi_partial_left_extension(self):
        roi = [1, 2, 3]
        result = peaks.extend_ROI(roi, number_of_scans=100)
        self.assertEqual(result, [0] + roi + [4, 5, 6])

    # ------------------------------------------------------------------
    # quick_detect_unique_elution_peak
    # ------------------------------------------------------------------

    def test_quick_detect_unique_elution_peak_none_below_height(self):
        track = np.full(50, 500.0)
        self.assertIsNone(peaks.quick_detect_unique_elution_peak(track))

    def test_quick_detect_unique_elution_peak_finds_single_peak(self):
        track = self._make_gaussian_track(length=50, apex=25, height=200000, sigma=3)
        result = peaks.quick_detect_unique_elution_peak(track)
        self.assertIsNotNone(result)
        # Apex is the raw argmax index, not a fitted value, so on a
        # noise-free Gaussian centered exactly on an integer index it's exact.
        self.assertEqual(result['apex'], 25)

    def test_quick_detect_unique_elution_peak_none_when_ambiguous(self):
        track = (
            self._make_gaussian_track(length=100, apex=25, height=200000, sigma=3)
            + self._make_gaussian_track(length=100, apex=75, height=200000, sigma=3)
        )
        self.assertIsNone(peaks.quick_detect_unique_elution_peak(track))

    # ------------------------------------------------------------------
    # iter_peak_detection_parameters
    # ------------------------------------------------------------------

    def test_iter_peak_detection_parameters_filters_low_tracks(self):
        below = self._make_mass_track(id_number=1, intensity=np.full(50, 500.0))
        above = self._make_mass_track(id_number=2, intensity=np.full(50, 2000.0))
        parameters = self._make_parameters(min_intensity_threshold=1000)
        result = peaks.iter_peak_detection_parameters([below, above], 50, parameters)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0]['id_number'], 2)
        self.assertEqual(result[0][1], 50)
        self.assertIs(result[0][2], parameters)

    def test_iter_peak_detection_parameters_empty_input(self):
        parameters = self._make_parameters()
        self.assertEqual(peaks.iter_peak_detection_parameters([], 50, parameters), [])

    # ------------------------------------------------------------------
    # lowess_smooth_track
    # ------------------------------------------------------------------

    def test_lowess_smooth_track_preserves_length_and_reduces_noise(self):
        rng = np.random.RandomState(0)  # fixed seed keeps the test deterministic
        baseline = np.full(150, 1000.0)
        noisy = baseline + rng.normal(scale=50, size=150)
        smoothed = peaks.lowess_smooth_track(noisy, number_of_scans=150)
        self.assertEqual(len(smoothed), len(noisy))
        self.assertTrue(np.all(np.isfinite(smoothed)))
        self.assertLess(np.std(smoothed), np.std(noisy))

    def test_lowess_smooth_track_large_number_of_scans_does_not_error(self):
        rng = np.random.RandomState(0)
        noisy = 1000.0 + rng.normal(scale=50, size=250)
        smoothed = peaks.lowess_smooth_track(noisy, number_of_scans=250)
        self.assertEqual(len(smoothed), len(noisy))

    # ------------------------------------------------------------------
    # stats_detect_elution_peaks
    # ------------------------------------------------------------------

    def test_stats_detect_elution_peaks_single_clean_peak(self):
        intensity = self._make_gaussian_track(length=200, apex=75, height=500000, sigma=5, baseline=200)
        mass_track = self._make_mass_track(id_number=42, mz=180.05, intensity=intensity)
        parameters = self._make_parameters()
        result = peaks.stats_detect_elution_peaks((mass_track, 200, parameters))
        self.assertEqual(len(result), 1)
        peak = result[0]
        self.assertEqual(peak['parent_masstrack_id'], 42)
        self.assertEqual(peak['mz'], 180.05)
        self.assertGreaterEqual(peak['snr'], parameters['signal_noise_ratio'])
        self.assertIsInstance(peak['height'], int)


    def test_stats_detect_elution_peaks_flat_track_returns_no_peaks(self):
        intensity = np.full(200, 500.0)
        mass_track = self._make_mass_track(intensity=intensity)
        parameters = self._make_parameters()
        result = peaks.stats_detect_elution_peaks((mass_track, 200, parameters))
        self.assertEqual(result, [])

    def test_stats_detect_elution_peaks_two_separated_peaks(self):
        intensity = (
            self._make_gaussian_track(length=300, apex=80, height=500000, sigma=5, baseline=200)
            + self._make_gaussian_track(length=300, apex=220, height=500000, sigma=5, baseline=0)
        )
        mass_track = self._make_mass_track(intensity=intensity)
        parameters = self._make_parameters()
        result = peaks.stats_detect_elution_peaks((mass_track, 300, parameters))
        self.assertEqual(len(result), 2)
        apexes = sorted(peak['apex'] for peak in result)
        self.assertAlmostEqual(apexes[0], 80, delta=3)
        self.assertAlmostEqual(apexes[1], 220, delta=3)


if __name__ == '__main__':
    unittest.main()
