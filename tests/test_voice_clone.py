"""Unit tests for core/voice_clone.py — the local Chatterbox voice-clone
wrapper.

Everything heavy (chatterbox, torch, CUDA) is MOCKED or its import failure is
simulated, so this whole module runs on a headless / no-GPU / no-chatterbox CI
box (the model is never imported). We exercise the pure surface — the profile
registry, the consent gate, the selection logic, and the fallback decision —
plus the two heavy seams (is_available / synthesize) with the engine faked.

stdlib unittest + unittest.mock only (no pytest). Profiles live in a per-test
tempdir (PROFILES_DIR is patched) so nothing touches the real
data/voice_profiles/.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

from core import voice_clone as vc


def _write_profile(root: str, name: str, *, consent, source, with_wav=True):
    """Create data/voice_profiles/<name>/ under `root` with a meta.json (and
    optionally a reference.wav). Returns the profile dir."""
    pdir = os.path.join(root, name)
    os.makedirs(pdir, exist_ok=True)
    if with_wav:
        with open(os.path.join(pdir, "reference.wav"), "wb") as f:
            f.write(b"RIFF....WAVEfmt ")   # dummy bytes; never decoded in tests
    meta = {"name": name, "created_at": "2026-07-07T00:00:00",
            "source": source}
    if consent is not None:
        meta["consent"] = consent
    with open(os.path.join(pdir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return pdir


class ProfileRegistryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        # Point the module at our tempdir for the duration of the test.
        self._patch = mock.patch.object(vc, "PROFILES_DIR", self.root)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_load_profile_reads_meta_and_folds_in_paths(self):
        _write_profile(self.root, "me", consent=True, source="owner")
        meta = vc.load_profile("me")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["name"], "me")
        self.assertEqual(meta["source"], "owner")
        self.assertTrue(meta["reference_wav"].endswith("reference.wav"))
        self.assertTrue(os.path.isfile(meta["reference_wav"]))

    def test_load_profile_missing_returns_none(self):
        self.assertIsNone(vc.load_profile("nope"))

    def test_load_profile_bad_name_returns_none(self):
        self.assertIsNone(vc.load_profile(""))
        self.assertIsNone(vc.load_profile(None))  # type: ignore[arg-type]

    def test_load_profile_corrupt_meta_returns_none(self):
        pdir = os.path.join(self.root, "broken")
        os.makedirs(pdir)
        with open(os.path.join(pdir, "meta.json"), "w", encoding="utf-8") as f:
            f.write("{ not json")
        self.assertIsNone(vc.load_profile("broken"))

    def test_list_profiles_sorted_and_skips_dotdirs(self):
        _write_profile(self.root, "bravo", consent=True, source="owner")
        _write_profile(self.root, "alpha", consent=True, source="character")
        os.makedirs(os.path.join(self.root, "_hidden"))   # skipped
        names = [m["name"] for m in vc.list_profiles()]
        self.assertEqual(names, ["alpha", "bravo"])

    def test_list_profiles_missing_dir_returns_empty(self):
        with mock.patch.object(vc, "PROFILES_DIR", os.path.join(self.root, "gone")):
            self.assertEqual(vc.list_profiles(), [])


class ConsentGateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._patch = mock.patch.object(vc, "PROFILES_DIR", self.root)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.addCleanup(self._tmp.cleanup)

    def test_usable_owner_profile_passes(self):
        _write_profile(self.root, "me", consent=True, source="owner")
        self.assertTrue(vc.profile_is_usable(vc.load_profile("me")))

    def test_usable_character_profile_passes(self):
        _write_profile(self.root, "jarvis", consent=True, source="character")
        self.assertTrue(vc.profile_is_usable(vc.load_profile("jarvis")))

    def test_no_consent_flag_is_refused(self):
        _write_profile(self.root, "sneaky", consent=None, source="owner")
        self.assertFalse(vc.profile_is_usable(vc.load_profile("sneaky")))

    def test_consent_false_is_refused(self):
        _write_profile(self.root, "nope", consent=False, source="owner")
        self.assertFalse(vc.profile_is_usable(vc.load_profile("nope")))

    def test_truthy_but_not_true_consent_is_refused(self):
        # Guard the literal-True check: "yes"/1 must NOT count as consent.
        _write_profile(self.root, "truthy", consent="yes", source="owner")
        self.assertFalse(vc.profile_is_usable(vc.load_profile("truthy")))

    def test_disallowed_source_is_refused(self):
        # A celebrity / real-person source is out of scope even WITH consent.
        _write_profile(self.root, "celeb", consent=True, source="real_actor")
        self.assertFalse(vc.profile_is_usable(vc.load_profile("celeb")))

    def test_missing_reference_wav_is_refused(self):
        _write_profile(self.root, "nowav", consent=True, source="owner",
                       with_wav=False)
        self.assertFalse(vc.profile_is_usable(vc.load_profile("nowav")))

    def test_non_dict_is_refused(self):
        self.assertFalse(vc.profile_is_usable(None))
        self.assertFalse(vc.profile_is_usable("not a dict"))  # type: ignore[arg-type]


class ResolveActiveProfileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self._patch = mock.patch.object(vc, "PROFILES_DIR", self.root)
        self._patch.start()
        self.addCleanup(self._patch.stop)
        self.addCleanup(self._tmp.cleanup)
        _write_profile(self.root, "me", consent=True, source="owner")
        _write_profile(self.root, "unconsented", consent=None, source="owner")

    def test_disabled_returns_none(self):
        self.assertIsNone(vc.resolve_active_profile(False, "me"))

    def test_no_profile_name_returns_none(self):
        self.assertIsNone(vc.resolve_active_profile(True, ""))

    def test_unknown_profile_returns_none(self):
        self.assertIsNone(vc.resolve_active_profile(True, "ghost"))

    def test_unconsented_profile_returns_none(self):
        self.assertIsNone(vc.resolve_active_profile(True, "unconsented"))

    def test_enabled_consented_returns_meta(self):
        meta = vc.resolve_active_profile(True, "me")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["name"], "me")


class IsAvailableTests(unittest.TestCase):
    """is_available() must fail CLOSED for every missing precondition."""

    def setUp(self):
        # The in-process engine: pinned, so a box whose user_settings.json
        # selects the clone voice SERVER (core.config reads it at import)
        # still tests this path (2026-10-03).
        p = mock.patch.object(vc, "_cfg_model", return_value="chatterbox")
        p.start()
        self.addCleanup(p.stop)

    def _usable_profile(self):
        return {"name": "me", "source": "owner", "consent": True,
                "reference_wav": __file__}   # any existing file passes the wav check

    def test_false_when_disabled(self):
        with mock.patch.object(vc, "_cfg_enabled", return_value=False):
            self.assertFalse(vc.is_available())

    def test_false_when_no_usable_profile(self):
        with mock.patch.object(vc, "_cfg_enabled", return_value=True), \
             mock.patch.object(vc, "resolve_active_profile", return_value=None):
            self.assertFalse(vc.is_available())

    def test_false_when_package_missing(self):
        # The key CI scenario: chatterbox not importable → is_available False.
        with mock.patch.object(vc, "_cfg_enabled", return_value=True), \
             mock.patch.object(vc, "resolve_active_profile",
                               return_value=self._usable_profile()), \
             mock.patch.object(vc, "_chatterbox_importable", return_value=False), \
             mock.patch.object(vc, "_cuda_available", return_value=True):
            self.assertFalse(vc.is_available())

    def test_false_when_no_cuda(self):
        with mock.patch.object(vc, "_cfg_enabled", return_value=True), \
             mock.patch.object(vc, "resolve_active_profile",
                               return_value=self._usable_profile()), \
             mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            self.assertFalse(vc.is_available())

    def test_true_when_all_present(self):
        with mock.patch.object(vc, "_cfg_enabled", return_value=True), \
             mock.patch.object(vc, "resolve_active_profile",
                               return_value=self._usable_profile()), \
             mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True):
            self.assertTrue(vc.is_available())

    def test_exception_fails_closed(self):
        with mock.patch.object(vc, "_cfg_enabled", side_effect=RuntimeError("boom")):
            self.assertFalse(vc.is_available())


class ChatterboxImportableTests(unittest.TestCase):
    def test_false_when_find_spec_none(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(vc._chatterbox_importable())

    def test_true_when_find_spec_present(self):
        with mock.patch("importlib.util.find_spec", return_value=object()):
            self.assertTrue(vc._chatterbox_importable())

    def test_false_when_find_spec_raises(self):
        with mock.patch("importlib.util.find_spec", side_effect=ImportError):
            self.assertFalse(vc._chatterbox_importable())


class CudaAvailableTests(unittest.TestCase):
    def test_false_when_torch_absent(self):
        # Simulate `import torch` failing.
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertFalse(vc._cuda_available())


class SynthesizeFallbackTests(unittest.TestCase):
    """synthesize() must return None (→ caller falls back) on every failure
    path, and only return a waveform when the engine renders one."""

    def setUp(self):
        # The in-process engine: pinned, so a box whose user_settings.json
        # selects the clone voice SERVER (core.config reads it at import)
        # still tests this path (2026-10-03).
        p = mock.patch.object(vc, "_cfg_model", return_value="chatterbox")
        p.start()
        self.addCleanup(p.stop)

    def _usable_profile(self):
        return {"name": "me", "source": "owner", "consent": True,
                "reference_wav": __file__}

    def test_empty_text_returns_none(self):
        self.assertIsNone(vc.synthesize("   ", self._usable_profile()))

    def test_unusable_profile_returns_none(self):
        bad = {"name": "x", "source": "owner", "consent": False,
               "reference_wav": __file__}
        self.assertIsNone(vc.synthesize("hello", bad))

    def test_package_missing_returns_none(self):
        with mock.patch.object(vc, "_chatterbox_importable", return_value=False), \
             mock.patch.object(vc, "_cuda_available", return_value=True):
            self.assertIsNone(vc.synthesize("hello", self._usable_profile()))

    def test_no_cuda_returns_none(self):
        with mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            self.assertIsNone(vc.synthesize("hello", self._usable_profile()))

    def test_engine_load_failure_returns_none(self):
        with mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_load_engine", side_effect=RuntimeError("no model")):
            self.assertIsNone(vc.synthesize("hello", self._usable_profile()))

    @unittest.skipIf(vc.np is None, "numpy required for the render-path assertion")
    def test_successful_render_returns_waveform(self):
        import numpy as np
        fake_model = mock.MagicMock()
        fake_model.sr = 22050
        fake_model.generate.return_value = np.zeros(2048, dtype=np.float32)
        with mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_load_engine", return_value=fake_model):
            out = vc.synthesize("hello sir", self._usable_profile())
        self.assertIsNotNone(out)
        audio, sr = out
        self.assertEqual(sr, 22050)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.ndim, 1)
        fake_model.generate.assert_called_once()

    @unittest.skipIf(vc.np is None, "numpy required")
    def test_render_exception_returns_none(self):
        fake_model = mock.MagicMock()
        fake_model.generate.side_effect = RuntimeError("cuda oom")
        with mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_load_engine", return_value=fake_model):
            self.assertIsNone(vc.synthesize("hello", self._usable_profile()))

    @unittest.skipIf(vc.np is None, "numpy required")
    def test_2d_output_is_squeezed_to_mono(self):
        import numpy as np
        fake_model = mock.MagicMock()
        fake_model.sr = 24000
        fake_model.generate.return_value = np.zeros((1, 1000), dtype=np.float32)
        with mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_load_engine", return_value=fake_model):
            out = vc.synthesize("hi", self._usable_profile())
        self.assertIsNotNone(out)
        audio, sr = out
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(audio.shape[0], 1000)


class EngineCacheTests(unittest.TestCase):
    def test_reset_engine_cache_clears(self):
        vc._engine_cache[0] = object()
        vc._engine_key[0] = ("chatterbox", "me")
        vc._reset_engine_cache()
        self.assertIsNone(vc._engine_cache[0])
        self.assertIsNone(vc._engine_key[0])

    def test_load_engine_caches_by_key(self):
        # Fake the heavy import so _load_engine runs without chatterbox.
        fake_model = mock.MagicMock()
        fake_cls = mock.MagicMock()
        fake_cls.from_pretrained.return_value = fake_model
        fake_mod = mock.MagicMock()
        fake_mod.ChatterboxTTS = fake_cls
        self.addCleanup(vc._reset_engine_cache)
        with mock.patch.dict(sys.modules, {"chatterbox": mock.MagicMock(),
                                           "chatterbox.tts": fake_mod}), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            m1 = vc._load_engine({"name": "me"})
            m2 = vc._load_engine({"name": "me"})
        self.assertIs(m1, fake_model)
        self.assertIs(m2, fake_model)
        # Cached: from_pretrained only called once for the same key.
        fake_cls.from_pretrained.assert_called_once()


class DeviceSelectionTests(unittest.TestCase):
    """VOICE_CLONE_DEVICE knob + free-VRAM gating (finding #17). Unset knob must
    reproduce the old cuda/cpu pick with no gating; a chosen CUDA device is
    honoured and VRAM-checked, degrading to None when too full."""

    def test_unset_knob_uses_cuda_when_available(self):
        # _free_vram_ok pinned: the unset knob is VRAM-gated, and the real gate
        # reads the live card (a busy GPU would make this return None).
        with mock.patch.object(vc, "_cfg_device", return_value=""), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_free_vram_ok", return_value=True):
            self.assertEqual(vc._resolve_device(), "cuda")

    def test_unset_knob_uses_cpu_when_no_cuda(self):
        with mock.patch.object(vc, "_cfg_device", return_value=""), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            self.assertEqual(vc._resolve_device(), "cpu")

    def test_cpu_override_always_passes(self):
        with mock.patch.object(vc, "_cfg_device", return_value="cpu"), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            self.assertEqual(vc._resolve_device(), "cpu")

    def test_cuda_override_with_free_vram_is_honoured(self):
        with mock.patch.object(vc, "_cfg_device", return_value="cuda:1"), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_free_vram_ok", return_value=True):
            self.assertEqual(vc._resolve_device(), "cuda:1")

    def test_cuda_override_low_vram_degrades_to_none(self):
        with mock.patch.object(vc, "_cfg_device", return_value="cuda:1"), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_free_vram_ok", return_value=False):
            self.assertIsNone(vc._resolve_device())

    def test_cuda_override_without_cuda_degrades_to_none(self):
        with mock.patch.object(vc, "_cfg_device", return_value="cuda:0"), \
             mock.patch.object(vc, "_cuda_available", return_value=False):
            self.assertIsNone(vc._resolve_device())

    def test_device_index_parsing(self):
        self.assertEqual(vc._device_index("cuda"), 0)
        self.assertEqual(vc._device_index("cuda:1"), 1)
        self.assertEqual(vc._device_index("cuda:bogus"), 0)  # fails safe to 0

    def test_free_vram_ok_fails_open_without_torch(self):
        # No torch / no NVML on the CI box → probe unavailable → attempt the
        # load (True). NVML is made unreadable for real (hermetic on a GPU box).
        from core import gpu_probe
        with mock.patch.dict(sys.modules, {"torch": None}), \
                mock.patch.object(gpu_probe, "cuda_memory_mb",
                                  return_value=None):
            self.assertTrue(vc._free_vram_ok("cuda:0"))

    def test_free_vram_ok_reads_nvml_never_torch(self):
        # 2026-10-04: torch.cuda.mem_get_info creates a CUDA context on the
        # card it asks; the gate now reads NVML (core/gpu_probe) instead.
        from core import gpu_probe
        fake_torch = mock.Mock()
        fake_torch.cuda.mem_get_info.side_effect = AssertionError("context")
        six_gb = vc._MIN_FREE_VRAM_BYTES // (1024 * 1024)
        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
                mock.patch.object(gpu_probe, "cuda_memory_mb",
                                  return_value=(six_gb, 24576)) as probe:
            self.assertTrue(vc._free_vram_ok("cuda:1"))
            probe.return_value = (six_gb - 1, 24576)
            self.assertFalse(vc._free_vram_ok("cuda:1"))
        self.assertEqual(probe.call_args.args, (1,))
        fake_torch.cuda.mem_get_info.assert_not_called()

    def test_load_engine_threads_chosen_device_into_from_pretrained(self):
        fake_model = mock.MagicMock()
        fake_cls = mock.MagicMock()
        fake_cls.from_pretrained.return_value = fake_model
        fake_mod = mock.MagicMock()
        fake_mod.ChatterboxTTS = fake_cls
        self.addCleanup(vc._reset_engine_cache)
        with mock.patch.dict(sys.modules, {"chatterbox": mock.MagicMock(),
                                           "chatterbox.tts": fake_mod}), \
             mock.patch.object(vc, "_resolve_device", return_value="cuda:1"):
            vc._load_engine({"name": "me"})
        fake_cls.from_pretrained.assert_called_once_with(device="cuda:1")

    def test_load_engine_raises_when_device_unusable(self):
        # _resolve_device None (device too full) → _load_engine raises so
        # synthesize() converts it to a clean None fallback (no OOM contention).
        fake_mod = mock.MagicMock()
        fake_mod.ChatterboxTTS = mock.MagicMock()
        self.addCleanup(vc._reset_engine_cache)
        with mock.patch.dict(sys.modules, {"chatterbox": mock.MagicMock(),
                                           "chatterbox.tts": fake_mod}), \
             mock.patch.object(vc, "_resolve_device", return_value=None):
            with self.assertRaises(RuntimeError):
                vc._load_engine({"name": "me"})
        fake_mod.ChatterboxTTS.from_pretrained.assert_not_called()


class NormalizeNumbersForSpeechTests(unittest.TestCase):
    """_normalize_numbers_for_speech — chatterbox has NO text normaliser, so
    times/decimals/versions/percents must be pre-spelled (owner heard '20.07'
    as 'two thousand seven', 2026-07-10)."""

    def _n(self, s):
        return vc._normalize_numbers_for_speech(s)

    def test_clock_time_with_meridiem(self):
        self.assertEqual(self._n("It will conclude at 2:07 PM."),
                         "It will conclude at two oh seven p m.")

    def test_24h_time(self):
        self.assertEqual(self._n("It is 14:07."), "It is fourteen oh seven.")

    def test_on_the_hour(self):
        self.assertEqual(self._n("Meet at 10:00 AM."), "Meet at ten a m.")
        self.assertEqual(self._n("at 10:00 sharp"), "at ten o'clock sharp")

    def test_decimal_reported_bug(self):
        self.assertEqual(self._n("The reading is 20.07 today."),
                         "The reading is twenty point zero seven today.")

    def test_version_triplet(self):
        self.assertEqual(self._n("version 2.0.33, sir"),
                         "version two point zero point thirty three, sir")

    def test_percent(self):
        self.assertEqual(self._n("GPU at 87% now"),
                         "GPU at eighty seven percent now")
        self.assertEqual(self._n("CPU 20.5%"),
                         "CPU twenty point five percent")

    def test_non_times_left_alone(self):
        for s in ("ratio 3:2 in the score", "It is 25:99 not a time",
                  "That costs 1234 dollars.", "call 911 now"):
            self.assertEqual(self._n(s), s)

    def test_plain_integers_untouched(self):
        self.assertEqual(self._n("Open bay 42, sir."), "Open bay 42, sir.")

    def test_never_raises_and_returns_original_on_junk(self):
        self.assertEqual(self._n(""), "")
        self.assertIsNone(vc._normalize_numbers_for_speech(None))


class BigNumbersForSpeechTests(unittest.TestCase):
    """Big integers are spelled out before the clone (and Kokoro) render
    (2026-12-11: 2^32 = 4,294,967,296 was read as 'four thousand two hundred
    ninety-four thousand nine hundred sixty-seven three hundred ninety-six':
    chatterbox reads each comma group on its own, and _int_to_words stopped
    at 999,999 and fell back to digit-by-digit)."""

    def _n(self, s):
        return vc._normalize_numbers_for_speech(s)

    def test_two_to_the_thirty_second_with_commas(self):
        self.assertEqual(
            self._n("That is 4,294,967,296, sir."),
            "That is four billion two hundred ninety four million nine "
            "hundred sixty seven thousand two hundred ninety six, sir.")

    def test_the_same_number_without_commas(self):
        self.assertEqual(
            self._n("That is 4294967296."),
            "That is four billion two hundred ninety four million nine "
            "hundred sixty seven thousand two hundred ninety six.")

    def test_caret_power_is_read_as_a_power(self):
        self.assertEqual(self._n("2^32 is a big one"),
                         "two to the power of thirty two is a big one")

    def test_one_million(self):
        self.assertEqual(self._n("About 1,000,000 people."),
                         "About one million people.")
        self.assertEqual(self._n("About 1000000 people."),
                         "About one million people.")

    def test_comma_grouped_thousands(self):
        self.assertEqual(self._n("It costs 1,234 dollars."),
                         "It costs one thousand two hundred thirty four "
                         "dollars.")
        self.assertEqual(self._n("10,000 steps"), "ten thousand steps")

    def test_a_year_stays_a_year(self):
        self.assertEqual(self._n("Back in 2026, sir."), "Back in 2026, sir.")
        self.assertEqual(self._n("Since 1999."), "Since 1999.")

    def test_trillions_and_five_digit_plain(self):
        self.assertEqual(self._n("3,000,000,000,000"), "three trillion")
        self.assertEqual(self._n("12345 files"),
                         "twelve thousand three hundred forty five files")

    def test_negatives(self):
        self.assertEqual(self._n("It is -40 outside."),
                         "It is minus 40 outside.")
        self.assertEqual(self._n("Balance: -1,500."),
                         "Balance: minus one thousand five hundred.")
        self.assertEqual(self._n("Down to -3.5%"),
                         "Down to minus three point five percent")

    def test_ordinals(self):
        self.assertEqual(self._n("the 21st of December"),
                         "the twenty first of December")
        self.assertEqual(self._n("your 3rd and 12th tries"),
                         "your third and twelfth tries")
        self.assertEqual(self._n("the 1,000,000th visitor"),
                         "the one millionth visitor")
        self.assertEqual(self._n("the 100th day, the 2nd time"),
                         "the one hundredth day, the second time")

    def test_comma_grouped_decimal(self):
        self.assertEqual(self._n("1,234.56 miles"),
                         "one thousand two hundred thirty four point five six "
                         "miles")

    def test_percent_with_commas(self):
        self.assertEqual(self._n("up 1,200%"),
                         "up one thousand two hundred percent")

    def test_shapes_that_are_not_amounts_are_left_alone(self):
        for s in ("on 2026-12-11", "call 555-1234", "an RTX3090 card",
                  "build v3036", "code 00123", "the gemma4:26b model",
                  "ratio 3:2", "items 1, 2, 3", "range 5-10"):
            self.assertEqual(self._n(s), s)

    def test_int_to_words_covers_the_scales(self):
        self.assertEqual(vc._int_to_words(1_000_000), "one million")
        self.assertEqual(vc._int_to_words(2_000_000_001),
                         "two billion one")
        self.assertEqual(vc._int_to_words(999_999_999_999_999),
                         "nine hundred ninety nine trillion nine hundred "
                         "ninety nine billion nine hundred ninety nine "
                         "million nine hundred ninety nine thousand nine "
                         "hundred ninety nine")

    def test_spoken_length_text_counts_every_digit_as_words(self):
        # The take gate measures this text: no digits may be left in it.
        out = vc.spoken_length_text("In 2026, bay 42 had 4,294,967,296.")
        self.assertNotRegex(out, r"\d")
        self.assertIn("twenty twenty six", out)
        self.assertIn("forty two", out)
        self.assertIn("four billion", out)
        self.assertEqual(vc.spoken_length_text(""), "")
        self.assertEqual(vc.spoken_length_text(None), "")

    def test_synthesize_feeds_normalized_text_to_engine(self):
        # End-to-end through synthesize(): the engine must receive the
        # SPOKEN form, not the raw digits.
        fake_model = mock.MagicMock()
        fake_model.generate.return_value = None   # abort after generate
        prof = {"name": "me", "consent": True, "source": "owner",
                "reference_wav": "x.wav"}
        with mock.patch.object(vc, "profile_is_usable", return_value=True), \
             mock.patch.object(vc, "_chatterbox_importable", return_value=True), \
             mock.patch.object(vc, "_cuda_available", return_value=True), \
             mock.patch.object(vc, "_load_engine", return_value=fake_model):
            vc.synthesize("Done at 2:07 PM.", profile=prof)
        sent = fake_model.generate.call_args.args[0]
        self.assertEqual(sent, "Done at two oh seven p m.")


if __name__ == "__main__":
    unittest.main()
