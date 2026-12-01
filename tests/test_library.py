import os
from pathlib import Path
import shutil
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from astro.lib import library

DARK = {"camera": "Canon EOS 600D", "iso": 800, "shutter": "5"}
FLAT = {"camera": "Canon EOS 600D", "scope": "Tamron 28-75mm f/4", "focal": 28, "aperture": 5}


class Tag:
    """An EXIF tag as exifread gives it, which reads as its printable text."""

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


def tags(exposure="1/500", temperature="18 C", **extra):
    values = {"Image Model": "Canon EOS 600D", "EXIF LensModel": "Tamron 28-75mm f/4", "EXIF FocalLength": "28",
              "EXIF ExposureTime": exposure, "EXIF FNumber": "5", "EXIF ISOSpeedRatings": "800",
              "MakerNote CameraTemperature": temperature, **extra}
    return {key: Tag(value) for key, value in values.items() if value is not None}


class LibraryCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def series(self, name, raws=2, master=False):
        directory = self.root / name
        directory.mkdir()
        for index in range(raws):
            (directory / f"IMG_{index:04d}.CR2").write_text("raw")
        if master:
            (directory / library.MASTERS[library.kind(name)]).write_text("master")
        return directory


class DescribeTests(LibraryCase):
    def test_a_series_is_described_from_its_raw_files_exif(self):
        directory = self.series("20261127-2350-dark", raws=3)
        readings = iter([tags(temperature="17 C"), tags(temperature="19 C"), tags(temperature="18 C")])
        with patch.object(library, "read_tags", side_effect=lambda path: next(readings)):
            section = library.describe(directory)
        self.assertEqual(section, {"camera": "Canon EOS 600D", "scope": "Tamron 28-75mm f/4", "focal": 28,
                                   "shutter": "1/500", "aperture": 5, "iso": 800, "temperature": 18})

    def test_exposures_and_apertures_read_as_a_camera_names_them(self):
        directory = self.series("20261127-2350-light", raws=1)
        for exposure, label in [("5", "5"), ("30", "30"), ("1/4", "1/4"), ("3/10", "0.3"), ("13/10", "1.3")]:
            with self.subTest(exposure=exposure):
                with patch.object(library, "read_tags", return_value=tags(exposure, None, **{"EXIF FNumber": "28/5"})):
                    section = library.describe(directory)
                self.assertEqual((section["shutter"], section["aperture"]), (label, 5.6))
                self.assertNotIn("temperature", section)

    def test_a_lens_without_contacts_leaves_out_what_it_does_not_record(self):
        directory = self.series("20261127-2350-light", raws=1)
        missing = {"EXIF LensModel": None, "EXIF FNumber": "0", "EXIF FocalLength": None}
        with patch.object(library, "read_tags", return_value=tags(**missing)):
            section = library.describe(directory)
        self.assertNotIn("scope", section)
        self.assertNotIn("focal", section)

    def test_without_raw_files_the_fits_frames_describe_the_series(self):
        directory = self.root / "20261127-2350-dark"
        directory.mkdir()
        for index, temperature in enumerate((16, 20)):
            header = fits.Header({"INSTRUME": "Canon EOS 600D", "ISO": 800, "EXPTIME": 0.002, "FNUMBER": 5.6,
                                  "FOCALLEN": 28.0, "CCD-TEMP": temperature})
            fits.writeto(directory / f"frame{index}.fit", np.zeros((2, 2)), header)
        # Neither the master nor a stack is a frame
        fits.writeto(directory / "dark.fit", np.zeros((2, 2)), fits.Header({"ISO": 100}))
        self.assertEqual(library.describe(directory), {"camera": "Canon EOS 600D", "focal": 28, "shutter": "1/500",
                                                       "aperture": 5.6, "iso": 800, "temperature": 18})

    def test_a_raw_file_and_its_fits_frame_are_one_exposure_beside_fits_only_frames(self):
        directory = self.series("20261127-2350-dark", raws=1)
        for name, temperature in (("IMG_0000.fit", 28), ("old0.fit", 10), ("old1.fit", 10)):
            fits.writeto(directory / name, np.zeros((2, 2)), fits.Header({"INSTRUME": "Canon EOS 600D", "ISO": 800,
                                                                          "EXPTIME": 5.0, "CCD-TEMP": temperature}))
        with patch.object(library, "read_tags", return_value=tags(temperature="28 C")):
            section = library.describe(directory)
        # 28 °C once for the RAW file and its frame, and 10 °C for each frame without a RAW file
        self.assertEqual(section["temperature"], 10)

    def test_a_series_without_frames_is_not_described(self):
        self.assertIsNone(library.describe(self.series("20261127-2350-light", raws=0)))


class FileTests(LibraryCase):
    def test_sections_are_written_in_order_as_toml(self):
        entries = {"20261127-2350-dark": {"camera": "Canon EOS 600D", "focal": 28, "aperture": 5.6, "shutter": "1/500"},
                   "20261127-2130-flat": {"scope": 'Lens "with" quotes'}}
        library.save(self.root, entries)
        text = (self.root / library.NAME).read_text()
        self.assertTrue(text.startswith("[20261127-2130-flat]\nscope = \"Lens \\\"with\\\" quotes\"\n\n"
                                        "[20261127-2350-dark]\ncamera = \"Canon EOS 600D\"\nfocal = 28\n"))
        self.assertEqual(tomllib.loads(text), entries)
        self.assertEqual(library.load(self.root), entries)

    def test_missing_series_are_added_and_others_kept(self):
        self.series("20261127-2130-flat")
        self.series("20261127-2200-light")
        self.series("20261127-2350-dark", raws=0)
        (self.root / "notes").mkdir()
        library.save(self.root, {"20261127-2130-flat": {"camera": "edited by hand"}})
        with patch.object(library, "read_tags", return_value=tags()):
            entries = library.update(self.root, skip=("20261127-2200-light",))
        self.assertEqual(list(entries), ["20261127-2130-flat"])
        with patch.object(library, "read_tags", return_value=tags()):
            entries = library.update(self.root)
        # A series without frames yet waits for them
        self.assertEqual(sorted(entries), ["20261127-2130-flat", "20261127-2200-light"])
        self.assertEqual(entries["20261127-2130-flat"]["camera"], "edited by hand")
        self.assertEqual(library.load(self.root), entries)

    def test_a_series_whose_frames_changed_is_described_again(self):
        directory = self.series("20261127-2350-dark", raws=1)
        with patch.object(library, "read_tags", return_value=tags(temperature="10 C")):
            library.update(self.root)
        self.assertEqual(library.load(self.root)["20261127-2350-dark"]["temperature"], 10)
        # Unchanged frames are not read again
        with patch.object(library, "read_tags", side_effect=AssertionError("read again")):
            library.update(self.root)
        (directory / "IMG_0001.CR2").write_text("raw")
        written = (self.root / library.NAME).stat().st_mtime_ns
        os.utime(directory, ns=(written + 10**9, written + 10**9))
        with patch.object(library, "read_tags", return_value=tags(temperature="28 C")):
            entries = library.update(self.root)
        self.assertEqual(entries["20261127-2350-dark"]["temperature"], 28)
        self.assertEqual(library.load(self.root), entries)

    def test_recording_a_new_series_does_not_hide_a_change_to_another(self):
        darks = self.series("20261127-2350-dark", raws=1)
        with patch.object(library, "read_tags", return_value=tags(temperature="10 C")):
            library.update(self.root)
        # Frames are added to the darks, then a light series ends and is recorded
        (darks / "IMG_0001.CR2").write_text("raw")
        written = (self.root / library.NAME).stat().st_mtime_ns
        # Just after the last write, as the clock may not have moved on in between
        os.utime(darks, ns=(written + 1, written + 1))
        self.series("20261128-2200-light", raws=1)
        with patch.object(library, "read_tags", return_value=tags(temperature="28 C")):
            library.record(self.root, "20261128-2200-light")
        with patch.object(library, "read_tags", side_effect=AssertionError("read again")):
            entries = library.update(self.root)
        self.assertEqual(entries["20261127-2350-dark"]["temperature"], 28)
        self.assertIn("20261128-2200-light", entries)

    def test_a_series_that_ends_is_described_again(self):
        self.series("20261127-2350-dark")
        library.save(self.root, {"20261127-2350-dark": {"temperature": 30}})
        with patch.object(library, "read_tags", return_value=tags()):
            library.record(self.root, "20261127-2350-dark")
        self.assertEqual(library.load(self.root)["20261127-2350-dark"]["temperature"], 18)

    def test_frames_added_while_a_series_is_described_are_seen_next_time(self):
        directory = self.series("20261127-2350-dark", raws=1)

        def copy_meanwhile(path):
            (directory / "IMG_0009.CR2").write_text("raw")
            return tags(temperature="10 C")

        with patch.object(library, "read_tags", side_effect=copy_meanwhile):
            library.update(self.root)
        with patch.object(library, "read_tags", return_value=tags(temperature="28 C")):
            entries = library.update(self.root)
        self.assertEqual(entries["20261127-2350-dark"]["temperature"], 28)

    def test_settings_written_by_hand_outlive_new_frames(self):
        directory = self.series("20261127-2350-dark", raws=1)
        library.save(self.root, {"20261127-2350-dark": {"camera": "edited by hand"}})
        with patch.object(library, "read_tags", side_effect=AssertionError("read again")):
            section = library.update(self.root)["20261127-2350-dark"]
            # A section without a time is kept, and given the time its frames last changed
            self.assertEqual(section, {"camera": "edited by hand", "updated": library.changed_at(directory)})
            library.save(self.root, {"20261127-2350-dark": {**section, "camera": "edited again"}})
            self.assertEqual(library.update(self.root)["20261127-2350-dark"]["camera"], "edited again")
        (directory / "IMG_0001.CR2").write_text("raw")
        with patch.object(library, "read_tags", return_value=tags()):
            section = library.update(self.root)["20261127-2350-dark"]
        # The frames fill in what the section lacks and give its temperature, but leave the camera written by hand
        self.assertEqual((section["camera"], section["iso"], section["temperature"]), ("edited again", 800, 18))
        # A setting taken out of the section comes back from the frames
        del section["camera"]
        library.save(self.root, {"20261127-2350-dark": section})
        (directory / "IMG_0002.CR2").write_text("raw")
        with patch.object(library, "read_tags", return_value=tags()):
            self.assertEqual(library.update(self.root)["20261127-2350-dark"]["camera"], "Canon EOS 600D")

    def test_a_night_runs_from_noon_to_noon(self):
        for name, night in [("20261127-2130-light", "2026-11-27"), ("20261128-0130-dark", "2026-11-27"),
                            ("20261128-1159-flat", "2026-11-27"), ("20261128-1200-flat", "2026-11-28")]:
            with self.subTest(name=name):
                self.assertEqual(str(library.night(name)), night)

    def test_a_damaged_series_is_reported_and_the_others_described(self):
        damaged = self.root / "20261127-2130-flat"
        damaged.mkdir()
        (damaged / "frame0.fit").write_text("not a FITS file")
        self.series("20261127-2200-light")
        problems = []
        with patch.object(library, "read_tags", return_value=tags()):
            entries = library.update(self.root, problems=problems)
        self.assertEqual(list(entries), ["20261127-2200-light"])
        self.assertEqual([name for name, _ in problems], ["20261127-2130-flat"])

    def test_an_unreadable_library_is_reported_rather_than_overwritten(self):
        (self.root / library.NAME).write_text("[20261127-2350-dark\n")
        self.series("20261127-2200-light")
        with self.assertRaisesRegex(library.LibraryError, "Could not read .*library.toml"):
            library.update(self.root)
        self.assertEqual((self.root / library.NAME).read_text(), "[20261127-2350-dark\n")


class FindTests(LibraryCase):
    def add(self, entries, name, section, master=True):
        self.series(name, raws=0, master=master)
        entries[name] = section

    def test_darks_match_the_sensor_settings_then_the_temperature_then_the_newest(self):
        entries = {}
        self.add(entries, "20261001-2200-dark", {**DARK, "temperature": 12})
        self.add(entries, "20261120-2200-dark", {**DARK, "temperature": 25})
        self.add(entries, "20261125-2200-dark", {**DARK, "shutter": "5.0"})
        self.add(entries, "20261126-2200-dark", {**DARK, "iso": 1600, "temperature": 10})
        self.add(entries, "20261127-2200-dark", {**DARK, "temperature": 10}, master=False)
        find = lambda light: library.find(self.root, entries, "dark", light)
        self.assertEqual(find({**DARK, "temperature": 10}), "20261001-2200-dark")
        self.assertEqual(find({**DARK, "temperature": 22}), "20261120-2200-dark")
        # Without a temperature to match, the newest wins
        self.assertEqual(find(DARK), "20261125-2200-dark")
        self.assertIsNone(find({**DARK, "shutter": "30"}))
        self.assertIsNone(find({**DARK, "camera": "Canon EOS 20D"}))

    def test_settings_unknown_on_either_side_match_nothing(self):
        entries = {}
        manual = {"camera": "Canon EOS 600D", "aperture": 5}
        self.add(entries, "20261101-1800-flat", manual)
        self.add(entries, "20261102-1800-flat", FLAT)
        self.add(entries, "20261103-2200-dark", {"camera": "Canon EOS 600D", "iso": 800})
        # Two lenses that record no model or focal length would otherwise pass for one
        self.assertIsNone(library.find(self.root, entries, "flat", manual))
        self.assertIsNone(library.find(self.root, entries, "flat", {**FLAT, "scope": None}))
        self.assertIsNone(library.find(self.root, entries, "dark", {"camera": "Canon EOS 600D", "iso": 800}))
        self.assertEqual(library.find(self.root, entries, "flat", FLAT), "20261102-1800-flat")

    def test_flats_match_the_optics_whatever_the_iso_and_shutter_and_the_newest_wins(self):
        entries = {}
        self.add(entries, "20261101-1800-flat", {**FLAT, "iso": 100, "shutter": "1/50"})
        self.add(entries, "20261120-1800-flat", {**FLAT, "iso": 200})
        self.add(entries, "20261125-1800-flat", {**FLAT, "focal": 75})
        light = {**FLAT, "iso": 800, "shutter": "5"}
        self.assertEqual(library.find(self.root, entries, "flat", light), "20261120-1800-flat")
        self.assertEqual(library.find(self.root, entries, "flat", {**light, "focal": 75}), "20261125-1800-flat")
        self.assertIsNone(library.find(self.root, entries, "flat", {**light, "aperture": 8}))
        self.assertIsNone(library.find(self.root, entries, "dark", light))


if __name__ == "__main__":
    unittest.main()
