"""The library of a data directory: library.toml describes each series from its frames' EXIF.

A series directory is named <date>-<time>-<kind>, and its section in library.toml records the camera, lens and
exposure settings of its frames. A dark or flat series that holds a master, dark.fit or flat.fit, can calibrate the
lights of later sessions taken with the same settings.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import statistics
import tomllib

from astropy.io import fits

from astro.convert import camera_temperature, exif_value, read_tags

NAME = "library.toml"
# The fingerprint of each series' frames when it was last described, which tells when to describe it again
STATE = ".library.json"
# Series directories as capture names them, with a number added for a second series in the same minute
SERIES = re.compile(r"\d{8}-\d{4}-(light|dark|flat)(-\d+)?")
# The master a dark or flat series keeps, beside its frames
MASTERS = {"dark": "dark.fit", "flat": "flat.fit"}
# A dark only calibrates lights taken with the same sensor settings, and a flat lights taken through the same optics
DARK_KEYS = ("camera", "iso", "shutter")
FLAT_KEYS = ("camera", "scope", "focal", "aperture")


class LibraryError(ValueError):
    pass


def kind(name):
    """Return the kind of frames of a series directory name, or None for any other name."""
    match = SERIES.fullmatch(name)
    return match.group(1) if match else None


def is_frame(path):
    """Tell whether a FITS file in a series directory is a frame, rather than a master or a stack."""
    return path.suffix == ".fit" and path.name not in MASTERS.values() and not path.name.endswith("-stack.fit")


def raw_files(directory):
    return sorted(path for path in Path(directory).iterdir() if path.suffix.lower() == ".cr2")


def master_path(root, name):
    return Path(root) / name / MASTERS[kind(name)]


def shutter_label(seconds):
    """Name an exposure time as a camera does: 1/500 below a second, 5 or 0.3 otherwise."""
    seconds = Fraction(seconds).limit_denominator(100000)
    if 0 < seconds < 1 and (1 / seconds).denominator == 1:
        return f"1/{1 / seconds}"
    return f"{float(seconds):g}"


def seconds(label):
    """Return an exposure time label as a number of seconds, or None when it is not one."""
    try:
        return Fraction(str(label))
    except (ValueError, ZeroDivisionError):
        return None


def number(value):
    """Return a whole number as an int, so library.toml says 28 rather than 28.0."""
    value = float(value)
    return int(value) if value.is_integer() else round(value, 3)


def describe(directory):
    """Describe a series from its exposures: each RAW file's EXIF, and the header of each FITS frame without one.

    A RAW file and the FITS frame converted from it are one exposure. Return None for a directory with no frames.
    """
    directory = Path(directory)
    raws = raw_files(directory)
    stems = {path.stem for path in raws}
    converted = [path for path in sorted(directory.glob("*.fit")) if is_frame(path) and path.stem not in stems]
    readings = [_raw_reading(read_tags(path)) for path in raws] + [_fits_reading(fits.getheader(path))
                                                                  for path in converted]
    if not readings:
        return None
    values, _ = readings[0]
    section = {}
    for key, value in values.items():
        if value is None or str(value).strip() == "":
            continue
        if key in ("focal", "aperture", "iso"):
            try:
                value = number(Fraction(str(value)))
            except (ValueError, ZeroDivisionError):
                continue
        else:
            value = str(value).strip()
        section[key] = value
    temperatures = [temperature for _, temperature in readings
                    if isinstance(temperature, (int, float)) and not isinstance(temperature, bool)]
    if temperatures:
        section["temperature"] = number(statistics.median(temperatures))
    return section


def _raw_reading(tags):
    exposure = exif_value(tags, "EXIF ExposureTime")
    return {
        "camera": exif_value(tags, "Image Model"),
        "scope": exif_value(tags, "EXIF LensModel"),
        "focal": exif_value(tags, "EXIF FocalLength"),
        "shutter": None if exposure is None else shutter_label(Fraction(exposure)),
        "aperture": exif_value(tags, "EXIF FNumber"),
        "iso": exif_value(tags, "EXIF ISOSpeedRatings"),
    }, camera_temperature(tags)


def _fits_reading(header):
    exposure = header.get("EXPTIME")
    return {
        "camera": header.get("INSTRUME"),
        "scope": header.get("OBJECTIV"),
        "focal": header.get("FOCALLEN"),
        "shutter": None if exposure is None else shutter_label(exposure),
        "aperture": header.get("FNUMBER"),
        "iso": header.get("ISO"),
    }, header.get("CCD-TEMP")


def fingerprint(directory):
    """Name, size and time of each frame of a series, which change whenever a frame is added, removed or converted."""
    frames = [path for path in Path(directory).iterdir()
              if path.suffix.lower() == ".cr2" or is_frame(path)]
    return sorted([path.name, (stat := path.stat()).st_size, stat.st_mtime_ns] for path in frames)


def load_state(root):
    """Return the fingerprint of each series as it was when last described, kept beside library.toml."""
    try:
        state = json.loads((Path(root) / STATE).read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def load(root):
    path = Path(root) / NAME
    try:
        with path.open("rb") as file:
            library = tomllib.load(file)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LibraryError(f"Could not read {path}: {exc}") from exc
    return {name: section for name, section in library.items() if isinstance(section, dict)}


def dumps(library):
    """Write the library as TOML, one section per series in order, each holding text and numbers."""
    lines = []
    for name in sorted(library):
        lines.append(f"[{name}]")
        for key, value in library[name].items():
            # A JSON string is a valid TOML basic string
            text = json.dumps(value, ensure_ascii=False) if isinstance(value, str) else repr(value)
            lines.append(f"{key} = {text}")
        lines.append("")
    return "\n".join(lines)


def save(root, library):
    path = Path(root) / NAME
    temporary = path.with_name(f".{NAME}.tmp")
    temporary.write_text(dumps(library))
    temporary.replace(path)


def record(root, name, skip=()):
    """Describe one series again from its frames, as when the series ends, and any other that changed."""
    return update(root, skip=skip, force=(name,))


def update(root, skip=(), force=(), problems=None):
    """Describe each series that has frames but no section yet, or whose frames changed, and return the library.

    Each series' frames are fingerprinted just before it is described, so frames added meanwhile change the
    fingerprint, and the series is described again next time. A section without a fingerprint, as one written by
    hand, is kept until its frames change. A series named in force is described again regardless, and one named
    in skip, still being captured, waits until it ends. A series that cannot be read is left as it was, and
    reported in problems as (name, message), so the others still count.
    """
    root = Path(root)
    library = load(root)
    state = load_state(root)
    changed = recorded = False
    for directory in sorted(root.iterdir()) if root.is_dir() else []:
        name = directory.name
        if name in skip or kind(name) is None or not directory.is_dir():
            continue
        try:
            observed = fingerprint(directory)
            if name in library and name not in force:
                if name not in state:
                    state[name], recorded = observed, True
                if state[name] == observed:
                    continue
            section = describe(directory)
        except (OSError, ValueError) as exc:
            if problems is not None:
                problems.append((name, str(exc)))
            continue
        if section is None:
            continue
        state[name], recorded = observed, True
        if library.get(name) != section:
            library[name], changed = section, True
    if changed:
        save(root, library)
    if changed or recorded:
        temporary = root / f"{STATE}.tmp"
        temporary.write_text(json.dumps(state, indent=1, sort_keys=True))
        temporary.replace(root / STATE)
    return library


def _distance(first, second):
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in (first, second)):
        return math.inf
    return abs(first - second)


def find(root, library, kind_name, light):
    """Return the name of the dark or flat series whose master suits the lights described by a section, or None.

    Darks need the same camera, ISO and shutter speed, and the closest temperature wins, then the newest.
    Flats need the same camera, lens, focal length and aperture, and the newest wins.
    Every one of those must be known on both sides: two lenses that record no model would otherwise pass for one.
    """
    keys = DARK_KEYS if kind_name == "dark" else FLAT_KEYS
    value = lambda section, key: seconds(section.get(key)) if key == "shutter" else section.get(key)
    if any(value(light, key) is None for key in keys):
        return None
    matches = []
    for name, section in library.items():
        if kind(name) != kind_name or not master_path(root, name).is_file():
            continue
        if any(value(section, key) != value(light, key) for key in keys):
            continue
        distance = _distance(section.get("temperature"), light.get("temperature")) if kind_name == "dark" else 0
        # Names start with the date and time, so the greatest name is the newest series
        matches.append((-distance, name))
    return max(matches)[1] if matches else None
