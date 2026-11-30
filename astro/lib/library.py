"""The library of a data directory: library.toml describes each series from its frames' EXIF.

A series directory is named <date>-<time>-<kind>, and its section in library.toml records the camera, lens and
exposure settings of its frames. A dark or flat series that holds a master, dark.fit or flat.fit, can calibrate the
lights of later sessions taken with the same settings.
"""
from datetime import datetime, timedelta, timezone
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
# Series directories as capture names them, with a number added for a second series in the same minute
SERIES = re.compile(r"\d{8}-\d{4}-(light|dark|flat)(-\d+)?")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# The master a dark or flat series keeps, beside its frames
MASTERS = {"dark": "dark.fit", "flat": "flat.fit"}
# A dark only calibrates lights taken with the same sensor settings, and a flat lights taken through the same optics
DARK_KEYS = ("camera", "iso", "shutter")
FLAT_KEYS = ("camera", "scope", "focal", "aperture")
# What every frame of a series shares, kept once known, so a value written by hand outlives new frames
SETTINGS = ("camera", "scope", "focal", "shutter", "aperture", "iso")
# What a camera may not record, as through a telescope or a lens without contacts, and is then written by hand
EDITABLE = ("camera", "scope", "focal", "aperture")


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
    """Return an exposure time label as a number of seconds, or None when there is none."""
    return None if label is None else Fraction(str(label))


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
    temperatures = [temperature for _, temperature in readings if temperature is not None]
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


def changed_at(directory):
    """Return when a series' frames last changed, to the microsecond: adding, removing or converting a frame
    changes its directory."""
    microseconds = Path(directory).stat().st_mtime_ns // 1000
    return (EPOCH + timedelta(microseconds=microseconds)).astimezone()


def load(root):
    path = Path(root) / NAME
    try:
        with path.open("rb") as file:
            library = tomllib.load(file)
    except FileNotFoundError:
        return {}
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LibraryError(f"Could not read {path}: {exc}") from exc
    return library


def dumps(library):
    """Write the library as TOML, one section per series in order, each holding text and numbers."""
    lines = []
    for name in sorted(library):
        lines.append(f"[{name}]")
        for key, value in library[name].items():
            # A JSON string is a valid TOML basic string
            if isinstance(value, str):
                text = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, datetime):
                # A TOML offset date-time, read back as the same datetime
                text = value.isoformat()
            else:
                text = repr(value)
            lines.append(f"{key} = {text}")
        lines.append("")
    return "\n".join(lines)


def save(root, library):
    path = Path(root) / NAME
    temporary = path.with_name(f".{NAME}.tmp")
    temporary.write_text(dumps(library))
    temporary.replace(path)


def night(name):
    """Return the date of the night a series was taken in: one after midnight belongs to the evening before."""
    taken = datetime.strptime(name[:13], "%Y%m%d-%H%M")
    return (taken - timedelta(days=1) if taken.hour < 12 else taken).date()


def edit(root, names, values):
    """Set the camera and optics of series, as {key: value}, where None takes the value out."""
    entries = load(root)
    for name in names:
        for key, value in values.items():
            if value is None:
                entries[name].pop(key, None)
            else:
                entries[name][key] = value
    save(root, entries)
    return entries


def remove(root, name):
    """Take a series' section out of the library, as when its directory is deleted."""
    entries = load(root)
    if entries.pop(name, None) is not None:
        save(root, entries)


def record(root, name, skip=()):
    """Describe one series again from its frames, as when the series ends, and any other that changed."""
    return update(root, skip=skip, force=(name,))


def update(root, skip=(), force=(), problems=None):
    """Describe each series that has frames but no section yet, or whose frames changed, and return the library.

    Each section records in updated when its series' frames last changed, as read just before describing them,
    so frames added meanwhile make the series look changed next time. A section without updated, as one written
    by hand, is kept as it is and given one. A series named in force is described again regardless, and one named
    in skip, still being captured, waits until it ends. A series that cannot be read is left as it was, and
    reported in problems as (name, message), so the others still count.
    """
    root = Path(root)
    library = load(root)
    changed = False
    for directory in sorted(root.iterdir()):
        name = directory.name
        if name in skip or kind(name) is None:
            continue
        try:
            observed = changed_at(directory)
            known = library.get(name)
            if known is not None and name not in force:
                if "updated" not in known:
                    library[name], changed = {**known, "updated": observed}, True
                    continue
                if observed <= known["updated"]:
                    continue
            section = describe(directory)
        except (OSError, ValueError) as exc:
            if problems is not None:
                problems.append((name, str(exc)))
            continue
        if section is not None:
            # The frames only fill in the settings the section lacks, and give the temperature of them all
            kept = {key: value for key, value in (known or {}).items() if key in SETTINGS}
            library[name], changed = {**section, **kept, "updated": observed}, True
    if changed:
        save(root, library)
    return library


def _distance(first, second):
    return math.inf if first is None or second is None else abs(first - second)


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
