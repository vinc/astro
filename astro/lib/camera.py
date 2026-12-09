from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import signal
import subprocess
import threading

import exifread
import matplotlib.image
import matplotlib.pyplot as plt
import numpy as np
import rawpy
from astropy.io import fits
from astropy.visualization import ZScaleInterval

from astro.lib.gphoto import ENGLISH, custom_function, drive_options, get_config, run_gphoto2, set_custom_function

@dataclass(frozen=True)
class Camera:
    name: str
    pixel_size: float  # micrometers
    live_view: bool
    # Custom function that sets what the shutter button does, and the values that move autofocus off it
    back_button_focus: tuple | None = None
    # Where capture stores a series by default: "ram" downloads each frame as it is taken, "card" downloads at the end
    capture_target: str = "card"

# Names match the EXIF model that the camera writes into its RAW files
CAMERAS = {camera.name: camera for camera in [
    Camera("Canon EOS 20D", pixel_size=6.4, live_view=False),
    # C.Fn IV-1: AF/AE lock becomes AE lock/AF, and AF/AF lock (no AE lock) becomes AE/AF (no AE lock)
    # Frames come about 8 s apart through RAM against 9 s onto the card, before its download, for 5 s exposures
    Camera("Canon EOS 600D", pixel_size=4.3, live_view=True, back_button_focus=(0x701, {0: 1, 2: 3}),
           capture_target="ram"),
]}

def pixel_scale(camera, focal_length, binning=1):
    """Return the image scale in arcseconds per pixel."""
    return 206.265 * camera.pixel_size * binning / focal_length

def fits_binning(header):
    """Return the pixel binning of a FITS image, or None when it is unknown or not a positive number."""
    # Stacks are binned 2x2, including those made before they recorded it
    default = 2 if "NCOMBINE" in header or "STACKMTH" in header else 1 if "RAWFILE" in header else None
    binning = header.get("XBINNING", default)
    # Other software may write binning as text or nonsense, which leaves the scale unknown
    if isinstance(binning, bool) or not isinstance(binning, (int, float)) or not binning > 0:
        return None
    return float(binning)

def image_optics(path):
    """Return the camera model, focal length in mm, and pixel binning recorded in a RAW or FITS image."""
    path = Path(path)
    binning = 1
    if path.suffix.lower() in {".fit", ".fits", ".new"}:
        header = fits.getheader(path)
        model, focal = header.get("INSTRUME"), header.get("FOCALLEN")
        # Stacks are binned 2x2, including those made before they recorded it
        # A FITS image of unknown origin is taken as unbinned, as before binning was recorded
        binning = fits_binning(header) if any(key in header for key in ("XBINNING", "NCOMBINE", "STACKMTH")) else 1
    else:
        with path.open("rb") as file:
            tags = exifread.process_file(file, details=False)
        model, focal = tags.get("Image Model"), tags.get("EXIF FocalLength")
        model = None if model is None else str(model).strip()
        focal = None if focal is None else float(Fraction(str(focal)))
    focal = float(focal) if isinstance(focal, (int, float)) and focal > 0 else None
    return model, focal, binning

def preview_figure(**kwargs):
    help_text = (
        "Use --save-preview FILE to save the preview as an image instead, with --no-plot to skip the window"
    )
    try:
        figure = plt.figure(**kwargs)
    # Each GUI toolkit has its own error for a missing or unreachable display, such as Tk's TclError
    except Exception as exc:
        raise SystemExit(f"Cannot open a preview window: {exc}\n{help_text}") from exc
    if figure.canvas.required_interactive_framework is None:
        plt.close(figure)
        raise SystemExit(f"Matplotlib backend '{plt.get_backend()}' cannot open a preview window\n{help_text}")
    return figure

def ensure_back_button_focus():
    """Stop the shutter button from autofocusing, so captures keep a focus set by driving the lens.

    Return the camera model when its setting was changed, or None when it was already set or is unknown.
    """
    model, functions = get_config("cameramodel", "customfuncex")
    camera = CAMERAS.get(model)
    if camera is None or camera.back_button_focus is None:
        return None
    function, changes = camera.back_button_focus
    current = custom_function(functions, function)
    if current not in changes:
        return None
    run_gphoto2(["gphoto2", "--set-config", f"customfuncex={set_custom_function(functions, function, changes[current])}"])
    return model

def live_preview(directory, zoom=None, drive=0, step=2, iso=None):
    """Grab one live-view frame, optionally zoomed and after moving the focus, and return its path."""
    directory = Path(directory).resolve()
    command = ["gphoto2", "--set-config", "viewfinder=1"]
    # With exposure simulation, the ISO sets how bright the live view looks
    if iso is not None:
        command += ["--set-config", f"iso={iso}"]
    if zoom is not None:
        command += ["--set-config", f"eoszoom={zoom}"]
    command += drive_options(drive, step)
    command += ["--capture-preview", "--force-overwrite", "--filename", "preview.jpg"]
    # gphoto2 prefixes preview names with thumb_, so run it where that name stays inside the directory
    # gphoto2 reports each saved file on stdout, which would clutter the measurements
    run_gphoto2(command, cwd=directory, stdout=subprocess.DEVNULL)
    files = list(directory.glob("*preview.jpg"))
    if len(files) != 1:
        raise RuntimeError("Expected one downloaded live-view frame")
    return files[0]

# What gphoto2 --capture-movie prints of its own, as it starts, fails or ends a stream
MOVIE_NOTICES = ("Capturing preview frames", "Movie capture", "ERROR: Movie capture", "Ctrl-C pressed")


class LiveView:
    """Keep the camera in live view, streaming its frames from one gphoto2 process until closed.

    A gphoto2 run that grabs one frame enters live view and leaves it as it exits, flipping the mirror for each
    frame; this one keeps it up. No other gphoto2 run reaches the camera meanwhile, so hold camera_lock while open.
    """

    def __init__(self, zoom=None, iso=None):
        # Quiet, as Ctrl-C would otherwise print its notice among the frames on stdout
        command = ["gphoto2", "--quiet", "--set-config", "viewfinder=1"]
        if iso is not None:
            command += ["--set-config", f"iso={iso}"]
        if zoom is not None:
            command += ["--set-config", f"eoszoom={zoom}"]
        command += ["--capture-movie", "--stdout"]
        try:
            # A session of its own, so Ctrl-C in the terminal reaches only Astro, whose close sends the one SIGINT:
            # gphoto2 aborts on a second one, without taking the camera out of live view
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=ENGLISH,
                                            start_new_session=True)
        except FileNotFoundError:
            raise SystemExit("gphoto2 not found")
        self.condition = threading.Condition()
        self.latest = None
        self.count = 0
        self.ended = False
        self.messages = deque(maxlen=20)
        self.message_reader = threading.Thread(target=self._read_messages, daemon=True)
        self.threads = [threading.Thread(target=self._read_frames, daemon=True), self.message_reader]
        for thread in self.threads:
            thread.start()

    def _read_frames(self):
        """Split the stream, JPEG images one after another, into frames."""
        buffer = b""
        while chunk := self.process.stdout.read1(1 << 16):
            buffer += chunk
            while (start := buffer.find(b"\xff\xd8")) >= 0 and (end := buffer.find(b"\xff\xd9", start + 2)) >= 0:
                with self.condition:
                    self.latest = buffer[start:end + 2]
                    self.count += 1
                    self.condition.notify_all()
                buffer = buffer[end + 2:]
        with self.condition:
            self.ended = True
            self.condition.notify_all()

    def _read_messages(self):
        for line in self.process.stderr:
            self.messages.append(line.decode(errors="replace").strip(" *\n"))

    def frame(self, after=0, timeout=10):
        """Wait for a frame newer than the one numbered after, and return (number, JPEG data), or None if none comes
        before the stream ends or the timeout."""
        with self.condition:
            self.condition.wait_for(lambda: self.count > after or self.ended, timeout)
            return (self.count, self.latest) if self.count > after else None

    def error(self):
        """Return why the stream ended: libgphoto2's last error, else gphoto2's own."""
        # gphoto2 prints its last lines as it exits, after the end of its stream
        self.message_reader.join(2)
        messages = [message for message in self.messages if message and message != "Error"]
        # Its notices of the stream starting and ending, with the frames it took, tell nothing of a failure
        failures = [message for message in messages if not message.startswith(MOVIE_NOTICES)]
        generic = [message for message in messages if "Movie capture error" in message]
        return (failures or generic or ["Live view stopped"])[-1]

    def close(self):
        if self.process.poll() is None:
            # Like Ctrl-C, which ends the stream and live view as gphoto2 exits; a second one would cut that short
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for thread in self.threads:
            thread.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

def move_focus(steps, step=2):
    """Move the focus by a signed number of steps without taking a picture."""
    if steps:
        run_gphoto2(["gphoto2", "--set-config", "viewfinder=1", *drive_options(steps, step)], stdout=subprocess.DEVNULL)

def capture(directory, shutterspeed=None, iso=None):
    directory = Path(directory).resolve()
    command = [
        "gphoto2", "--set-config", "syncdatetime=1",
        "--set-config", "imageformat=RAW",
    ]
    if shutterspeed is not None:
        command += ["--set-config", f"shutterspeed={shutterspeed}"]
    if iso is not None:
        command += ["--set-config", f"iso={iso}"]
    command += [
        "--capture-image-and-download",
        "--filename", str(directory / "capture.%C"),
    ]
    run_gphoto2(command)
    files = list(directory.glob("capture.*"))
    if len(files) != 1:
        raise RuntimeError("Expected one downloaded RAW image")
    return files[0]

def read_image(path, bin_raw=True):
    path = Path(path)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        # Live-view frames are already demosaiced 8-bit images, so there is no Bayer mosaic to bin
        rgb = matplotlib.image.imread(path)
        data = rgb.astype(np.float32) if rgb.ndim == 2 else rgb[..., :3].astype(np.float32).mean(axis=2)
        saturated = (rgb >= 250) if rgb.ndim == 2 else (rgb[..., :3] >= 250).any(axis=2)
        return data, saturated, 1
    if path.suffix.lower() in {".fit", ".fits", ".new"}:
        data, header = fits.getdata(path, header=True)
        is_raw = "RAWFILE" in header
        black = header.get("BLACKLVL", 0)
        white = header.get("WHITELEV", np.inf)
    else:
        with rawpy.imread(str(path)) as raw:
            data = raw.raw_image_visible.copy()
            black = np.mean(raw.black_level_per_channel)
            white = raw.white_level
        is_raw = True

    if data.ndim != 2:
        raise ValueError("Expected a 2D RAW or FITS image")
    saturated = data >= white * 0.98
    data = data.astype(np.float32) - black
    scale = 1
    if is_raw and bin_raw:
        h, w = data.shape
        shape = (h // 2, 2, w // 2, 2)
        data = data[:h // 2 * 2, :w // 2 * 2].reshape(shape).mean(axis=(1, 3))
        saturated = saturated[:h // 2 * 2, :w // 2 * 2].reshape(shape).any(axis=(1, 3))
        scale = 2
    return data, saturated, scale

def display_limits(data):
    finite = data[np.isfinite(data)]
    if not finite.size:
        raise ValueError("Image contains no finite pixels")
    low, high = ZScaleInterval().get_limits(finite)
    return low, max(high, low + 1)

def stack_display_limits(data, header=None):
    if header is not None:
        try:
            low, high = float(header["DISPLO"]), float(header["DISPHI"])
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if np.isfinite([low, high]).all() and high > low:
                return low, high

    # Without saved limits, fall back to the full-frame stretch
    finite = data[np.isfinite(data)]
    if not finite.size:
        raise ValueError("Image contains no finite pixels")
    low, high = np.percentile(finite, [5, 99.7])
    return float(low), max(float(high), float(low) + 1e-6)
