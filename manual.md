# Astro manual

```
astro <command> [options]
astro <command> --help
```

Commands, in the order of a session:

| Command | Purpose |
|---|---|
| [`config`](#config) | Create or update the configuration |
| [`download`](#download) | Download plate-solving indexes and catalog data |
| [`weather`](#weather) | Hourly weather forecast for the night |
| [`visible`](#visible) | Solar System bodies above the horizon |
| [`focus`](#focus) | Measure and adjust focus from stars |
| [`center`](#center) | Point the camera at a target |
| [`capture`](#capture) | Capture light, dark, or flat frames |
| [`convert`](#convert) | Convert CR2 files to FITS |
| [`stack`](#stack) | Align and stack FITS images |
| [`locate`](#locate) | Mark a Solar System body in full-frame images |
| [`crop`](#crop) | Crop a Solar System body from images |
| [`chart`](#chart) | Star chart locating plate-solved images |
| [`server`](#server) | Web app to run the camera from a browser |

## Configuration

Settings are read from `~/.config/astro/config.toml` (or
`$XDG_CONFIG_HOME/astro/config.toml`). Command-line options override them.

Top-level keys apply to every command:

| Key | Meaning |
|---|---|
| `latitude`, `longitude` | Observer position in degrees |
| `elevation` | Observer elevation in meters |
| `timezone` | Timezone of the camera clock, e.g. `"Europe/Paris"` (default: the system timezone) |
| `camera` | `"Canon EOS 20D"` or `"Canon EOS 600D"` |

A table named after a command holds that command's settings:

| Table | Keys |
|---|---|
| `[capture]` | `frames`, `iso`, `aperture`, `shutterspeed`, `target` |
| `[capture.light]`, `[capture.dark]`, `[capture.flat]` | The same keys, for one kind of frame |
| `[focus]` | `shutterspeed`, `iso` |
| `[center]` | `shutterspeed`, `iso` |
| `[stack]` | `deband`, `min_coverage`: defaults, in percent, for `--deband` and `--min-coverage`, and for the server's calibrated stack |
| `[server]` | `host`, `port` |
| `[solve]` | `scale_low`, `scale_high`: image width range in degrees for plate solving, used only for images that do not record their focal length and pixel size (default: 3 to 50) |

## Common options

Commands that need the observer position take `--latitude`, `--longitude`
(degrees) and `--elevation` (meters). They are required unless set in the
configuration.

Commands that open a window take `--plot` to open one for saved images,
`--no-plot` to print results only, and `--save-preview FILE` to save the
annotated image as a PNG without a window.

Images can be Canon RAW (CR2) or FITS files, including stacks, unless noted.

---

## config

```
astro config [--latitude DEG] [--longitude DEG] [--elevation M] [--timezone ZONE]
             [--frames N] [--iso ISO] [--aperture F] [--shutterspeed SPEED]
             [--scale-low DEG] [--scale-high DEG]
```

Sets the given keys in the configuration file, creating it if needed, and
prints the file when no option is given. Values are checked before writing.

`--latitude`, `--longitude`, `--elevation`, `--timezone`
: Top-level keys.

`--frames`, `--iso`, `--aperture`, `--shutterspeed`
: Keys of `[capture]`.

`--scale-low`, `--scale-high`
: Keys of `[solve]`.

Other keys are set by editing the file.

## download

```
astro download
```

Downloads the astrometry.net index files used for plate solving, the star chart
data, and the star and deep-sky object catalogs into
`~/.local/share/astro`. Run it once after installing.

## weather

```
astro weather [--time TIME] [--update] [--model MODEL]
```

Prints an hourly forecast of cloud cover by layer, wind, temperature, dew point
and rain from Open-Meteo.

`--time TIME`
: Local time in ISO format or words like `"tomorrow night"` (default: now).

`--update`
: Download a fresh forecast even if one less than 15 minutes old is cached.

`--model MODEL`
: Open-Meteo weather model (default: `meteofrance_seamless`).

## visible

```
astro visible [--time TIME] [--limit MAG] [--min-altitude DEG] [--update]
```

Lists planets and asteroids above the horizon, brightest first, with the Sun
and Moon altitude and the Moon phase.

`--time TIME`
: Local time in ISO format or words like `"tonight"` (default: now).

`--limit MAG`
: Faintest magnitude to list (default: 10).

`--min-altitude DEG`
: Lowest altitude in degrees (default: 10).

`--update`
: Download fresh orbital elements from JPL.

## focus

```
astro focus [options] [FILE ...]
```

Measures the half-flux radius (HFR) of stars; a smaller HFR means sharper
focus. Without files, it captures repeatedly so you can adjust the focus
between frames, showing the latest and best HFR and a chart of past readings.

`FILE ...`
: Measure saved images instead of capturing.

`--live`
: Measure zoomed live-view frames instead of RAW captures. Much faster, and
  does not trigger autofocus. Needs a camera with live view.

`--auto`
: Drive the lens through a range of focus positions in live view, fit the
  HFR curve, and leave the lens at its sharpest position. Needs a camera with
  live view and the lens switch on AF. On an EOS 600D, it also sets C.Fn IV-1
  to "AE lock/AF" if needed, so the shutter button no longer autofocuses and
  later captures keep the focus; autofocus by hand then uses the rear ✱ button.

`--zoom {1,5,10}`
: Live-view zoom for `--live` and `--auto` (default: 5).

`--step {1,2,3}`
: Size of each lens step for `--auto`, from smallest to largest (default: 2).

`--span N`
: Steps scanned on each side of the starting position for `--auto`
  (default: 8). Increase it if the rough focus is far off.

`--samples N`
: Live-view frames measured at each step for `--auto` (default: 3). More
  frames give a steadier curve when few stars are visible.

`--shutterspeed SPEED`
: Shutter speed for RAW captures (default: `1/4`).

`--iso ISO`
: ISO for captures; with live view, it sets how bright the preview is.

`--frames N`
: Number of captures; 0 repeats until stopped (default: 0).

`--interval SECONDS`
: Pause between captures (default: 1).

`--radius PIXELS`
: Measuring aperture radius (default: 12, larger for cameras with smaller
  pixels). Increase it if stars are reported as out of range.

Configuration: `[focus]`, `camera`.

## center

```
astro center (--query NAME | --ra DEG --dec DEG) [options] [FILE]
```

Captures an image, plate-solves it, and prints how far to pan and tilt the
camera to bring the target to the center of the frame. It also warns when the
target is too large for the frame.

`FILE`
: Use a saved image instead of capturing.

`--query NAME`
: Star, deep-sky object, or Solar System body, by name or designation
  (e.g. `vesta`, `M31`, `Betelgeuse`).

`--ra DEG`, `--dec DEG`
: Fixed ICRS coordinates in degrees, instead of `--query`.

`--loop`
: Keep capturing and solving until stopped, to follow the camera as you
  move it.

`--shutterspeed SPEED`, `--iso ISO`
: Capture settings (default: the camera's current settings).

Configuration: `[center]`, `[solve]`, `camera`, `timezone`.

## capture

```
astro capture [light|dark|flat] [--frames N] [--iso ISO] [--aperture F] [--shutterspeed SPEED] [--target ram|card]
```

Captures a sequence of RAW frames into a new `YYYYMMDD-HHMM-<kind>` directory.

With the `ram` target, each frame is taken into the camera's memory and
downloaded before the next one. Ctrl-C stops the series once the current frame
is saved; pressing it again aborts the frame, after which the camera may need
to be reconnected.

With the `card` target, the whole series is taken onto the camera card, then
downloaded and deleted from the camera once every frame is downloaded. The
card must be empty before starting.

`light|dark|flat`
: Kind of frames (default: `light`).

`--frames N`
: Number of frames (default: 20).

`--iso ISO`, `--aperture F`, `--shutterspeed SPEED`
: Camera settings, as the camera names them (defaults: `800`, `4.0`, `5`, or
  `50` for flats). Pass `help` to list the camera's choices.

`--target ram|card`
: Where frames are taken: the camera's memory, downloading each one as it is
  taken, or its card, downloading the series at the end (default: `ram` for
  the Canon EOS 600D, `card`
  otherwise).

Configuration: `[capture]`, `[capture.light]`, `[capture.dark]`,
`[capture.flat]`.

## convert

```
astro convert FILE ...
```

Converts Canon CR2 files to FITS files next to them, keeping the raw Bayer
data and recording the exposure time, camera and lens settings, and the sensor
temperature when the camera records it.

Configuration: `timezone`.

## stack

```
astro stack [options] DIRECTORY
```

Aligns and stacks the FITS files in a directory into
`<prefix>-stack.fit` and `<prefix>-stack.png`, with a coverage map in
`<prefix>-coverage.png`.

`--dark FILE ...`
: Dark frames to subtract. Darks taken more than 5 °C warmer or colder than
  the lights produce a warning.

`--flat FILE ...`
: Flat frames to divide by. They must come through the same camera, lens,
  focal length and aperture as the lights, at any ISO.

`--method {mean,median}`
: Combination method (default: sigma-clipped mean).

`--sigma N`
: Clipping threshold for mean stacking (default: 3).

`--no-normalize`
: Do not equalize the sky background between frames.

`--min-coverage PERCENT`
: Crop to the area covered by this percentage of the frames; 0 keeps the full
  field (default: 0, or `min_coverage` in `[stack]`).

`--deband PERCENT`
: Percentage of the measured horizontal banding to remove, where 0 turns it
  off (default: 100, or `deband` in `[stack]`). The stack's header records it,
  and the crop, as fractions (`DEBAND`, `MINCOV`).

`--rgb`
: Keep color; output files get an `-rgb` prefix.

`--bayer-pattern {RGGB,BGGR,GRBG,GBRG}`
: Bayer layout for older FITS files, with `--rgb`.

`--output-prefix NAME`
: Output basename (default: the directory name).

`--realign`
: Match the stars of every frame again, instead of reusing the alignment
  saved by the server's live stack.

Configuration: `[stack]`.

## locate

```
astro locate --query NAME FILE ...
```

Plate-solves each image and saves a full-frame PNG marking the Solar System
body, as `<image>-locate-<name>.png`.

`--query NAME`
: Solar System body name or designation.

Configuration: `[solve]`, `timezone`.

## crop

```
astro crop --query NAME [--radius PIXELS] FILE ...
```

Plate-solves each image and saves a crop around the Solar System body, labeled
with its name and the time, as `<image>-crop-<name>.png`.

`--query NAME`
: Solar System body name or designation.

`--radius PIXELS`
: Crop radius (default: 100).

Configuration: `[solve]`, `timezone`.

## chart

```
astro chart [--query NAME] [--overlay] [--fov DEG] [--magnitude MAG] [--output FILE] FILE ...
```

Draws a star chart with the outline of each plate-solved image, optionally
marking a target at each image time.

`--query NAME`
: Star, deep-sky object, or Solar System body to mark. A Solar System body
  needs the observer position.

`--fov DEG`
: Chart width in degrees (default: fit the images, at least 30).

`--magnitude MAG`
: Faintest stars to draw, up to 6 (default: 6).

`--overlay`
: Draw the images themselves on the chart, and the horizon and the Moon at the
  middle of the session when the observer position is known. Use a wide
  `--fov` to see where light in the images comes from.

`--output FILE`
: PNG path (default: next to a single image, or
  `<kind>-chart-NNNN.png` in the current directory).

Configuration: `[solve]`, `timezone`.

## server

```
astro server [--host ADDRESS] [--port PORT] [--debug] [--latitude DEG --longitude DEG --elevation M]
```

Serves a web app for running the camera from a phone or laptop on the same
network, and prints the address to open. The app runs one camera task at a
time and shows what is running, the camera model, its battery level, the
computer's CPU, memory and disk use in percent, and its ACPI temperature. The Night button turns the page red to keep your eyes dark
adapted.

The Weather tab shows the hourly forecast for the night like `weather`, with
each hour colored green when clear, yellow with haze, rain, gusts or a risk of
dew, and red when cloudy, with the status shown on hover. Download again skips the 15 minute cache.

The Visible tab lists the planets, asteroids and comets above the horizon like
`visible`, brightest first, with the Sun and Moon altitude and the Moon phase.
Update orbits downloads fresh orbital elements from JPL.

Both tabs take a time in the same words as the commands, such as
`tomorrow night` or `23:00`, and need the observer position.

The Focus tab measures the HFR of stars over and over, from live view or
from RAW captures, like `focus` and `focus --live`. Live view stays on while
it measures, each time on the latest frame the camera streams. The Near and
Far buttons move the lens by one step of each size between frames, pausing
live view for the move, and Autofocus scans
the focus like `focus --auto`. Live view, the lens buttons, and Autofocus
need a camera with live view.

The Center tab captures and plate-solves a frame like `center`, then shows how
far to pan and tilt the camera, with the target marked on the frame. With
Repeat, it keeps capturing so you can follow the camera as you move it. It
needs the observer position.

The Capture tab captures a series of light, dark or flat frames like
`capture`, into the same directories. Each frame shows the camera's own preview
as soon as it is downloaded. It is then converted to FITS, listed with its HFR,
star count and sky level, and shown with a stretch that brings out faint stars
while it is still the latest frame; the terminal shows how long each step took.
Stop ends the series once the current frame is saved; a series taken onto the
card cannot be stopped.

When the computer is slower than the camera, frames wait their turn. Starting a
capture, centering or focusing after a series has ended leaves its waiting
frames unprocessed, so the new job does not wait behind them: the series keeps
its live stack as far as it got, its RAW files are converted when it is
stacked, and a dark or flat series makes its master when first used.

In the Focus, Center and Capture tabs, the ISO, aperture and shutter speed
are chosen from the camera's own list, read again when the Capture tab opens,
so the aperture choices follow the lens. A configured value can be a label or
a position in that list, as gphoto2 takes it, and is shown by its label.
Without a camera, only the configured values are offered. Focus and Center
also offer Camera, which leaves the camera's current setting.

The Stack tab shows the light frames of the series stacked as they arrive,
aligned to the first frame, without calibration. Frames that cannot be aligned
are left out. The stack is saved in the series directory as
`<directory>-live-stack.fit` and `.png` every minute and at the end of the
series.

Below it, Stack makes the full stack of a light series, like `stack`, with
darks and flats, debanding, an edge crop to what a share of the frames covers
like `--min-coverage`, and color if chosen. RAW files without a FITS
frame, as `capture` leaves them, are converted first. It runs while the camera
keeps working, and its series and settings cannot be changed until it ends.
The chosen light series shows its stack, if it has one.

Darks and flats come from the library by default, or from a chosen series, or
none. A dark or flat series keeps its master, `dark.fit` or `flat.fit`,
beside its frames: combined once the series ends in the Capture tab, or for a
series taken with `capture`, the first time it is chosen, and again when
frames are added. The library then picks, among the series with a master:

- the darks taken with the same camera, ISO and shutter speed, closest in
  sensor temperature to the lights, then the newest;
- the newest flats taken with the same camera, lens, focal length and aperture.

Each of those must be recorded in both: a manual lens records no model, focal
length or aperture, so the library picks no flats for it; choose its flat
series instead. When none suits the lights, the stack is made without them,
and says so.

The Library tab lists every series of the library, newest first, by night,
with its frames and what it holds, and can show only lights, darks or flats.
A chosen series shows its stack, or its live stack, or for a dark or flat
series its master, and its frames, each shown once clicked. Under the stack,
a line tells what calibrated it: the series its darks and flats came from, or
how many frames when they were given to `stack`, and its debanding. Delete removes the
series directory, with its frames and everything made from them, after asking;
not while it is being captured, or while a stack or chart is being made.

The pencil beside it sets the camera, scope, focal length and aperture of a
series, which a camera does not record through a telescope or a lens without
contacts, and the library needs to pick flats. Each is required, so an edit
never takes one out. It can set them for the other lights and flats of the
same night, taken with that camera, at once.

A light series also shows its chart, drawn from its latest stack, gray or
color, which is the one shown: the outline of its field on a star chart
like `chart`, with the horizon, the Moon, and the planets and asteroids
brighter than magnitude 10 at the time it was taken, saved as
`<series>-chart.png`. Asteroids come from the orbital elements `visible`
downloads from JPL. The chart is drawn when the series is first
shown, and again once a newer stack is made, by plate-solving the stack or else
the middle frame. The solution is kept beside the image, as `.new`, so it is
only solved once. Locate then tells whether a star, deep-sky object or Solar
System body is in the image, at the time of the series, and shows the image
with it circled in place of the stack, or how far it is from the image. An
empty search shows the stack again.

The library is `library.toml` in the directory the server runs in, with a
section per series directory describing its frames from their EXIF data:

```toml
[20261127-2350-dark]
camera = "Canon EOS 600D"
scope = "Tamron 28-75mm f/4"
focal = 28
shutter = "1/500"
aperture = 5
iso = 800
temperature = 18
updated = 2026-11-28T00:42:10.512301+01:00
```

The server adds a section when a series ends, and for any series directory
that lacks one, such as those taken with `capture`. `updated` is when the
series directory last changed as it was described. A series whose directory
changes afterwards, as frames are added, removed or converted, is described
again: its temperature is updated, and its frames only fill in the settings its
section lacks, so a setting written by hand, or with the pencil, stays. The temperature is the
median sensor temperature of the frames, when the camera records it.

`--host ADDRESS`
: Address to listen on (default: `0.0.0.0`, every network interface).

`--port PORT`
: Port to listen on (default: 8000).

`--debug`
: Also show the server's log in the page, below the tabs. It is always printed
  in the terminal.

Configuration: `[server]`, `[focus]`, `[center]`, `[capture]`, `[stack]`,
`[solve]`, `camera`, `timezone`, `latitude`, `longitude`, `elevation`.

## Files

| Path | Contents |
|---|---|
| `~/.config/astro/config.toml` | Configuration |
| `~/.local/share/astro` | Indexes and catalogs from `download` |
| `~/.cache/astro` | Cached forecasts, ephemerides, and previews of the Library and Stack images |
| `<image>.new` | Saved plate solution of an image, reused by later commands |
| `library.toml` | Library of the series in the server's directory |
| `<directory>/dark.fit`, `<directory>/flat.fit` | Master dark or flat of a series, used by the server's Stack tab |
| `<directory>/<directory>-chart.png` | Field of a light series on a star chart, from the server's Library tab |
| `<directory>/alignment.json` | Frame alignment saved by the server's live stack, reused by `stack` |
