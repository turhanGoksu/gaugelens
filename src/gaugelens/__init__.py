"""gaugelens: read analog dial gauges from photos.

Every reading comes with an explicit status; the library never returns a
number without one.

    import gaugelens
    reading = gaugelens.read("photo.jpg", min=0, max=10, unit="bar")
    print(reading.status, reading.value, reading.unit)
"""

from importlib.metadata import PackageNotFoundError, version

from gaugelens.reader import DialReader, Reading, read

try:
    __version__ = version("gaugelens")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"

__all__ = ["DialReader", "Reading", "__version__", "read"]
