from datetime import timedelta

from astral import Observer
from astral.sun import elevation
from numpy import array, bool_
from numpy.typing import NDArray
from pandas import Series

from pvlearn.location import Location


def night_mask(
    times: Series, location: Location, interval_minutes: int
) -> NDArray[bool_]:
    """Mark the intervals in which the sun stays below the horizon throughout.

    Each timestamp labels the start of an interval of `interval_minutes`. The
    sun's elevation is checked at the start, the centre and the end of it; an
    interval counts as night only if all three are below the horizon, so
    twilight intervals at either edge of the day are not marked. See ADR 0005.
    """
    observer = Observer(latitude=location.latitude, longitude=location.longitude)
    half_interval = timedelta(minutes=interval_minutes / 2)
    offsets = (timedelta(0), half_interval, 2 * half_interval)

    return array(
        [
            all(elevation(observer, start + offset) < 0 for offset in offsets)
            for start in times
        ],
        dtype=bool_,
    )
