from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
from astral import Observer
from astral.sun import sun
from pandas import Series

from pvlearn.location import Location
from pvlearn.night import night_mask

LOCAL_TZ = "Europe/Berlin"
LOCATION = Location(latitude=52.52, longitude=13.405, timezone=LOCAL_TZ)


def sun_times(day: date = date(2024, 6, 15)) -> dict[str, datetime]:
    observer = Observer(latitude=LOCATION.latitude, longitude=LOCATION.longitude)
    return sun(observer, day, tzinfo=ZoneInfo(LOCAL_TZ))


def is_night(start: datetime, interval_minutes: int = 60) -> bool:
    return bool(night_mask(Series([start]), LOCATION, interval_minutes)[0])


class TestNightMask:
    def test_an_interval_well_after_sunset_is_night(self):
        assert is_night(sun_times()["sunset"] + timedelta(minutes=30))

    def test_midnight_is_night(self):
        assert is_night(datetime(2024, 6, 15, 0, 0, tzinfo=ZoneInfo(LOCAL_TZ)))

    def test_noon_is_not_night(self):
        assert not is_night(datetime(2024, 6, 15, 12, 0, tzinfo=ZoneInfo(LOCAL_TZ)))

    def test_an_interval_starting_before_sunset_is_twilight(self):
        assert not is_night(sun_times()["sunset"] - timedelta(minutes=20))

    def test_an_interval_ending_after_sunrise_is_twilight(self):
        assert not is_night(sun_times()["sunrise"] - timedelta(minutes=40))

    def test_an_interval_in_the_dark_winter_afternoon_is_night(self):
        winter = sun_times(date(2024, 12, 9))

        assert is_night(winter["sunset"] + timedelta(minutes=30))
        assert not is_night(winter["sunset"] - timedelta(minutes=20))

    def test_the_interval_length_decides_where_the_interval_ends(self):
        start = sun_times()["sunrise"] - timedelta(minutes=30)

        assert is_night(start, interval_minutes=15)
        assert not is_night(start, interval_minutes=60)

    def test_a_quarter_hour_after_sunset_is_night(self):
        sunset = sun_times()["sunset"]

        assert is_night(sunset + timedelta(minutes=5), interval_minutes=15)
        assert not is_night(sunset - timedelta(minutes=10), interval_minutes=15)

    def test_returns_one_boolean_per_row(self):
        start = datetime(2024, 6, 15, 0, 0, tzinfo=ZoneInfo(LOCAL_TZ))
        times = Series([start + timedelta(hours=hour) for hour in range(24)])

        mask = night_mask(times, LOCATION, 60)

        assert mask.dtype == np.bool_
        assert len(mask) == 24
        assert mask[0] and not mask[12]
