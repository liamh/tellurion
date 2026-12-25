#!/usr/bin/env python3
"""Record Orion's Artemis II trajectory from JPL Horizons as a CCSDS OEM file.

The Multibody tutorial reads this recording, so it runs offline, in CI and
in Colab. Run it again only to refresh the recording, which needs network
access and the ``horizons`` extra:

    python tools/record_orion.py docs/source/tutorials/data/artemis2_orion.oem

It writes Horizons' geometric states of target -1024 (Artemis II Orion),
Earth-centred with ICRF axes (tagged GCRF by `tellurion.horizons`), every
10 minutes in TDB over the whole published span.
"""

import sys
from datetime import datetime, timezone

import astropy.units as u

import tellurion as tell

TARGET = "-1024"
START = "2026-04-02T02:00:00"  # TDB; Horizons has no states before 01:58:32
STOP = "2026-04-10T23:50:00"  # and none after 23:54:22
STEP = "10m"


def main(path):
    states = tell.horizons(TARGET, "@399", START, STOP, STEP)
    times = states.time.tdb
    times.precision = 3
    position = states.position_vector.to_value(u.km)
    velocity = states.velocity_vector.to_value(u.km / u.s)
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    lines = [
        "CCSDS_OEM_VERS = 2.0",
        f"COMMENT JPL Horizons target {TARGET} (Artemis II Orion), center @399,",
        "COMMENT geometric states with the Earth reference plane (ICRF axes),",
        f"COMMENT every {STEP}; recorded by tools/record_orion.py",
        f"CREATION_DATE = {created}",
        "ORIGINATOR = TELLURION",
        "",
        "META_START",
        "OBJECT_NAME = ARTEMIS II ORION",
        f"OBJECT_ID = HORIZONS {TARGET}",
        "CENTER_NAME = EARTH",
        "REF_FRAME = GCRF",
        "TIME_SYSTEM = TDB",
        f"START_TIME = {times[0].isot}",
        f"STOP_TIME = {times[-1].isot}",
        "META_STOP",
        "",
    ]
    for time, r, v in zip(times.isot, position, velocity, strict=True):
        lines.append(
            f"{time} {r[0]:.6f} {r[1]:.6f} {r[2]:.6f} {v[0]:.9f} {v[1]:.9f} {v[2]:.9f}"
        )
    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"wrote {len(times)} states, {times[0].isot} to {times[-1].isot}, to {path}")


if __name__ == "__main__":
    main(sys.argv[1])
