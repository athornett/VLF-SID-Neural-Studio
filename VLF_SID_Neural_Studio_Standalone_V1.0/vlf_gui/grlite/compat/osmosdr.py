# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Stand-in for the osmosdr module: only device discovery (osmosdr.device.find)
is used by the embedded IF Average SDR chooser."""


class _Dev(object):
    def __init__(self, s):
        self._s = s

    def to_string(self):
        return self._s

    def __str__(self):
        return self._s


class device(object):
    @staticmethod
    def find(*a, **k):
        from grlite import sdr
        return [_Dev(s) for s in sdr.find_devices_osmo()]


class time_spec_t(object):
    def __init__(self, *a):
        pass

    @staticmethod
    def get_system_time():
        return time_spec_t()
