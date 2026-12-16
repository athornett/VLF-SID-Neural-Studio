# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""RadioScope compatibility package standing in for GNU Radio (no GNU Radio needed)."""
RADIOSCOPE_STANDALONE = True
from . import gr  # noqa: F401
