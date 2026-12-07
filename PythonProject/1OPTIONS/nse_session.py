"""The F&O session clock in one place, for the modules and tools that do not load the server's settings themselves.

Index options trade 09:15 to the close set by NSE_SESSION_END_MIN (minutes after midnight IST: 945 = 15:45 from
7 Dec 2026, 940 = 15:40 from 3 Aug 2026 under CAS, 930 before that). F&O cash stocks leave continuous trade for the
closing auction (CAS) at CAS_MIN: 15:30 from 7 Dec 2026 (auction 15:30-15:40), 15:15 from 3 Aug to 4 Dec 2026, none before. Filters that keep a session's rows use END_MIN: on days that closed earlier there is
simply nothing after their close, so the latest close is the safe bound.
"""
import os

OPEN_MIN = 9 * 60 + 15
END_MIN = int(os.environ.get("NSE_SESSION_END_MIN") or 15 * 60 + 45)
def cas_for(end_min: int):
    """Start of the cash closing auction for a session closing at end_min (None before CAS)."""
    return 15 * 60 + 30 if end_min >= 15 * 60 + 45 else 15 * 60 + 15 if end_min >= 15 * 60 + 40 else None


CAS_MIN = cas_for(END_MIN)
LEN_MIN = END_MIN - OPEN_MIN


def in_session(mins: int) -> bool:
    """True for a minute after midnight IST inside the derivatives trading day."""
    return OPEN_MIN <= mins < END_MIN
