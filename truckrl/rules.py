"""Driving-time regulations, enforced as action masks (survey Change 2).

Simplifications (documented in README):
  * US: 11 h driving / 14 h window / 10 h rest / 30-min break after 8 h of driving.
    Any non-driving period >= 30 min counts as the break (2020 rule). No
    sleeper-berth split, no 60/70-hour weekly limit (trips are < 1 week).
  * EU: 9 h driving (10 h twice a week) / 13 h window / 11 h rest (9 h up to 3
    times) / 45-min break after 4.5 h, which must be a real break (work does not
    count). No 15+30 split break, no weekly rest.
  * "none": no legal limits (phase 1). A rest >= 8 h still resets the clocks so
    they remain meaningful as features.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleSet:
    name: str
    max_drive: float | None          # driving between qualifying rests
    window: float | None             # wall-clock hours after a qualifying rest in which driving is allowed
    min_rest: float                  # qualifying rest
    break_after: float | None        # driving hours before a break is mandatory
    break_len: float                 # length of a break
    break_counts_work: bool = True   # does non-driving work count toward the break?
    reduced_rest: float | None = None
    reduced_rest_uses: int = 0
    extended_drive: float | None = None
    extended_drive_uses: int = 0


US = RuleSet("us", max_drive=11.0, window=14.0, min_rest=10.0, break_after=8.0, break_len=0.5,
             break_counts_work=True)
EU = RuleSet("eu", max_drive=9.0, window=13.0, min_rest=11.0, break_after=4.5, break_len=0.75,
             break_counts_work=False, reduced_rest=9.0, reduced_rest_uses=3,
             extended_drive=10.0, extended_drive_uses=2)
NONE = RuleSet("none", max_drive=None, window=None, min_rest=8.0, break_after=None, break_len=0.5)

RULESETS = {"us": US, "eu": EU, "none": NONE}
