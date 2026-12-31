"""What a repair costs a release: data given up, a later date, or a narrower use."""
from __future__ import annotations

from ...interpreter import days_between
from ...search import Evaluator


class AuditCost(Evaluator):

    def breakdown(self, delta: dict, moves: int, assumptions: int) -> tuple[dict[str, float], bool]:
        cost, gave_up = super().breakdown(delta, moves, assumptions)
        cost |= dict.fromkeys(("data given up", "delay", "narrower use"), 0.0)
        for key, old in delta["before"]["edges"].items():
            if old is not None and delta["after"]["edges"][key] is None and key.split("|")[1] == "trained_on":
                cost["data given up"] += self.w["data_given_up"]
                gave_up = True
        for n, old in delta["before"]["nodes"].items():
            new = delta["after"]["nodes"][n]
            if old is None or new is None or old["type"] != "Release":
                continue
            a, b = old["fields"], new["fields"]
            if (late := days_between(a["goes_out"], b["goes_out"])) > 0:
                cost["delay"] += self.w["delay_week"] * late / 7
                gave_up = True
            if new["retired"] and not old["retired"] or a["commercial"] and not b["commercial"]:
                cost["narrower use"] += self.w["less_commercial"]
                gave_up = True
        return {k: round(v, 4) for k, v in cost.items()}, gave_up
