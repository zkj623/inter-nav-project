"""Choose a new, lower-slip stroke after discovering that a vertical lift is restricted."""

from .along_both import prefer
from .nav_world import fixed_plan


def adapt(plan, layer):
    candidate, report = prefer(plan, layer)
    if not report["changed"]:
        return plan, report
    if not fixed_plan(candidate, layer):
        report.update(changed=False, reason="new target fails independent map check")
        return plan, report
    return candidate, report
