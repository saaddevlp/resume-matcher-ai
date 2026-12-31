from collections import defaultdict


def evaluate_fairness(records, threshold=0.80):
    """
    Evaluate selection-rate parity using the four-fifths rule.

    Each record must contain:
      - group: demographic or audit group label
      - selected: whether the candidate was selected (bool or 0/1)

    Returns the selection rate for each group, the impact ratio,
    and whether the ratio meets the supplied threshold.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1")

    groups = defaultdict(list)

    for record in records:
        if "group" not in record or "selected" not in record:
            raise ValueError("Each record must contain group and selected")

        group = record["group"]
        selected = record["selected"]

        if not isinstance(group, str) or not group.strip():
            raise ValueError("group must be a non-empty string")

        if type(selected) not in (bool, int) or selected not in (0, 1, False, True):
            raise ValueError("selected must be a boolean or 0/1")

        groups[group].append(int(selected))

    if len(groups) < 2:
        raise ValueError("At least two groups are required")

    rates = {
        group: sum(values) / len(values)
        for group, values in groups.items()
    }

    highest_rate = max(rates.values())

    if highest_rate == 0:
        impact_ratio = 1.0
    else:
        impact_ratio = min(rates.values()) / highest_rate

    return {
        "selection_rates": rates,
        "impact_ratio": impact_ratio,
        "threshold": threshold,
        "passes_four_fifths": impact_ratio >= threshold,
    }
