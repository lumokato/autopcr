"""Simultaneous normal-frame coverage. Never count an equipped item twice."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import networkx as nx


@dataclass(frozen=True)
class GoldStock:
    full: int = 0
    r2: int = 0  # includes full
    r1: int = 0
    r0: int = 0

    def capacity(self, extra=0):
        loose = self.r0 + extra
        pairs = min(self.r1, loose)
        return self.r2 + pairs + (loose - pairs) // 3


@dataclass
class Coverage:
    missing: Counter  # one optimal completion, not independent deficits per tied choice
    copies: Counter
    high_slots: set


def assign_best(choices, stock, *, full_only=False):
    """Maximize covered slots, then minimize new R0 copies (R1 needs one R0).

    choices maps a slot to (tied best ordinary gold IDs, qualifying pink/rainbow
    serials). Group identical options so the graph scales with distinct choices.
    """
    groups = defaultdict(list)
    for slot, (gold, high) in choices.items():
        groups[tuple(sorted(set(gold))), tuple(sorted(set(high)))].append(slot)
    graph = nx.DiGraph()
    penalty = 3 * len(choices) + 1
    for group, ((gold, high), slots) in enumerate(groups.items()):
        graph.add_edge('source', group, capacity=len(slots))
        for serial in high:
            node = ('high', serial)
            graph.add_edge(group, node, capacity=1)
            graph.add_edge(node, 'sink', capacity=1)
        for item in gold:
            counts = stock.get(item, GoldStock())
            capacity = counts.full if full_only else counts.capacity()
            # Each extra R2 costs first the missing material for a partial set,
            # then three more R0. Keep those marginal costs in separate arcs.
            tiers = [(0, capacity)]
            if not full_only:
                left = counts.r0 - counts.r1
                if left < 0:
                    tiers.append((1, -left))
                elif left % 3:
                    tiers.append((3 - left % 3, 1))
            tiers.append((3, len(choices)))
            for cost, limit in tiers:
                if limit:
                    node = ('gold', item, cost)
                    graph.add_edge(group, node, capacity=len(slots))
                    graph.add_edge(node, 'sink', capacity=limit, weight=penalty + cost if cost else 0)
        if not gold:
            graph.add_edge(group, ('unknown', 0, 0), capacity=len(slots))
            graph.add_edge(('unknown', 0, 0), 'sink', capacity=len(choices), weight=penalty + 4)
    result = Coverage(Counter(), Counter(), set())
    if not choices:
        return result
    flow = nx.max_flow_min_cost(graph, 'source', 'sink')
    for group, slots in enumerate(groups.values()):
        count = 0
        for node, amount in flow[group].items():
            if not amount:
                continue
            if node[0] == 'high':
                count += amount
            elif node[2] or node[0] == 'unknown':
                result.missing[node[1]] += amount
                result.copies[node[1]] += amount * node[2]
        result.high_slots.update(slots[:count])
    return result
