def shop_price_tiers(group, bought, quantity, lookup):
    """Yield (quantity, unit price), advancing the lifetime exchange counter."""
    while quantity > 0:
        price = lookup(group, bought)
        if price is None:
            raise ValueError(f'缺少商店价格区间 group={group}, count={bought}')
        count = quantity if price.buy_count_to == -1 else min(quantity, price.buy_count_to - bought)
        if count <= 0 or price.count < 0:
            raise ValueError(f'商店价格区间异常 group={group}, count={bought}')
        yield count, price.count
        bought += count
        quantity -= count


def unique_enhance_mana(rows, start, end):
    """Each row prices the points needed to reach its cumulative total."""
    if end <= start:
        return 0
    cost = covered = 0
    for row in rows:
        points = max(0, min(end, row.total_point) - max(start, row.total_point - row.needed_point))
        cost += points * row.needed_mana
        covered += points
    if covered != end - start:
        raise ValueError('专武强化费用区间不完整')
    return cost
