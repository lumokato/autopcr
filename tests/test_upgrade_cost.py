import unittest
from types import SimpleNamespace as Row

from autopcr.util.upgrade_cost import shop_price_tiers, unique_enhance_mana


class UpgradeCostTest(unittest.TestCase):
    def test_shop_crosses_multiple_tiers(self):
        def lookup(group, bought):
            self.assertEqual(group, 7)
            return next(Row(buy_count_to=end, count=price)
                        for end, price in [(20, 1), (40, 2), (-1, 3)] if end == -1 or bought < end)

        tiers = list(shop_price_tiers(7, 18, 25, lookup))
        self.assertEqual(tiers, [(2, 1), (20, 2), (3, 3)])
        self.assertEqual(sum(n * price for n, price in tiers), 51)

    def test_invalid_price_does_not_loop(self):
        with self.assertRaises(ValueError):
            list(shop_price_tiers(7, 20, 5, lambda *_: Row(buy_count_to=20, count=1)))

    def test_unique_one_partial_and_cross_level(self):
        rows = [Row(total_point=10, needed_point=10, needed_mana=500),
                Row(total_point=1990, needed_point=120, needed_mana=500),
                Row(total_point=2065, needed_point=75, needed_mana=600)]
        self.assertEqual(unique_enhance_mana(rows, 0, 10), 5000)
        self.assertEqual(unique_enhance_mana(rows, 1980, 2000), 11000)
        self.assertEqual(unique_enhance_mana(rows, 1990, 2065), 45000)
        self.assertEqual(unique_enhance_mana(rows, 2000, 2000), 0)
        with self.assertRaises(ValueError):
            unique_enhance_mana(rows, 10, 1990)

    def test_unique_two(self):
        rows = [Row(total_point=50, needed_point=50, needed_mana=200000),
                Row(total_point=60, needed_point=10, needed_mana=500000)]
        self.assertEqual(unique_enhance_mana(rows, 0, 50), 10000000)
        self.assertEqual(unique_enhance_mana(rows, 50, 60), 5000000)
