import unittest
from types import SimpleNamespace as NS

from autopcr.util.ex_equip_match import matches_ex_equip


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.db = NS(unit_talent={101101: 2, 102201: 3}, ex_equipment_restriction_units={7: {101101}})
        self.equip = NS(category=31, talent_id=2, restriction_id=0)

    def test_rainbow_needs_matching_talent(self):
        self.assertTrue(matches_ex_equip(self.db, 101101, 31, self.equip))
        for uid in (102201, 103301):
            self.assertFalse(matches_ex_equip(self.db, uid, 31, self.equip))

    def test_generic_still_checks_category(self):
        self.equip.talent_id = 0
        self.assertTrue(matches_ex_equip(self.db, 103301, 31, self.equip))
        self.assertFalse(matches_ex_equip(self.db, 103301, 32, self.equip))

    def test_restriction_requires_membership_and_talent(self):
        self.equip.restriction_id = 7
        self.assertTrue(matches_ex_equip(self.db, 101101, 31, self.equip))
        self.equip.talent_id = 3
        for uid in self.db.unit_talent:
            self.assertFalse(matches_ex_equip(self.db, uid, 31, self.equip))
        self.equip.restriction_id = 8
        self.assertFalse(matches_ex_equip(self.db, 102201, 31, self.equip))
