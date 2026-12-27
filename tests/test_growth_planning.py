import importlib
import unittest
from collections import Counter
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from autopcr.model.enums import eInventoryType
from autopcr.model.error import AbortError, SkipError
from autopcr.module.modules.daily import heart_history
from autopcr.util.ex_coverage import GoldStock, assign_best

sync = importlib.import_module('autopcr.module.modules.sync_growth')
shop = importlib.import_module('autopcr.module.modules.shop')
smart = importlib.import_module('autopcr.module.modules.smart_unit_enhance')


class CoverageTest(unittest.TestCase):
    def test_shared_serial_and_tied_gold_are_not_double_counted(self):
        choices = {1: ([10, 11], [77]), 2: ([10], [77]), 3: ([10], [77])}
        stock = {11: GoldStock(full=1, r2=1), 10: GoldStock(r1=1)}
        result = assign_best(choices, stock)
        self.assertEqual(result.missing, {10: 1})
        self.assertEqual(result.copies, {10: 1})
        self.assertEqual(len(result.high_slots), 1)

    def test_reassign_high_to_scarce_slot_and_respect_ranks(self):
        choices = {1: ([10], [44]), 2: ([11], [44]), 3: ([10], [])}
        stock = {10: GoldStock(full=1, r2=1, r0=3)}
        self.assertEqual(assign_best(choices, stock).high_slots, {2})
        self.assertFalse(assign_best(choices, stock).missing)
        self.assertEqual(sum(assign_best(choices, stock, full_only=True).missing.values()), 1)
        for r1 in range(4):
            for r0 in range(6):
                counts = GoldStock(r1=r1, r0=r0)
                result = assign_best({k: ([12], []) for k in range(5)}, {12: counts})
                self.assertEqual(result.copies[12], next(q for q in range(16) if counts.capacity(q) >= 5))

    def test_ordinary_threshold_ignores_stronger_clan_only_item(self):
        helpers = importlib.import_module('autopcr.module.modules.exequip_helpers')
        info = NS(category=1, talent_id=0, restriction_id=0)
        database = NS(unit_ex_equipment_slot={1: NS(slot_category_1=1, slot_category_2=0, slot_category_3=0)},
                      ex_equipment_data={i: info for i in (1, 2, 3)}, get_ex_equip_rarity=lambda _: 3,
                      is_clan_ex_equip=lambda token: token[1] == 2)
        calculator = NS(calculate_power_increase_at_level=lambda uid, slot, i, level: level * (1 + (i == 2)))
        client = NS(data=NS(unit={1: NS(promotion_level=1)}))
        with patch.object(helpers, 'db', database):
            report = helpers.ExEquipRecommender(client, calculator).calculate_recommendations()
        self.assertEqual(report['unit_slot_recommendations'][1, 1]['best_equips'], [(1, 5), (3, 5)])

    def test_missing_days_same_day_spend_and_rollover(self):
        history = []
        for day, balance in [(1, 30), (3, 50), (3, 45), (3, 45), (30, 55)]:
            history = heart_history(history, day, balance)
        self.assertEqual(len(history), 3)
        self.assertEqual(sum(row[2] for row in history), 30)
        self.assertEqual(sum(row[3] for row in history), 5)
        rolled = heart_history(history, 31, 55)
        self.assertEqual(sum(row[2] for row in rolled), 10)
        self.assertEqual(sum(row[3] for row in rolled), 5)


class GrowthTest(unittest.IsolatedAsyncioTestCase):
    def test_farmable_exception_only_for_new_units_and_ring_priority(self):
        inputs = [smart.StarExceedUnitInput(i, 4, 10, 50, True, True, exceed_memory_cost=cost)
                  for i, cost in [(1, 40), (2, 120)]]
        normal = smart.plan_star_and_exceed(inputs, {8: 2}, 8, 1)
        self.assertEqual(normal.general_ring_use, 0)
        chosen = smart.plan_star_and_exceed(inputs, {8: 2}, 8, 1, buy_farmable=True)
        self.assertEqual([p.memory_purchase for p in chosen.units], [80, 40])
        self.assertEqual(chosen.units[1].exceed_ring_id, 8)
        self.assertEqual(chosen.general_ring_use, 1)

    async def test_new_unit_empty_or_unowned_never_falls_back_to_all(self):
        module = smart.new_unit_growth(NS(id='fake', legacy_id=None))
        client = NS(data=NS(unit={1: NS()}), get_shop_item_list=AsyncMock())
        for ids in ([], [1, 2]):
            module.get_config = Mock(return_value=ids)
            with patch.object(smart, 'db', NS(unit_to_memory={1: 111})), self.assertRaises(AbortError):
                await module.do_task(client)
        client.get_shop_item_list.assert_not_awaited()

    async def test_new_unit_preview_and_execution_are_scoped(self):
        module = smart.new_unit_growth(NS(id='fake', legacy_id=None))
        client = NS(data=NS(unit={1: NS(unit_rarity=5, exceed_stage=1, unit_level=20), 2: NS()},
                            team_level=10, get_synchro_parameter=lambda: NS(unit_level=10),
                            get_shop_gold=lambda _: 100),
                    get_shop_item_list=AsyncMock(return_value=NS(shop_list=[])))
        config = {'new_unit_ids': [1, 1], 'new_unit_execute': False, 'new_unit_ring_keep': 1}
        module.get_config = config.__getitem__
        module._current_sync_state = lambda: sync.RankStage(5, 3)
        module._star_inputs = Mock(return_value=([smart.StarExceedUnitInput(
            1, 5, 0, 0, False, False, exceeded=True)], {}, 8))
        module._apply_stars = AsyncMock(return_value=set())
        module._reach_state = AsyncMock()
        module._sync_level_and_skills = AsyncMock()
        module._is_unit_synced_to_limits = lambda *_: True
        with patch.object(smart, 'db', NS(unit_to_memory={1: 111}, get_unit_name=str)):
            await module.do_task(client)
            module._apply_stars.assert_not_awaited()
            module._reach_state.assert_not_awaited()
            config['new_unit_execute'] = True
            await module.do_task(client)
        module._star_inputs.assert_called_with([1], {})
        module._reach_state.assert_awaited_once_with(sync.RankStage(5, 3), free_only=True)
        self.assertEqual(module.unit_id, 1)
        self.assertFalse(module.use_raw_ore)

    def test_ore_is_shared_by_grade_and_cannot_be_spent_twice(self):
        planner = sync.SyncGrowthPlanner(NS())
        target = sync.RankStage(4, 3)
        costs = [sync.StepCost(uid, target, Counter({uid: n}), Counter(), 0, 0)
                 for uid, n in [(1, 1), (2, 2), (3, 4)]]
        stock = Counter({8: 2, 9: 5})
        def ore(gaps):
            result = Counter()
            for item, count in gaps.items():
                result[8 if item < 3 else 9] += count
            return result
        with patch.object(sync, 'db', NS(get_raw_ore_of_equip=ore)):
            selected = planner._select_stage_costs(costs, stock, 0)
            self.assertEqual([c.unit_id for c in selected], [1, 3, 2])
            self.assertEqual(planner._unavailable(Counter({1: 1, 2: 2}), stock), {8: 1})
            planner.use_raw_ore = False
            self.assertEqual(planner._unavailable(Counter({1: 1}), stock), {1: 1})
        self.assertEqual(stock[8], 2)

    def test_recipe_snapshot_and_unrelated_stock(self):
        planner = sync.SyncGrowthPlanner(NS())
        stage = sync.RankStage(4, 1)
        snapshot = sync.UnitSnapshot(4, [sync.SlotSnapshot(1, False, 0, 0)])
        sim = planner._effective_snapshot(1, stage, snapshot, stage)
        sim.slots[0].is_slot = True
        self.assertFalse(snapshot.slots[0].is_slot)
        with patch.object(sync, 'db', NS(craft_equip=lambda _: (Counter({1: 4, 2: 2}), 10))):
            demand = planner._latest_demand(Counter({99: 1}))
        groups = planner._candidate_stage_groups([], demand, Counter({2: 100}))
        self.assertEqual([g.shortage_total for g in groups], [4, 0])

    def test_master_data_before_prediction_and_skip_unconfirmed(self):
        ranks = {r: NS(equip_slot_5=r+10, equip_slot_6=r+9) for r in range(1, 4)}
        with patch.object(shop, 'db', NS(equip_data={13: object()})):
            self.assertEqual(shop.next_rank_piece(ranks, 3, 6), (13, True))
            ranks[2].equip_slot_6 = 999999
            self.assertEqual(shop.next_rank_piece(ranks, 3, 6), (None, False))
            ranks[4] = NS(equip_slot_6=80)
            self.assertEqual(shop.next_rank_piece(ranks, 3, 6), (80, False))

    async def test_daily_cap_across_runs_no_reset_and_coin_floor(self):
        token = (eInventoryType.Equip, 10)
        module = shop.sync_growth_stock(NS(id='fake', legacy_id=None))
        module.get_config = {'sync_stock_packs': 1, 'sync_stock_keep': 50}.__getitem__
        cache = {}
        module.find_cache = cache.get
        module.save_cache = cache.__setitem__
        module._get_sync_growth_equip_targets = lambda _: [shop.SyncGrowthEquipGroup((token,), 10)]
        items = [NS(type=token[0], item_id=10, slot_id=i, num=1, sold=0, price=NS(currency_num=cost))
                 for i, cost in enumerate([51, 50, 50])]
        module._get_shop = AsyncMock(return_value=NS(item_list=items, system_id=1, reset_count=0))
        client = NS(data=NS(get_inventory=lambda _: 0, get_shop_gold=Mock(side_effect=[100, 100, 50])),
                    shop_buy_item=AsyncMock(return_value=NS(purchase_list=[])), shop_reset=AsyncMock(),
                    serialize_reward_summary=AsyncMock(return_value=''))
        with patch.object(shop, 'db', NS(get_today_start_time=lambda: datetime(2025, 3, 1),
                                         is_equip=lambda _: True, get_inventory_name_san=str)):
            await module.do_task(client)
            with self.assertRaises(SkipError):
                await module.do_task(client)
        client.shop_buy_item.assert_awaited_once_with(1, [1])
        client.shop_reset.assert_not_awaited()
