import importlib
import unittest
from collections import Counter
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from autopcr.model.enums import eInventoryType
from autopcr.model.error import AbortError, SkipError
from autopcr.module.modules import daily_modules, shop_modules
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


class UndergroundShopTest(unittest.IsolatedAsyncioTestCase):
    piece = (eInventoryType.Equip, 101001)
    future = (eInventoryType.Equip, 101002)
    memory = (eInventoryType.Item, 31001)

    def setUp(self):
        self.config = {'underground_shop_buy_kind': ['每日备装'], 'sync_stock_packs': 1}
        self.parent = NS(id='fake', get_config=self.config.get)
        self.module = shop.underground_shop(self.parent)
        self.stock = Counter()
        self.gold = 11000
        self.page = 0
        self.pages = [[]]
        self.module._sync_demand = Mock(return_value=(Counter(), Counter({self.piece: 10})))
        self.module._get_shop = AsyncMock(side_effect=lambda _: NS(
            item_list=self.pages[self.page], system_id=1, reset_count=self.page, reset_cost=10))

        async def buy(_, slots):
            for item in self.pages[self.page]:
                if item.slot_id in slots:
                    self.stock[item.type, item.item_id] += item.num
                    self.gold -= item.price.currency_num
            return NS(purchase_list=[])

        async def reset(_):
            self.page += 1
            self.gold -= 10

        self.client = NS(data=NS(get_inventory=self.stock.__getitem__, get_shop_gold=lambda _: self.gold,
                                 get_equip_demand_gap=Mock(return_value=Counter()),
                                 get_memory_demand_gap=Mock(return_value=Counter({self.memory: 1}))),
                         shop_buy_item=AsyncMock(side_effect=buy), shop_reset=AsyncMock(side_effect=reset),
                         serialize_reward_summary=AsyncMock(return_value=''))

    def item(self, slot, token, num=1, sold=False):
        return NS(slot_id=slot, type=token[0], item_id=token[1], num=num, sold=sold, price=NS(currency_num=50))

    async def test_old_settings_are_inert_and_ordinary_path_is_unchanged(self):
        for group in (daily_modules, shop_modules):
            self.assertEqual(group.modules.count(shop.underground_shop), 1)
            self.assertNotIn('sync_growth_stock', [m.__name__ for m in group.modules])
        self.config.clear()
        self.config['sync_growth_stock'] = True
        self.assertEqual(self.module.buy_kind(), ['记忆碎片', '装备'])
        self.assertIn('每日备装', self.module.config['underground_shop_buy_kind'].candidates)
        with patch.object(shop.shop_buyer, 'do_task', new_callable=AsyncMock) as ordinary:
            await self.module.do_task(self.client)
            ordinary.assert_awaited_once_with(self.client)
        self.module._sync_demand.assert_not_called()

    async def test_zero_resets_buys_all_needed_packs_on_current_page(self):
        self.pages = [[self.item(i, self.piece, num=3, sold=i == 1) for i in range(6)]]
        await self.module.do_task(self.client)
        self.client.shop_buy_item.assert_awaited_once_with(1, [0, 2, 3, 4])
        self.module._sync_demand.assert_called_once_with(self.client, True)
        self.client.shop_reset.assert_not_awaited()
        self.client.data.get_equip_demand_gap.assert_not_called()
        self.client.data.get_memory_demand_gap.assert_not_called()

    async def test_reset_ceiling_uses_server_count_even_on_rerun(self):
        self.config['underground_shop_reset_count'] = 2
        self.page = 1
        self.pages = [[], [], [self.item(1, self.piece)]]
        await self.module.do_task(self.client)
        self.pages[2][0].sold = True
        with self.assertRaises(SkipError):
            await self.module.do_task(self.client)
        self.client.shop_reset.assert_awaited_once_with(1)
        self.client.shop_buy_item.assert_awaited_once_with(1, [1])

    async def test_mixed_purchase_shares_slots_and_stops_when_filled(self):
        self.config.update(underground_shop_buy_kind=['装备', '记忆碎片', '每日备装'],
                           underground_shop_reset_count=9, underground_shop_buy_equip_consider_unit_fav=True)
        self.client.data.get_equip_demand_gap.return_value = Counter({self.piece: 5, self.future: 1})
        self.pages = [[self.item(1, self.piece, 10), self.item(2, self.piece, 10),
                       self.item(3, self.memory), self.item(4, self.future)]]
        with patch.object(shop, 'db', NS(equip_max_rank=10, is_equip=shop.db.is_equip,
                                         is_unit_memory=shop.db.is_unit_memory)):
            await self.module.do_task(self.client)
        self.client.data.get_equip_demand_gap.assert_called_once_with(like_unit_only=True, start_rank=1)
        self.client.shop_buy_item.assert_awaited_once_with(1, [1, 3, 4])
        self.client.shop_reset.assert_not_awaited()

    async def test_current_before_future_and_reserve_covers_resets(self):
        self.config['underground_shop_reset_count'] = 9
        self.gold = 10055
        self.module._sync_demand.return_value = Counter({self.piece: 1}), Counter({self.piece: 1, self.future: 1})
        self.pages = [[self.item(1, self.future), self.item(2, self.piece)]]
        await self.module.do_task(self.client)
        self.client.shop_buy_item.assert_awaited_once_with(1, [2])
        self.client.shop_reset.assert_not_awaited()

    async def test_next_rank_shares_stock_but_not_current_priority(self):
        module = shop.underground_shop(self.parent)
        module._get_shop = self.module._get_shop
        self.stock[self.piece] = 1
        self.client.data.inventory = self.stock
        self.gold = 10100
        self.pages = [[self.item(1, self.piece), self.item(2, self.piece), self.item(3, self.future)]]
        with patch.object(shop, 'SyncGrowthPlanner') as planner, patch.object(shop, 'next_rank_demand') as future, \
                patch.object(shop.db, 'get_inventory_name_san', side_effect=str):
            planner.return_value._plan_steps.return_value = [NS(latest_consumption=Counter({self.piece: 2, self.future: 1}))]
            future.return_value = Counter({self.piece: 1}), Counter()
            await module.do_task(self.client)
            self.assertFalse(future.call_args.args[2])
        self.client.shop_buy_item.assert_awaited_once_with(1, [1, 3])

    async def test_no_need_or_stuck_reset_does_not_loop(self):
        self.config['underground_shop_reset_count'] = 9
        self.stock[self.piece] = 10
        with self.assertRaises(SkipError):
            await self.module.do_task(self.client)
        self.client.shop_reset.assert_not_awaited()
        self.stock.clear()
        self.client.shop_reset.side_effect = None
        with self.assertRaises(AbortError):
            await self.module.do_task(self.client)
        self.client.shop_reset.assert_awaited_once_with(1)

    async def test_manual_shop_never_predicts(self):
        manual = shop.sync_growth_underground_shop(self.parent)
        manual._get_shop = self.module._get_shop
        with patch.object(shop, 'SyncGrowthPlanner') as planner, patch.object(shop, 'next_rank_demand') as future:
            planner.return_value._plan_steps.return_value = []
            with self.assertRaises(SkipError):
                await manual.do_task(self.client)
            future.assert_not_called()
        self.client.shop_reset.assert_not_awaited()
