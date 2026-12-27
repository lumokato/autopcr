import importlib
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

from autopcr.model.enums import eInventoryType
from autopcr.module.modules.smart_unit_enhance import (
    StarExceedUnitInput, plan_star_and_exceed, smart_unit_enhance,
)
from autopcr.module.modules.sync_growth import RankStage, sync_growth
from autopcr.module.modules.shop import SyncGrowthEquipGroup, sync_growth_underground_shop

smart = importlib.import_module('autopcr.module.modules.smart_unit_enhance')
shop = importlib.import_module('autopcr.module.modules.shop')


def controller(cls, **data):
    obj = object.__new__(cls)
    obj.client = NS(data=NS(**data))
    obj.log = []
    obj.is_warn = False
    return obj


class UpgradeExecutionTest(unittest.IsolatedAsyncioTestCase):
    def test_combined_purchase_and_ring_reserve(self):
        sources = [StarExceedUnitInput(1, 4, 10, 50, False, True, exceed_memory_cost=40),
                   StarExceedUnitInput(2, 4, 10, 50, True, True, exceed_memory_cost=40),
                   StarExceedUnitInput(3, 5, 120, 0, False, True, exceed_memory_cost=120)]
        plan = plan_star_and_exceed(sources, {7: 2}, 7, 1)
        self.assertEqual(plan.general_ring_use, 1)
        self.assertEqual([p.memory_purchase for p in plan.units], [80, 0, 0])
        self.assertEqual(plan.units[2].exceed_ring_id, 7)
        self.assertEqual(plan.units[2].memory_after, 120)
        self.assertFalse(plan.units[1].will_exceed)

    async def test_free_skills_respect_sync_limit_and_skip_mana(self):
        unit = NS(id=7, unit_level=50, exceed_stage=1, main_skill=[], ex_skill=[],
                  union_burst=[NS(skill_level=40)])
        obj = controller(sync_growth, unit={7: unit}, team_level=80,
                         get_synchro_parameter=lambda: NS(unit_level=50, skill_level=50))
        obj.client.skill_level_up = AsyncMock()
        obj.client.prepare_mana = AsyncMock()
        obj.unit_level_up_aware = AsyncMock()
        await obj._sync_level_and_skills(7, free_only=True)
        obj.client.prepare_mana.assert_not_awaited()
        obj.unit_level_up_aware.assert_not_awaited()
        self.assertEqual(obj.client.skill_level_up.await_args.args[1][0].step, 10)

    async def test_stalled_stage_never_uses_unreached_target(self):
        start = RankStage(30, 1)
        obj = controller(sync_growth)
        obj._current_sync_state = lambda: start
        obj._is_unit_synced_to_limits = lambda *_: True
        obj._reach_state = AsyncMock()
        obj._free_sync_remaining = AsyncMock()
        steps = [NS(target=RankStage(30, stage), selected=[NS(unit_id=i) for i in range(20)])
                 for stage in (2, 3)]
        await obj._execute_steps(steps)
        self.assertEqual(obj._reach_state.await_count, 20)
        obj._free_sync_remaining.assert_awaited_once_with(start)
        self.assertTrue(obj.is_warn)

    async def test_shop_stops_when_first_pack_covers_gap(self):
        token = (eInventoryType.Equip, 100)
        stock = {token: 0}
        obj = controller(sync_growth_underground_shop, get_inventory=stock.get,
                         get_shop_gold=Mock(side_effect=[100, 100, 90]))
        obj.coin_limit = lambda: 0
        obj.reset_count = lambda: 10
        obj._get_sync_growth_equip_targets = lambda _: [SyncGrowthEquipGroup((token,), 2)]
        items = [NS(type=token[0], item_id=100, sold=False, slot_id=i, num=3, price=NS(currency_num=10))
                 for i in (1, 2)]
        obj._get_shop = AsyncMock(return_value=NS(system_id=1, reset_count=0, item_list=items))

        async def buy(_, slots):
            self.assertEqual(slots, [1])
            stock[token] = 3
            return NS(purchase_list=[])

        obj.client.shop_buy_item = buy
        obj.client.shop_reset = AsyncMock()
        obj.client.serialize_reward_summary = AsyncMock(return_value='ok')
        with patch.object(shop, 'db', NS(is_equip=lambda _: True, get_inventory_name_san=str)):
            await obj.do_task(obj.client)
        obj.client.shop_reset.assert_not_awaited()

    async def test_unique_two_cannot_implicitly_craft_one(self):
        obj = controller(smart_unit_enhance, unit={1: NS(unique_equip_slot=[NS(is_slot=0), NS()])})
        obj.unit_unique_equip2_enhance_aware = AsyncMock()
        with patch('autopcr.module.modules.unit.db', NS(get_unit_name=str)):
            await obj._execute_unique2([NS(unit_id=1, wait_reason='')])
        obj.unit_unique_equip2_enhance_aware.assert_not_awaited()
        self.assertTrue(obj.is_warn)

    def test_crafted_unique_one_needs_no_new_recipe(self):
        obj = controller(smart_unit_enhance, unit={1: NS(unique_equip_slot=[NS(is_slot=0, rank=0, enhancement_level=0)])},
                         get_inventory=lambda _: 1)
        database = NS(unique_equipment_max_level={1: 30}, get_unique_equip_rank_from_level=lambda *_: 1,
                      unit_unique_equip={1: {1: NS(equip_id=88)}}, unit_to_memory={1: 5},
                      get_unique_equip_max_level_from_rank=lambda *_: 30)
        plan = NS(units=[NS(unit_id=1, target_rarity=5, will_exceed=True, memory_after=0)])
        with patch.object(smart, 'db', database):
            result = obj._plan_unique1_with_finisher_purchases(plan, {}, 500, 500)
        self.assertEqual(result.heart_consumption, 0)
        self.assertEqual(result.units[0].target_level, 30)
