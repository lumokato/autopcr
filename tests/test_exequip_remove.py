import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from autopcr.model.error import SkipError
from autopcr.module.modules import daily_modules, growth_modules, remove_ex_equip


class RemoveExEquipTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = {}
        self.module = remove_ex_equip(SimpleNamespace(id="test", get_config=self.config.get))
        self.unit = SimpleNamespace(
            ex_equip_slot=[SimpleNamespace(slot=1, serial_id=11), SimpleNamespace(slot=2, serial_id=0)],
            cb_ex_equip_slot=[SimpleNamespace(slot=2, serial_id=22), SimpleNamespace(slot=3, serial_id=33)],
        )
        self.client = SimpleNamespace(
            data=SimpleNamespace(unit={101: self.unit}, user_clan_battle_ex_equip_restriction={33: True}),
            unit_equip_ex=AsyncMock(),
        )

    async def test_manual_growth_action_preserves_clan_only_default(self):
        self.assertFalse(growth_modules.hidden)
        self.assertEqual(growth_modules.modules.count(remove_ex_equip), 1)
        self.assertNotIn(remove_ex_equip, daily_modules.modules)
        self.assertEqual(self.module.get_config('remove_ex_equip_scope'), '会战EX')
        for scope, normal, clan in [(None, [], [2]), ('普通EX', [1], []), ('全部EX', [1], [2])]:
            with self.subTest(scope=scope):
                if scope:
                    self.config['remove_ex_equip_scope'] = scope
                self.client.unit_equip_ex.reset_mock()
                await self.module.do_task(self.client)
                self.client.unit_equip_ex.assert_awaited_once()
                change, = self.client.unit_equip_ex.await_args.args[0]
                self.assertEqual(change.unit_id, 101)
                for slots, expected in [(change.ex_equip_slot, normal), (change.cb_ex_equip_slot, clan)]:
                    self.assertEqual([(s.slot, s.serial_id) for s in slots or []], [(i, 0) for i in expected])

    async def test_no_request_when_only_cooldown_equipment_remains(self):
        self.unit.cb_ex_equip_slot = self.unit.cb_ex_equip_slot[1:]
        with self.assertRaisesRegex(SkipError, '会战CD'):
            await self.module.do_task(self.client)
        self.client.unit_equip_ex.assert_not_awaited()
