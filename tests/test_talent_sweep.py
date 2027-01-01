import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from autopcr.core.datamgr import datamgr
from autopcr.core.pcrclient import pcrclient
from autopcr.db.database import db
from autopcr.model.common import TalentQuestAreaInfo
from autopcr.model.enums import eCampaignCategory
from autopcr.model.error import AbortError, SkipError
from autopcr.module.modulebase import eResultStatus
from autopcr.module.modulemgr import ModuleManager
from autopcr.module.modules import (
    abyss_quest_sweep, mission_receive_last, present_receive,
    role_mission_get, smart_shiori_sweep, talent_sweep, talent_sweep2,
)


class DailyManager(ModuleManager):
    id = "test"

    async def save_daily_result(self, resp, status):
        return resp


class TalentSweepTest(unittest.IsolatedAsyncioTestCase):
    quest = 81001001
    water = 82001001

    def setUp(self):
        categories = [
            eCampaignCategory.CHALLENGE_NUM_TALENT_QUEST,
            eCampaignCategory.CHALLENGE_NUM_HARD,
            eCampaignCategory.CHALLENGE_NUM_VERY_HARD,
        ]
        campaigns = {
            i: SimpleNamespace(campaign_category=category, value=3, beginner_id=0, lv_from=0, lv_to=-1)
            for i, category in enumerate(categories, 1)
        }
        tables = patch.dict(vars(db), campaign_schedule=campaigns,
                            quest_info={self.quest: SimpleNamespace(area_id=81001, stamina=10),
                                        12001001: SimpleNamespace(daily_limit=3),
                                        13001001: SimpleNamespace(daily_limit=3)},
                            talent_quest_area_data={81001: SimpleNamespace(talent_id=1)},
                            talent_quests_data={81001: {self.quest: None}},
                            talents={1: SimpleNamespace(talent_name="火")},
                            quest_name={self.quest: "火深域"}, travel_quest_data={})
        tables.start()
        self.addCleanup(tables.stop)
        self.client = pcrclient.__new__(pcrclient)
        self.client.set_config({})
        # The server has already included the three campaign clears in the six.
        self.client.data = datamgr(
            settings={"talent_quest": {"daily_clear_limit_count": 6, "recovery_max_count": 1}},
            campaign_list=list(campaigns), stamina=500,
            cleared_talent_quest_ids={1: self.quest},
            talent_quest_area_info={1: {"talent_id": 1, "daily_clear_count": 4, "daily_recovery_count": 0}},
        )
        self.client.talent_quest_skip = AsyncMock(return_value=SimpleNamespace(
            quest_result_list=[], bonus_reward_list=[]))
        self.client.talent_quest_recovery_challenge = AsyncMock()
        self.config = {"talent_sweep_target_recovery_areas": []}
        self.parent = DailyManager(self.config)

    def test_campaign_bonus_applied_once(self):
        data = self.client.data
        for quest in (self.quest, 12001001, 13001001):
            with self.subTest(quest=quest):
                self.assertEqual(data.get_quest_daily_limit(quest), 6)
        data.campaign_list = []
        data.settings.talent_quest.daily_clear_limit_count = 3
        self.assertEqual(data.get_quest_daily_limit(self.quest), 3)

    async def test_second_sweep_skips_completed_area(self):
        client = self.client
        plan = await talent_sweep(self.parent).get_start_quest(client)
        self.assertEqual(plan, [(self.quest, 6)])
        await client.quest_skip_aware(*plan[0], recover=True, is_total=True)
        client.data.talent_quest_area_info[1].daily_clear_count = 6
        second = await talent_sweep2(self.parent).get_start_quest(client)
        with self.assertRaises(SkipError):
            await client.quest_skip_aware(*second[0], recover=True, is_total=True)
        client.talent_quest_skip.assert_awaited_once_with(self.quest, 2)
        client.talent_quest_recovery_challenge.assert_not_awaited()

    async def test_reset_uses_one_server_limit_per_round(self):
        self.config["talent_sweep_target_recovery_areas"] = [1]
        client = self.client
        plan = await talent_sweep(self.parent).get_start_quest(client)
        self.assertEqual(plan, [(self.quest, 12)])
        await client.quest_skip_aware(*plan[0], recover=True, is_total=True)
        self.assertEqual(client.talent_quest_skip.await_args_list, [call(self.quest, 2), call(self.quest, 6)])
        client.talent_quest_recovery_challenge.assert_awaited_once_with(1)

    def test_daily_prioritizes_both_talent_passes(self):
        modules = self.parent.modules_list.daily_modules
        consumers = [m.key for m in modules if "体力消耗" in m.tags]
        self.assertEqual(consumers[:2], ["talent_sweep", "talent_sweep2"])

    def prepare_daily(self, stamina, gift=0):
        # Two areas with 15 clears each. Keep the real daily order and sweep checks.
        db.quest_info[self.water] = SimpleNamespace(area_id=82001, stamina=10)
        db.talent_quest_area_data[82001] = SimpleNamespace(talent_id=2)
        db.talent_quests_data[82001] = {self.water: None}
        db.talents[2] = SimpleNamespace(talent_name="水")
        db.quest_name[self.water] = "水深域"
        client = self.client
        client.session = SimpleNamespace(_logged=True)
        client.activate = AsyncMock()
        client.deactivate = Mock()
        data = client.data
        data.ready = True
        data.stamina = stamina
        data.settings.talent_quest.daily_clear_limit_count = 15
        data.talent_quest_area_info[1].daily_clear_count = 0
        data.cleared_talent_quest_ids[2] = self.water
        data.talent_quest_area_info[2] = TalentQuestAreaInfo(
            talent_id=2, daily_clear_count=0, daily_recovery_count=0)

        def sweep(quest, times):
            data.stamina -= db.quest_info[quest].stamina * times
            data.talent_quest_area_info[db.get_talent_id_from_quest_id(quest)].daily_clear_count += times
            return SimpleNamespace(quest_result_list=[], bonus_reward_list=[])

        def receive(client):
            client.data.stamina += gift

        client.talent_quest_skip.side_effect = sweep
        self.config.update(smart_shiori_sweep=True, shiori_sweep_run_time=["总是执行"],
                           shiori_sweep_not_run_time=[])
        manager = self.parent
        manager.client = client
        selected = {role_mission_get, abyss_quest_sweep, talent_sweep, present_receive,
                    talent_sweep2, smart_shiori_sweep, mission_receive_last}
        modules = [module for module in manager.modules_list.daily_modules if type(module) in selected]
        manager.modules_list = SimpleNamespace(daily_modules=modules)
        self.tasks = {}
        for module in modules:
            if not isinstance(module, (talent_sweep, talent_sweep2)):
                self.tasks[module.key] = module.do_task = AsyncMock()
        self.tasks["present_receive"].side_effect = receive
        vars(db).update(enter_cache_scope=AsyncMock(), exit_cache_scope=AsyncMock(),
                        is_clan_battle_time=lambda: False)
        return manager

    async def test_partial_clear_holds_stamina_until_next_daily(self):
        manager = self.prepare_daily(stamina=280)
        report = await manager.do_daily()
        self.client.talent_quest_skip.assert_awaited_once_with(self.quest, 15)
        self.assertEqual(self.client.data.stamina, 130)
        self.assertIn("水深域体力不足", report.result["talent_sweep"].log)
        self.tasks["present_receive"].assert_awaited_once()
        self.tasks["mission_receive_last"].assert_awaited_once()
        for key in ("role_mission_get", "abyss_quest_sweep", "smart_shiori_sweep"):
            self.tasks[key].assert_not_awaited()
            self.assertEqual(report.result[key].status, eResultStatus.SKIP)
            self.assertIn("保留体力", report.result[key].log)

        self.client.set_cron_run()
        self.client.data.stamina += 70
        await manager.do_daily()
        self.assertEqual(self.client.talent_quest_skip.await_args_list,
                         [call(self.quest, 15), call(self.water, 15)])
        self.tasks["smart_shiori_sweep"].assert_awaited_once()
        self.tasks["role_mission_get"].assert_awaited_once()

    async def test_gift_completes_deep_quests_before_other_sweeps(self):
        manager = self.prepare_daily(stamina=200, gift=150)
        report = await manager.do_daily()
        self.assertEqual(report.result["talent_sweep2"].status, eResultStatus.SUCCESS)
        self.assertEqual(self.client.data.stamina, 50)
        self.tasks["smart_shiori_sweep"].assert_awaited_once()

    async def test_no_retry_still_holds_stamina_for_unfinished_reset(self):
        self.config.update(talent_sweep2=False, talent_sweep_target_recovery_areas=[1])
        manager = self.prepare_daily(stamina=200)
        await manager.do_daily()
        self.client.talent_quest_skip.assert_awaited_once_with(self.quest, 15)
        self.client.talent_quest_recovery_challenge.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_not_awaited()

    async def test_only_second_pass_enabled_and_insufficient(self):
        self.config.update(talent_sweep=False)
        manager = self.prepare_daily(stamina=100)
        await manager.do_daily()
        self.client.talent_quest_skip.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_not_awaited()

    async def test_aborted_retry_keeps_reservation_only_for_this_run(self):
        manager = self.prepare_daily(stamina=100, gift=200)
        self.client.talent_quest_skip.side_effect = AbortError("扫荡中止")
        await manager.do_daily()
        self.tasks["smart_shiori_sweep"].assert_not_awaited()
        self.config.update(talent_sweep=False, talent_sweep2=False)
        await manager.do_daily()
        self.tasks["smart_shiori_sweep"].assert_awaited_once()

    async def test_skipped_reset_does_not_release_unfinished_plan(self):
        self.config.update(talent_sweep_target_recovery_areas=[1])
        manager = self.prepare_daily(stamina=200)
        data = self.client.data
        data.talent_quest_area_info[2].daily_clear_count = 15

        def refresh(client):
            # The count exceeds the first round, but the reset is not confirmed.
            client.data.talent_quest_area_info[1].daily_clear_count = 16
            client.data.stamina += 200

        self.tasks["present_receive"].side_effect = refresh
        await manager.do_daily()
        self.client.talent_quest_skip.assert_awaited_once_with(self.quest, 15)
        self.client.talent_quest_recovery_challenge.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_not_awaited()

    async def test_retry_sees_server_confirmed_clears_without_resweeping(self):
        manager = self.prepare_daily(stamina=100)

        def refresh(client):
            for area in client.data.talent_quest_area_info.values():
                area.daily_clear_count = 15

        self.tasks["present_receive"].side_effect = refresh
        await manager.do_daily()
        self.client.talent_quest_skip.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_awaited_once()

    async def test_cron_stamina_exclusion_keeps_role_mission_exception(self):
        manager = self.prepare_daily(stamina=500)
        self.client.set_stamina_consume_not_run()
        await manager.do_daily()
        self.client.talent_quest_skip.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_not_awaited()
        self.tasks["role_mission_get"].assert_awaited_once()
        self.assertTrue(self.client.is_stamina_consume_not_run())

    async def test_completed_areas_do_not_hold_stamina(self):
        manager = self.prepare_daily(stamina=100)
        for area in self.client.data.talent_quest_area_info.values():
            area.daily_clear_count = 15
        await manager.do_daily()
        self.client.talent_quest_skip.assert_not_awaited()
        self.tasks["smart_shiori_sweep"].assert_awaited_once()
