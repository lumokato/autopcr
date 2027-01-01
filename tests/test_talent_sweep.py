import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

from autopcr.core.datamgr import datamgr
from autopcr.core.pcrclient import pcrclient
from autopcr.db.database import db
from autopcr.model.enums import eCampaignCategory
from autopcr.model.error import SkipError
from autopcr.module.modules.autosweep import talent_sweep, talent_sweep2


class TalentSweepTest(unittest.IsolatedAsyncioTestCase):
    quest = 81001001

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
        self.parent = SimpleNamespace(id="test", get_config=self.config.get)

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
