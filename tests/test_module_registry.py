import unittest
from types import SimpleNamespace

from autopcr.module.modulelistmgr import ModuleListManager


class TowerCloisterTest(unittest.TestCase):
    def setUp(self):
        # Existing accounts may still have the old switch enabled.
        config = {"tower_cloister_sweep": True}
        self.registry = ModuleListManager(SimpleNamespace(id="test", get_config=config.get))

    def test_cloister_is_absent_from_settings_and_daily_tasks(self):
        routine = self.registry.generate_info("routine")
        daily = [module.key for module in self.registry.daily_modules]
        for keys in (routine["order"], routine["info"], routine["config"], daily):
            self.assertNotIn("tower_cloister_sweep", keys)
            self.assertIn("tower_story_reading", keys)

    def test_cloister_cannot_be_run_by_key(self):
        with self.assertRaises(ValueError):
            self.registry.get_module_from_key("tower_cloister_sweep")
