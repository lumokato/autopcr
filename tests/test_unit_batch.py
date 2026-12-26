import unittest

from autopcr.util.unit_batch import UnitBatchLog


class Controller:
    unit_name = '测试'

    def _log(self, message):
        self.log.append(message)

    def _warn(self, message):
        self.log.append('! ' + message)


class Batch(UnitBatchLog, Controller):
    async def act(self):
        for _ in range(10):
            self._log('技能或装备明细')
        if self.unit_id % 10 == 0:
            raise ValueError('缺材料\n第二行')


class BatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_many_units_and_errors(self):
        batch = Batch()
        batch.log = []
        await batch._run_unit_batch('同步', range(300), batch.act)
        self.assertEqual(len('\n'.join(batch.log).splitlines()), 6)
        self.assertIn('完成270人，失败30人', batch.log[-1])
        self.assertIn('缺材料', batch.log[0])
        batch._log('后续阶段')
        self.assertEqual(batch.log[-1], '后续阶段')
