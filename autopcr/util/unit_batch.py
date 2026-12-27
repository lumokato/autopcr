class UnitBatchLog:
    """Summarize unit operations while leaving the module's warnings intact."""

    _in_unit_batch = False

    def _log(self, msg):
        if not self._in_unit_batch:
            super()._log(msg)

    async def _run_unit_batch(self, label, unit_ids, action):
        completed = failed = 0
        self._in_unit_batch = True
        try:
            for self.unit_id in unit_ids:
                try:
                    await action()
                    completed += 1
                except Exception as error:
                    failed += 1
                    if failed <= 5:
                        detail = ' '.join(str(error).split())[:160]
                        self._warn(f'{label} {self.unit_name}失败 {type(error).__name__} {detail}')
        finally:
            self._in_unit_batch = False
        extra = '（仅列前5项失败）' if failed > 5 else ''
        self._log(f'{label} 完成{completed}人，失败{failed}人{extra}')
