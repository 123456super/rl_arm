"""Bounded reset retries for synchronous training, without policy screening."""
from time import perf_counter


class GeneratedSceneResetter:
    def __init__(self, pool, max_attempts):
        self.pool = pool
        self.max_attempts = int(max_attempts)
        if self.max_attempts < 1:
            raise ValueError('scene reset attempts must be positive')
        self.retries = 0
        self.seconds = 0.

    def reset_many(self, requests):
        pending = {index: dict(contract) for index, contract in requests.items()}
        attempts = dict.fromkeys(pending, 0)
        accepted = {}
        while pending:
            started = perf_counter()
            if hasattr(self.pool, 'try_reset_many'):
                results = self.pool.try_reset_many(pending)
            else:
                results = {i: (True, obs, info, '')
                           for i, (obs, info) in self.pool.reset_many(pending).items()}
            self.seconds += perf_counter()-started
            retry = {}
            for index, (ok, observation, info, error) in results.items():
                if ok:
                    accepted[index] = observation, info
                    continue
                self.retries += 1
                attempts[index] += 1
                if attempts[index] >= self.max_attempts:
                    raise RuntimeError(f'failed to sample a training scene for worker {index} '
                                       f'after {attempts[index]} attempts; {error}')
                retry[index] = dict(pending[index], **(info or {}).get('sampling_retry_contract', {}))
            pending = retry
        return accepted

    def metrics(self):
        return dict(scene_sampling_reset_retries=self.retries, scene_generation_seconds=self.seconds)
