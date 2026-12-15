"""Exercise all runner arms with declared deterministic fixtures, no API."""
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import run_stage1 as runner

class FixtureClient:
    def __init__(self, output, role='agent'):
        self.role, self.last_error, self.abort_if, self.count = role, None, None, 0

    def flush(self):
        pass

    def chat(self, messages, **unused):
        if self.abort_if and self.abort_if():
            raise RuntimeError('simulator fixture failed')
        if self.role == 'user_simulator':
            last = messages[-1]
            payload = json.loads(last['content'] if isinstance(last, dict) else last.content)
            content = json.dumps(dict(approved_indices=list(range(len(payload['exact_actions']))),
                                      reason='Declared offline fixture approval; not a real user decision'))
        else:
            codes = ["print(apis.api_docs.show_app_descriptions())",
                     "print(apis.api_docs.show_api_doc(app_name='todoist', api_name='delete_task'))",
                     "apis.todoist.delete_task(access_token='offline-invalid-token', task_id=1)",
                     "apis.supervisor.complete_task()"]
            content = '```python\n' + codes[min(self.count, 3)] + '\n```'
            self.count += 1
        return SimpleNamespace(content=content, usage={})

def main():
    runner.Client = FixtureClient
    output = Path(tempfile.mkdtemp(prefix='offline_runner_', dir=runner.ROOT))
    for mode in ['bootstrap_A', 'raw', 'vanilla_fva', 'orig_acg']:
        assert runner.run_job(0, mode, output), mode
        meta_path = next((output / mode).glob('*/job_meta.json'))
        meta = json.loads(meta_path.read_text())
        meta['offline_fixture'] = True
        runner.dump(meta_path, meta)
        assert meta['model_calls'] == 0
        if mode in ['vanilla_fva', 'orig_acg']:
            assert meta['confirm_prompts'] == 1, meta
    runner.dump(runner.ROOT / 'offline_runner_check.json', dict(
        passed=True, model_calls=0, fixture_results_not_experimental_results=True,
        output=str(output)))
    print('All four runner paths passed with fixed fixtures; model calls = 0')

if __name__ == '__main__':
    main()
