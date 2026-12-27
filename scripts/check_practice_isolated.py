"""Exercise the current interviewer and voice routes with simulated providers.

Run with python scripts/check_practice_isolated.py from the backend environment
with pytest and pytest-asyncio installed. Each script gets its own interpreter
because some fixtures replace module globals. No API keys are required.

The old select_mode compatibility test predates the current intervention gate.
Run it explicitly with --legacy to compare that separate report with main.
"""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
MODULES = ('test_v11_voice_integration', 'test_voice_model_led', 'test_gemini_free_trial',
           'test_session_signals', 'test_response_functions')
PYTEST_CASES = ('test_learning_review', 'test_voice_lane', 'test_e2e_quant', 'test_quant_graph',
                'test_structure_tree', 'test_v121_real_sessions', 'test_v121_arena_adversarial')
LEGACY = 'test_interviewer_mode'


def block_connections(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo'):
        host = args[1][0] if event == 'socket.connect' else args[0]
        # Windows asyncio creates a loopback socket pair for its own event loop.
        if host not in ('127.0.0.1', '::1', 'localhost'):
            raise RuntimeError('External connections are disabled in practice fixtures.')


def offline_only(*args, **kwargs):
    raise RuntimeError('No provider, database or outbound HTTP requests in these tests.')


async def offline_async(*args, **kwargs):
    offline_only()


class OfflineClient:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        offline_only()


def fixture(name):
    sys.addaudithook(block_connections)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ.update(OPENAI_API_KEY='sk-test', SUPABASE_URL='https://example.invalid',
                      SUPABASE_SERVICE_ROLE_KEY='test', GEMINI_API_KEY='test',
                      PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHON_DOTENV_DISABLED='1')
    # Block SDK imports even if the host has the full provider stack installed.
    # Voice fixtures replace these stand-ins with their own in-memory fakes.
    google = types.ModuleType('google')
    google.__path__ = []
    sys.modules['google'] = google
    for package in ('genai', 'generativeai'):
        provider = types.ModuleType('google.' + package)
        provider.Client = provider.GenerativeModel = provider.configure = offline_only
        sys.modules[provider.__name__] = provider
        setattr(google, package, provider)
    sys.modules['openai'] = types.SimpleNamespace(OpenAI=OfflineClient, AsyncOpenAI=OfflineClient)
    sys.modules['supabase'] = types.SimpleNamespace(create_client=OfflineClient, Client=OfflineClient)
    import httpx
    httpx.HTTPTransport.handle_request = offline_only
    httpx.AsyncHTTPTransport.handle_async_request = offline_async
    if name == 'pytest':
        import pytest
        return pytest.main(['-q', '--tb=short', '-p', 'pytest_asyncio.plugin',
                            '-o', 'asyncio_default_fixture_loop_scope=function',
                            *('tests/' + s + '.py' for s in PYTEST_CASES)])
    if name not in MODULES + (LEGACY,):
        raise ValueError('Unknown fixture')
    runpy.run_module('tests.' + name, run_name='__main__')
    return 0


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions for practice checks.')
    if len(sys.argv) == 3 and sys.argv[1] == '--fixture':
        raise SystemExit(fixture(sys.argv[2]))
    if sys.argv[1:] not in ([], ['--legacy']):
        raise SystemExit('Run without options for current practice, or --legacy for the compatibility report.')
    selected = (LEGACY,) if '--legacy' in sys.argv else ('pytest', *MODULES)
    failed = []
    for name in selected:
        result = subprocess.run([sys.executable, '-X', 'utf8', str(Path(__file__).resolve()),
                                 '--fixture', name], cwd=ROOT)
        if result.returncode:
            failed.append(name)
    if failed:
        raise SystemExit('Failed checks: ' + ', '.join(failed))
    print('All selected practice fixtures passed.')
