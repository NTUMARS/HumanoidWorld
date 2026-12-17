import os,sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'evaluation'))
from eval_queue import short_temp
from policy_client import client_socket_path,server_command


def test_long_run_socket_uses_cache(monkeypatch, tmp_path):
    # A pytest directory on shared storage can exceed the socket limit on its own.
    run = tmp_path / ('a' * 120)
    with TemporaryDirectory(dir=short_temp(), prefix='s') as cache:
        monkeypatch.setenv('XDG_CACHE_HOME', cache)
        path = client_socket_path(run)
        assert len(os.fsencode(path)) < 104
        assert path.parent == Path(cache) / 'hb_ipc'
        assert path.parent.is_dir()
        assert client_socket_path(Path('/short')) == Path('/short/policy.sock')


def test_server_command_preserves_long_output_but_shortens_socket(tmp_path):
    cfg=dict(python='/python',name='test/test')
    cmd,env=server_command(cfg,directory=tmp_path,key=tmp_path/'policy.key',task='task',device='cpu',socket_path=Path('/short.sock'))
    assert cmd[cmd.index('--socket')+1]=='/short.sock'
    assert cmd[cmd.index('--report')+1]==str(tmp_path/'policy_server.json')


def test_override_preserves_virtualenv_interpreter_symlink(monkeypatch,tmp_path):
    import policy_client as module
    executable=tmp_path/'venv/bin/python';executable.parent.mkdir(parents=True)
    executable.symlink_to(sys.executable)
    checkpoint=tmp_path/'checkpoint';checkpoint.mkdir()
    monkeypatch.setattr(module,'resolve_policy',lambda _:dict(name='test/test',action_space='a26_g1_hybrid78_v1'))
    monkeypatch.setenv('HB_POLICY_SERVER_DIR',str(tmp_path/'server'))
    seen={}
    monkeypatch.setattr(module.PolicyClient,'_connect_shared',lambda self,server,directory,cfg,task:seen.update(cfg))
    module.PolicyClient(tmp_path,policy='test/test',task='test',config_overrides=dict(python=executable,checkpoint_path=checkpoint))
    assert seen['python']==str(executable.absolute())
    assert seen['python']!=str(executable.resolve())
