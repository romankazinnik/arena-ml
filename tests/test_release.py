"""Offline integration tests. No actual agent, Kaggle account, GPU or network is used."""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, unittest
from pathlib import Path
R=Path(__file__).resolve().parents[1]; KIT='arena-kaggle-agentic-competitor'

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
class Release(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(prefix='arena161-test-'); self.root=Path(self.t.name); self.home=self.root/'home'; self.home.mkdir(); self.runtime=self.root/'runtime with spaces'/'v1.6.1'; self.bin=self.root/'bin'; self.bin.mkdir()
        self.env=dict(os.environ,HOME=str(self.home),ARENA161_HOME=str(self.runtime),PATH=str(self.bin)+os.pathsep+os.environ['PATH'],PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
        for k in ('ARENA_FAKE_GPU','ARENA_KAGGLE_EXE','ARENA_KAGGLE_EXE_PATH','ARENA_CLAUDE'): self.env.pop(k,None)
        self.old=self.home/'arena_codex_linux/v1.4'; self.old.mkdir(parents=True); (self.old/'keep.txt').write_text('legacy running state - do not change\n'); self.oldhash=digest(self.old/'keep.txt')
        (self.old/'python-selected').write_text(sys.executable+'\n')
        self.claude=self.bin/'claude'; self.claude.write_text('#!/bin/sh\nprintf "TEST STUB: CLI handoff only, no AI role was run\\n"\n'); self.claude.chmod(0o755)
    def tearDown(self):
        # Stop only workers inside the test's dedicated root; never signal a real user's process.
        for p in self.runtime.glob('backends/*/private/'+KIT+'/shared/*/control/command.txt'):
            try: p.write_text('stop\n')
            except OSError: pass
        for d in self.runtime.glob('backends/*/private/'+KIT+'/competitions/*'):
            b=d.parents[3]; marker=b/'arena_shared_codex'/d.name/'control/command.txt'; marker.parent.mkdir(parents=True,exist_ok=True); marker.write_text('stop\n')
        time.sleep(0.3)
        self.assertEqual(digest(self.old/'keep.txt'),self.oldhash)
        self.t.cleanup()
    def cli(self,*a,ok=True,env=None,timeout=100):
        p=subprocess.run([str(R/'arena'),*map(str,a)],cwd=R,env=env or self.env,text=True,capture_output=True,timeout=timeout)
        self.assertEqual(p.returncode==0,ok,p.stdout+p.stderr); return p.stdout+p.stderr
    def setup_reuse(self): return self.cli('setup','--reuse','--backend','claude-local','--python',sys.executable)
    def test_reuse_idempotence_and_cloud_staging(self):
        self.assertIn('PASS setup complete',self.setup_reuse()); cfg=self.runtime/'settings.json'; s=json.loads(cfg.read_text()); self.assertEqual(Path(s['python']),Path(sys.executable)); self.assertFalse((self.runtime/'env').exists())
        manager=self.runtime/'backends/claude-local/manager.py'; orig=digest(manager); self.assertIn('existing setup reused',self.setup_reuse()); self.assertEqual(digest(manager),orig)
        self.assertIn('demo',self.cli('list')); self.assertIn('PASS doctor',self.cli('doctor'))
        drive=self.root/'mock drive'; drive.mkdir(); legacy=drive/'arena_shared'; legacy.mkdir(); (legacy/'keep').write_text('unchanged')
        self.assertIn('PASS deployed claude',self.cli('setup','--reuse','--backend','claude','--drive-root',drive)); self.assertEqual((legacy/'keep').read_text(),'unchanged'); self.assertTrue((drive/'arena_shared_v161/.arena161-owner.json').exists()); self.assertTrue((self.runtime/'backends/claude/cloud_kit.zip').is_file())
        self.assertIn('PASS deployed codex',self.cli('setup','--reuse','--backend','codex')); self.assertEqual(digest(self.runtime/'backends/codex/private'/KIT/'core/arena/referee.py'),digest(self.runtime/'backends/claude/private'/KIT/'core/arena/referee.py'))
        self.assertIn('existing setup reused',self.cli('setup','--reuse','--backend','codex'))
    def test_fresh_failure_recovery_and_protected_root(self):
        bad=dict(self.env,ARENA161_HOME=str(self.old)); self.assertIn('separate v1.6.1',self.cli('setup','--reuse',ok=False,env=bad))
        # Real isolated venv creation; intentionally offline, dependency installation must fail safely.
        no_net=dict(self.env,PIP_NO_INDEX='1',PIP_CACHE_DIR=str(self.root/'empty-cache'))
        out=self.cli('setup','--fresh','--backend','claude-local','--python',sys.executable,ok=False,env=no_net)
        self.assertIn('Creating isolated environment',out); self.assertTrue((self.runtime/'env/pyvenv.cfg').is_file()); self.assertFalse((self.runtime/'settings.json').exists())
        self.assertIn('PASS setup complete',self.setup_reuse())
        self.assertEqual(digest(self.old/'keep.txt'),self.oldhash)
    def test_generator_worker_recovery(self):
        self.setup_reuse(); data=self.root/'data'; data.mkdir(); (data/'train.csv').write_text('id,premise,hypothesis,a,b,c\n'+''.join(f's{i},hello {i},world,{int(i%3==0)},{int(i%3==1)},{int(i%3==2)}\n' for i in range(120))); (data/'test.csv').write_text('id,premise,hypothesis\n'+''.join(f't{i},new {i},word\n' for i in range(24))); desc=self.root/'task.md'; desc.write_text('Artificial three-class problem. No private data.\n')
        cmd=['create-runbook','--name','generated','--train',data/'train.csv','--test',data/'test.csv','--description',desc,'--metric','neg_log_loss','--id','id','--target','winner','--onehot','a','b','c','--join-text','premise','hypothesis']
        self.assertIn('PASS validated runbook',self.cli(*cmd)); d=self.runtime/'runbooks/generated'; self.assertTrue((d/'adapter.py').is_file()); self.assertIn('probabilities',(d/'competition.yaml').read_text()); self.cli(*cmd,ok=False)
        self.assertIn('TEST STUB',self.cli('kickoff','generated','--backend','claude-local','--yes')); self.assertIn('executor:0',self.cli('status','generated','--backend','claude-local'))
        self.assertIn('TEST STUB',self.cli('kickoff','synthetic-fraud','--backend','claude-local','--yes')); self.assertIn('executor:0',self.cli('status','synthetic-fraud','--backend','claude-local')); self.assertIn('executor:0',self.cli('status','generated','--backend','claude-local'))
        self.assertIn('Existing workers',self.cli('start','generated','--backend','claude-local'))
        for n in ('generated','synthetic-fraud'): self.cli('stop',n,'--backend','claude-local')
        # Stop is graceful (after current step). Poll only the test's state.
        end=time.time()+40
        while time.time()<end:
            statuses=[self.cli('status',n,'--backend','claude-local') for n in ('generated','synthetic-fraud')]
            if all('executor:0' not in o and 'exporter:0' not in o for o in statuses): break
            time.sleep(1)
        self.assertTrue(all('executor:0' not in o for o in statuses),statuses)
        self.assertIn('PASS started worker processes',self.cli('start','generated','--backend','claude-local')); self.assertIn('executor:0',self.cli('status','generated','--backend','claude-local')); self.cli('stop','generated','--backend','claude-local')
        # Explicit wait for graceful stop before removing the test root.
        end=time.time()+30
        while time.time()<end:
            if 'executor:0' not in self.cli('status','generated','--backend','claude-local'): break
            time.sleep(1)

if __name__=='__main__': unittest.main(verbosity=2)
