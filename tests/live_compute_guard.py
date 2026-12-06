"""Opt-in diagnostic of compute attribution with an idle external CUDA process."""
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cli import Client
from manager import Manager,Policy,DevicePolicy,Benchmark

c=Client()
owner="compute-guard-test"
m=None
p=None
try:
    assert not any(t["status"]=="running" for t in c.call("tasks"))
    assert not c.call("gpus/0")["pids"]
    assert c.handoff("release","0",owner)["verified"]
    gpu=c.call("gpus/0")["uuid"]
    with tempfile.TemporaryDirectory() as d:
        policy=Policy(worker_python=c.call("policies")["worker_python"], devices={gpu:DevicePolicy(mode="manual",cooldown_seconds=1.0)},
                      shared_gpu=True,max_seconds=30,max_budget_mib=4096,
                      monitor_interval_seconds=0.25)
        m=Manager(policy,Path(d)/"state",Path(d)/"logs")
        m.open()
        p=subprocess.Popen([policy.worker_python,"-u","-c",
            "import torch,time; a=torch.ones(128*1024**2,dtype=torch.uint8,device='cuda'); "
            "torch.cuda.synchronize(); print('ready',flush=True); time.sleep(60)"],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,
            env={**os.environ,"CUDA_VISIBLE_DEVICES":"0","PYTHONDONTWRITEBYTECODE":"1"})
        assert select.select([p.stdout],[],[],30)[0]
        assert p.stdout.readline().strip()=="ready"
        time.sleep(2)
        t=m.start(Benchmark(gpu="0",kind="training",seconds=25,budget_mib=2048,batch_size=2))
        time.sleep(8)
        task=next(x for x in m.tasks() if x["id"]==t["id"])
        print("Idle-external compute-attribution diagnostic:",task["status"],task["reason"],flush=True)
        Path("tests/compute-guard-result.txt").write_text(str(task)+"\n")
finally:
    if m:
        m.close()
    if p and p.poll() is None:
        p.terminate()
        p.wait(timeout=10)
    c.handoff("unlock","0",owner)
