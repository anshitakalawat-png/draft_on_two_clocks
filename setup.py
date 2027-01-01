"""Verify a Colab T4 first. Use the participant kit installer if packages differ."""
import importlib.metadata as md
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
want = {'torch':'2.12.0+cu126', 'torchvision':'0.27.0+cu126', 'transformers':'5.15.1'}

def installed(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None

def main():
    import shutil
    if not shutil.which('nvidia-smi'):
        raise SystemExit('GPU unavailable. Select a Colab T4 runtime, connect and run the upload cell again.')
    smi = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                         text=True,stdout=subprocess.PIPE,check=True)
    cards = smi.stdout.strip().splitlines()
    if len(cards)!=1 or cards[0].split()[-1]!='T4':
        raise SystemExit('Select one T4 in Colab before the setup step.')
    print('GPU',cards[0],flush=True)
    print('Installed', {pkg:installed(pkg) for pkg in want},flush=True)
    if any(installed(pkg)!=version for pkg,version in want.items()) or installed('torchaudio'):
        print('Running the participant kit setup in this Colab runtime. It removes torchaudio.',flush=True)
        subprocess.run([sys.executable, str(ROOT/'benchmark/setup_t4.py')],check=True)
    # All GPU work uses a new interpreter, so the notebook kernel never imports torch.
    subprocess.run([sys.executable, '-c', """
import torch, torchvision, transformers
from transformers import Qwen2ForCausalLM
assert torch.__version__=='2.12.0+cu126'
assert transformers.__version__=='5.15.1'
assert torchvision.__version__=='0.27.0+cu126'
assert torch.version.cuda=='12.6'
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5)
assert torch.cuda.get_device_name(0).split()[-1]=='T4'
assert (torch.ones(1,device='cuda')+1).item()==2
import submission
print('READY | T4 and standalone adapter available.')
"""],cwd=ROOT,check=True)

if __name__=='__main__':
    main()
