# Generated with an AI assistant. Use the supplied Ranker on Apple Metal.
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'FAR_Trans_AVITO_Final'
TEAM = ROOT / 'hse-llm4rec-26-ihtfs'
MODEL = TEAM / 'data/models/qwen3-1.7b-course'
REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
sys.path.insert(0, str(PACKAGE / 'far_trans_llm_baselines'))
import ranker
import runtime


class MetalGenerator(runtime.LocalGenerator):
    """Only override loading. Keep the course tokenizer template and generation code."""
    def __init__(self, model, revision, device, allow_download):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.backends.mps.is_available() or revision != REV:
            raise RuntimeError('Expected Apple Metal and pinned course model')
        for name in set(json.loads((MODEL / 'model.safetensors.index.json').read_text())['weight_map'].values()):
            metadata = MODEL / '.cache/huggingface/download' / (name + '.metadata')
            commit, checksum, *_ = metadata.read_text().splitlines()
            with (MODEL / name).open('rb') as f:
                if commit != REV or hashlib.file_digest(f, 'sha256').hexdigest() != checksum:
                    raise RuntimeError('Model snapshot verification failed')
        self.torch, self.device = torch, 'mps'
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to('mps').eval()
        self.metadata = dict(model=model, requested_revision=revision, resolved_revision=REV, device='mps',
                             dtype='torch.float16', torch_version=torch.__version__,
                             transformers_version=transformers.__version__, tokenizer_class=type(self.tokenizer).__name__,
                             do_sample=False, thinking=False, context_limit=8192)


if __name__ == '__main__':
    # Wait until selective inference releases its GPU before loading a second model.
    with (ROOT / 'final/avito/run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with patch.object(runtime, 'LocalGenerator', MetalGenerator):
            ranker.main(['--data-dir', str(TEAM / 'data/FAR-Trans'), '--output-dir', str(ROOT / 'final/avito_ranker'),
                         '--users-file', str(PACKAGE / 'users.txt'), '--cutoff', '2021-09-01', '--horizon-days', '60',
                         '--candidate-count','50','--model','Qwen/Qwen3-1.7B',
                         '--revision', REV, '--on-invalid', 'fallback'])
