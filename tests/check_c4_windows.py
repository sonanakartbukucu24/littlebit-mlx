"""Compare C4 eval windows: original utils/datautils.get_c4 (torch/datasets/transformers) vs littlebit_mlx.ppl.
argv: <torch python's job: 'orig' | 'mlx'> <tokenizer dir> <out.npy>"""
import sys, numpy as np
job, tok_dir, out = sys.argv[1:4]
if job == "orig":
    import random, torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    try:  # get_eval_loaders does this before get_c4
        tokenizer.bos_token_id = 1; tokenizer.eos_token_id = 2
    except AttributeError:
        pass
    seqlen = 2048  # verbatim body of get_c4:
    valdata = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                           split='validation')
    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] >= seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        valenc.append(tmp.input_ids[:, i:i + seqlen])
    np.save(out, torch.hstack(valenc).numpy().ravel())
else:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mlx_lm.utils import load_tokenizer
    from littlebit_mlx.ppl import c4_windows
    np.save(out, np.array(c4_windows(load_tokenizer(Path(tok_dir)), 2048)))
