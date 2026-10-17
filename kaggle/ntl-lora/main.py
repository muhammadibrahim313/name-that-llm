"""NTL LoRA: fine-tune the first layers of a frozen base (Qwen3-8B, Qwen3-14B or Gemma-4-12B) with LoRA on
every linear layer and a multi-layer pooled linear head.

One queue per T4. Each job trains on a set of training rows and, when it has a holdout, saves the
holdout log-probabilities. Jobs come from NTL_JOBS: queues separated by "," (one per GPU), jobs within a queue
by ";" and run one after another, each in a fresh process. A job is a fold ("0".."4" or "full") and may carry
CFG overrides after "|", e.g. "0|epochs=5" or "0|seed=7|lr=2e-4".
Folds are GroupKFold(5) over prompt_id in train.csv order, the same as every other notebook here.
The fine-tuned model is saved as LoRA A/B tensors plus head weights, to be merged at inference.
With trim=1 the input embedding keeps only the token ids that occur in the texts (saves 1-2 GB on a T4).
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(backbone='q8', trim=1, r=16, alpha=32, lora_dropout=0.05,
           lr=1e-4, head_lr=1e-3, wd=0.01, epochs=3, warmup=0.1, batch=8, accum=2, max_len=448,
           head_dropout=0.1, seed=42,
           # claude_aux=1: a 5-way Claude head on the same pooled features, trained on the original Claude rows plus
           # api_per_epoch passages sampled each epoch from the public Claude API set (seyitkaangunes/ntl-extra-api-passages,
           # 1,000 prompts disjoint from train). The 18-way head sees original rows only.
           claude_aux=0, api_per_epoch=1500, aux_w=1.0)
CLAUDE = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5']
# depth = layers kept; pool_layers = hidden states mean-pooled into the head. Depth is bounded by T4 memory.
BACKBONES = {
    'q8': dict(match=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36), depth=24,
               pool_layers=[2, 4, 6, 8, 12, 16, 20, 24]),
    'q14': dict(match=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40), depth=16,
                pool_layers=[2, 3, 4, 5, 6, 8, 12, 16]),
    'gemma': dict(match=dict(path='gemma-4-12b'), depth=24, pool_layers=[2, 4, 8, 12, 14, 16, 20, 24]),
}
LABELS = sorted(['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
                 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
                 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
                 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3'])
OUT = Path('/kaggle/working')
DATA = Path('/kaggle/input/competitions/name-that-llm')


def find_dir(match):
    import glob
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'path' in match:
            if f'/{match["path"]}/' in cfg:
                return os.path.dirname(cfg)
            continue
        try:
            c = json.load(open(cfg))
        except (OSError, ValueError):
            continue
        if all(c.get(k) == v for k, v in match.items()) and glob.glob(os.path.dirname(cfg) + '/*.safetensors'):
            return os.path.dirname(cfg)
    raise FileNotFoundError(match)


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale


class Classifier(nn.Module):
    def __init__(self, backbone, hidden, pool_layers, n_cls, dropout, n_aux=0):
        super().__init__()
        self.backbone, self.pool_layers = backbone, pool_layers
        dev = backbone.get_input_embeddings().weight.device
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in pool_layers]).to(dev)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * len(pool_layers), n_cls)).to(dev)
        self.aux = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * len(pool_layers), n_aux)).to(dev) if n_aux else None

    def forward(self, ids, mask):
        """(18-way logits, aux logits or None)"""
        hs = self.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False).hidden_states
        m = mask.unsqueeze(-1).float()
        m[:, 0] = 0  # position 0 is an attention sink
        z = torch.cat([nrm((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1))
                       for nrm, L in zip(self.norms, self.pool_layers)], -1)
        return self.head(z), (self.aux(z) if self.aux is not None else None)


def batches(order, lengths, batch, rng):
    """Length-grouped random batches: sort within shuffled mega-chunks to cut padding."""
    order = rng.permutation(order)
    mega = batch * 16
    out = []
    for s in range(0, len(order), mega):
        chunk = sorted(order[s:s + mega], key=lambda i: lengths[i])
        out += [chunk[b:b + batch] for b in range(0, len(chunk), batch)]
    return [out[i] for i in rng.permutation(len(out))]


def collate(ids_list, rows, pad, device):
    L = max(len(ids_list[i]) for i in rows)
    x = torch.full((len(rows), L), pad, dtype=torch.long)
    m = torch.zeros((len(rows), L), dtype=torch.long)
    for r, i in enumerate(rows):
        x[r, :len(ids_list[i])] = torch.tensor(ids_list[i])
        m[r, :len(ids_list[i])] = 1
    return x.to(device), m.to(device)


def worker(rank, job_spec):
    from sklearn.model_selection import GroupKFold
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    spec = job_spec.split('|')
    for kv in spec[1:]:
        k, v = kv.split('=')
        CFG[k] = type(CFG[k])(float(v) if isinstance(CFG[k], float) else v)
    job = '_'.join(x.replace('=', '') for x in spec)
    fold = spec[0]
    device = f'cuda:{rank}'
    torch.cuda.set_device(rank)
    torch.manual_seed(CFG['seed'])
    t0 = time.time()
    logf = open(OUT / f'log_{job}.txt', 'w')

    def log(msg):
        line = f'[{job} {time.time() - t0:6.0f}s] {msg}'
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    train = pd.read_csv(DATA / 'train.csv', dtype=str)
    texts, groups = train.text.to_numpy(dtype=object), train.prompt_id.to_numpy(dtype=str)
    y = train.model.map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    folds = list(GroupKFold(5).split(texts, y, groups))
    if fold == 'full':
        fit_idx, val_idx = np.arange(len(train)), np.array([], dtype=int)
    else:
        fit_idx, val_idx = folds[int(fold)]
    n_orig = len(texts)
    api_rows = np.array([], dtype=int)
    if CFG['claude_aux']:  # API rows are appended after the original rows; their prompts never occur in train
        import glob
        api = pd.read_csv(glob.glob('/kaggle/input/**/ntl_extra_passages_claude.csv', recursive=True)[0], dtype=str)
        texts = np.concatenate([texts, api.text.to_numpy(dtype=object)])
        y = np.concatenate([y, api.model.map({l: i for i, l in enumerate(LABELS)}).to_numpy()])
        api_rows = np.arange(n_orig, len(texts))
        log(f'claude aux head: {len(api_rows)} API passages, {CFG["api_per_epoch"]} sampled per epoch')
    y5 = np.array([CLAUDE.index(LABELS[c]) if LABELS[c] in CLAUDE else -1 for c in y])

    spec_bb = BACKBONES[CFG['backbone']]
    depth, pool_layers = spec_bb['depth'], spec_bb['pool_layers']
    path = find_dir(spec_bb['match'])
    tok = AutoTokenizer.from_pretrained(path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok('a')['input_ids'][:1] == [tok.bos_token_id] else []
    ids = tok(list(texts), add_special_tokens=False, truncation=True, max_length=CFG['max_len'] - 1 - len(bos))['input_ids']
    ids = [bos + x + [tok.eos_token_id] for x in ids]
    lengths = np.array([len(x) for x in ids])
    log(f'{path} | BOS {bos} | max len {lengths.max()}')

    cfg = AutoConfig.from_pretrained(path)
    tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
    tcfg.num_hidden_layers = depth
    if getattr(tcfg, 'layer_types', None) is not None:
        tcfg.layer_types = tcfg.layer_types[:depth]
    full = AutoModel.from_pretrained(path, config=cfg, dtype=torch.float16, device_map={'': device})
    backbone = full.language_model if hasattr(full, 'language_model') else full
    del full
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    for p in backbone.parameters():
        p.requires_grad_(False)
    embs = [(n, m) for n, m in backbone.named_modules() if isinstance(m, nn.Embedding)]
    log('embeddings: ' + ', '.join(f'{n} {tuple(m.weight.shape)}' for n, m in embs))
    if CFG['trim']:  # keep only the token ids that occur; every vocab-sized embedding is trimmed the same way
        used = np.unique(np.concatenate([np.concatenate(ids), [pad]]))
        vocab = backbone.get_input_embeddings().num_embeddings
        remap = np.full(max(vocab, used.max() + 1), -1)
        remap[used] = np.arange(len(used))
        keep = torch.as_tensor(used, device=device)
        for n, m in embs:
            if m.num_embeddings == vocab:
                m.weight = nn.Parameter(m.weight.data[keep].clone(), requires_grad=False)
                m.num_embeddings, m.padding_idx = len(used), None
        ids = [remap[x].tolist() for x in ids]
        pad = int(remap[pad])
        torch.cuda.empty_cache()
        log(f'trimmed vocab {vocab} -> {len(used)}')
    n_wrapped = 0
    for layer in backbone.layers:
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else layer
                setattr(parent, name.rsplit('.', 1)[-1], LoRALinear(mod, CFG['r'], CFG['alpha'], CFG['lora_dropout']))
                n_wrapped += 1
    log('layer 0 linears: ' + ', '.join(n for n, m in backbone.layers[0].named_modules() if isinstance(m, LoRALinear)))
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    backbone.config.use_cache = False
    model = Classifier(backbone, tcfg.hidden_size, pool_layers, len(LABELS), CFG['head_dropout'],
                       n_aux=len(CLAUDE) if CFG['claude_aux'] else 0)
    lora_params = [p for n, p in model.named_parameters() if 'lora_' in n]
    head_params = list(model.norms.parameters()) + list(model.head.parameters()) + \
        (list(model.aux.parameters()) if model.aux is not None else [])
    log(f'wrapped {n_wrapped} linears; lora params {sum(p.numel() for p in lora_params) / 1e6:.1f}M; '
        f'fit {len(fit_idx)} val {len(val_idx)}; mem {torch.cuda.memory_allocated(device) / 2**30:.1f} GiB')

    opt = torch.optim.AdamW([{'params': lora_params, 'lr': CFG['lr']},
                             {'params': head_params, 'lr': CFG['head_lr']}], weight_decay=CFG['wd'])
    rng = np.random.default_rng(CFG['seed'])
    n_api = min(CFG['api_per_epoch'], len(api_rows))
    steps_per_epoch = math.ceil(math.ceil((len(fit_idx) + n_api) / CFG['batch']) / CFG['accum'])
    total = steps_per_epoch * CFG['epochs']
    warm = int(total * CFG['warmup'])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler('cuda')
    step = 0
    for ep in range(CFG['epochs']):
        model.train()
        epoch_rows = np.concatenate([fit_idx, rng.choice(api_rows, n_api, replace=False)]) if n_api else fit_idx
        bl = batches(epoch_rows, lengths, CFG['batch'], rng)
        run_loss, n_seen = 0.0, 0
        for bi, rows in enumerate(bl):
            x, m = collate(ids, rows, pad, device)
            with torch.autocast('cuda', dtype=torch.float16):
                logits, aux = model(x, m)
            rows_a = np.asarray(rows)
            orig = torch.as_tensor(rows_a < n_orig, device=device)
            yt = torch.as_tensor(y[rows_a], device=device)
            loss = (F.cross_entropy(logits.float(), yt, reduction='none') * orig).sum()  # 18-way: original rows only
            if aux is not None:
                cm = torch.as_tensor(y5[rows_a] >= 0, device=device)
                y5t = torch.as_tensor(np.maximum(y5[rows_a], 0), device=device)
                loss = loss + CFG['aux_w'] * (F.cross_entropy(aux.float(), y5t, reduction='none') * cm).sum()
            loss = loss / len(rows) / CFG['accum']
            scaler.scale(loss).backward()
            run_loss += loss.item() * CFG['accum'] * len(rows)
            n_seen += len(rows)
            if (bi + 1) % CFG['accum'] == 0 or bi == len(bl) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 20 == 0 or step == 3:
                    log(f'ep {ep} step {step}/{total} loss {run_loss / n_seen:.4f} '
                        f'peak mem {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB')
        log(f'epoch {ep} done, train loss {run_loss / n_seen:.4f}')
        if len(val_idx):
            lp, lp5 = predict(model, ids, val_idx, pad, device)
            from sklearn.metrics import balanced_accuracy_score
            msg = (f'epoch {ep} holdout bacc {balanced_accuracy_score(y[val_idx], lp.argmax(1)):.4f} '
                   f'nll {-lp[np.arange(len(val_idx)), y[val_idx]].mean():.4f}')
            extra = {}
            if lp5 is not None:  # Claude gate: when the 18-way head says Claude, pick which one with both heads
                cidx = np.array([LABELS.index(c) for c in CLAUDE])
                pred = lp.argmax(1)
                isc = np.isin(pred, cidx)
                pred[isc] = cidx[(lp[:, cidx] + lp5).argmax(1)][isc]
                msg += f' | gated bacc {balanced_accuracy_score(y[val_idx], pred):.4f}'
                extra['logp_claude'] = lp5
            log(msg)
            np.savez_compressed(OUT / f'holdout_{job}_ep{ep}.npz', idx=val_idx, ids=train.id.to_numpy(dtype=str)[val_idx],
                                logp=lp, y=y[val_idx], **extra)

    state = {n: p.detach().half().cpu() for n, p in model.named_parameters() if 'lora_' in n}
    state.update({f'norms.{n}': p.detach().float().cpu() for n, p in model.norms.named_parameters()})
    state.update({f'head.{n}': p.detach().float().cpu() for n, p in model.head.named_parameters()})
    if model.aux is not None:
        state.update({f'aux.{n}': p.detach().float().cpu() for n, p in model.aux.named_parameters()})
    torch.save(state, OUT / f'lora_{job}.pt')
    (OUT / f'lora_{job}.json').write_text(json.dumps({**CFG, 'job': job, 'labels': LABELS, 'depth': depth,
                                                      'pool_layers': pool_layers}))
    log('saved')


@torch.inference_mode()
def predict(model, ids, rows_all, pad, device, batch=16):
    """(18-way log-probs, Claude 5-way log-probs or None) for rows_all, in that order."""
    model.eval()
    order = sorted(rows_all, key=lambda i: -len(ids[i]))
    out, out5 = {}, {}
    for b in range(0, len(order), batch):
        rows = order[b:b + batch]
        x, m = collate(ids, rows, pad, device)
        with torch.autocast('cuda', dtype=torch.float16):
            logits, aux = model(x, m)
        out.update(zip(rows, torch.log_softmax(logits.float(), -1).cpu().numpy()))
        if aux is not None:
            out5.update(zip(rows, torch.log_softmax(aux.float(), -1).cpu().numpy()))
    model.train()
    return np.stack([out[i] for i in rows_all]), (np.stack([out5[i] for i in rows_all]) if out5 else None)


def run_queue(rank, queue):
    ctx = mp.get_context('spawn')
    for job_spec in queue.split(';'):
        p = ctx.Process(target=worker, args=(rank, job_spec))
        p.start()
        p.join()
        print(f'gpu {rank}: job {job_spec} exit code {p.exitcode}', flush=True)


if __name__ == '__main__':
    import threading
    # Fold 0 with the Claude aux head (+ API passages), against the plain fold-0 runs (q8 0.485, Gemma 0.472)
    queues = os.environ.get('NTL_JOBS', '0|claude_aux=1,0|backbone=gemma|claude_aux=1').split(',')
    assert torch.cuda.device_count() >= len(queues), 'one GPU per queue'
    threads = [threading.Thread(target=run_queue, args=(r, q)) for r, q in enumerate(queues)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('all jobs done', flush=True)
