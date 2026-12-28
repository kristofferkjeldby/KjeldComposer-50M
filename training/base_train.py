"""
Training loop for the GPT in model.py on the KjeldComposer music corpus prepared by
prepare.py: AdamW, linear warmup then cosine decay of the learning rate, bfloat16
autocast on GPU, gradient clipping, early stopping on val loss, and console / eval /
checkpoint cadences measured in seconds.

Run prepare.py once first. Then:
    python -m training.base_train
    python -m training.base_train --debug            # also print gradient norms + weight-nudge
                                            # magnitude at every eval
    python -m training.base_train --patience 5       # allow more consecutive non-improving
                                            # evals before stopping early (default 5)
    python -m training.base_train --resume checkpoints/ckpt.safetensors
                                            # continue an existing checkpoint -- the lr
                                            # schedule is a pure function of absolute
                                            # step, so resuming continues the curve
    python -m training.base_train --smoke            # tiny model, few steps: checks the pipeline
                                            # end to end on any machine in ~a minute
    python -m training.base_train --init checkpoints/composer.safetensors --out_dir checkpoints_ft         --peak_lr 1e-4 --max_iters 1200 --micro_batch 2 --eval_iters 40
                                            # fine-tune a trained model on newly prepared
                                            # data (e.g. new tokens: the vocabulary grows,
                                            # old rows are kept, Next_s starts as Deg_s);
                                            # the step counter starts at 0

The model and its data:
  - ~50M parameters, block_size 4096 (~90 bars of music per window)
  - Context prefix: a random window usually starts mid-piece, after the piece's Key_,
    Time_, Tempo_ and Mode_ tokens. get_batch() prepends the key, time signature,
    tempo, mode and dynamic level in force at the window start, with their targets
    masked (-100) -- the model is told the key, it is not asked to predict it.
  - 10% of windows start exactly at a piece's <bos>, so the model learns how a piece
    begins (header + opening bars) at position 0, where generation starts.
  - besides ckpt.safetensors (latest weights) the best-val-loss weights are kept in best.safetensors:
    with ~109M (heavily augmented) tokens, overfitting is a real possibility here.

Training stops automatically once val loss has failed to improve for `--patience`
consecutive evals.
"""

import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

import checkpoint

from model import GPT, GPTConfig

sys.stdout.reconfigure(line_buffering=True)

parser = argparse.ArgumentParser()
parser.add_argument("--debug", action="store_true",
                    help="print gradient norms and weight-nudge magnitudes at every eval")
parser.add_argument("--patience", type=int, default=5,
                    help="stop training after this many consecutive evals with no "
                         "val loss improvement (early stopping against overfitting)")
parser.add_argument("--resume", type=str, default=None,
                    help="path to a checkpoint to resume from -- continues the step "
                         "counter, lr schedule, and best-val tracking")
parser.add_argument("--peak_lr", type=float, default=None,
                    help="override the peak learning rate below")
parser.add_argument("--out_dir", type=str, default=None,
                    help="override the checkpoint save directory below")
parser.add_argument("--smoke", action="store_true",
                    help="tiny model and a few steps, to test the pipeline locally")
parser.add_argument("--init", type=str, default=None,
                    help="fine-tune: start from this checkpoint's weights (fresh step counter)")
parser.add_argument("--max_iters", type=int, default=None)
parser.add_argument("--warmup_iters", type=int, default=None)
parser.add_argument("--eval_iters", type=int, default=None)
parser.add_argument("--micro_batch", type=int, default=None,
                    help="sequences per forward pass; batch_size / micro_batch passes are "
                         "accumulated into one step (same step size on a small GPU)")
parser.add_argument("--eval_seconds", type=int, default=None)
args = parser.parse_args()
DEBUG = args.debug

# ---- hyperparameters -------------------------------------------------------
# Sized for ~109M train tokens (2,242 pieces in up to 12 transpositions, from meta.json)
# on an RTX PRO 6000 Blackwell (98GB VRAM). The data is small and the 12 transpositions are
# not independent, so the model is kept modest (~50M) and early stopping on val loss --
# not max_iters -- is expected to end the run.
batch_size = 16          # 16 x 4096 = 65,536 tokens/step -> ~1,665 steps per epoch
block_size = 4096        # ~90 bars of context
n_layer = 12
n_head = 9               # head_dim 64
n_embd = 576
dropout = 0.1            # little data and many passes over it
piece_start_frac = 0.1   # share of windows that start at a piece's <bos> (see get_batch)
tied = True

max_iters = 19400        # ~11.7 epochs of 109,098,033 train tokens
                         # / (16 x 4096); an upper bound -- early stopping ends the run
warmup_iters = 200
peak_lr = args.peak_lr if args.peak_lr is not None else 6e-4
                         # GPT-3 paper's value for its smallest (125M) models; ~50M can
                         # take at least that
min_lr = peak_lr / 10
weight_decay = 0.1
# Three independent cadences, in seconds, sized for a run of about an hour:
console_interval_seconds = 30
eval_interval_seconds = 150
checkpoint_interval_seconds = 600
eval_iters = 50          # 50 x 16 x 4096 = 3.3M tokens sampled per eval -- several times
                         # the whole val set, so the val estimate is not noisy

if args.max_iters is not None:
    max_iters = args.max_iters
if args.warmup_iters is not None:
    warmup_iters = args.warmup_iters
if args.eval_iters is not None:
    eval_iters = args.eval_iters
if args.eval_seconds is not None:
    eval_interval_seconds = args.eval_seconds
micro_batch = args.micro_batch or batch_size
assert batch_size % micro_batch == 0
grad_accum = batch_size // micro_batch
out_dir = args.out_dir if args.out_dir is not None else "checkpoints"
data_dir = os.path.join("data", "bin")

if args.smoke:
    batch_size, block_size, n_layer, n_head, n_embd = 4, 256, 2, 2, 64
    max_iters, warmup_iters, eval_iters = 60, 10, 5
    console_interval_seconds, eval_interval_seconds, checkpoint_interval_seconds = 2, 5, 10
    out_dir = args.out_dir if args.out_dir is not None else "checkpoints_smoke"
# -----------------------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1337)

autocast_ctx = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" \
    else contextlib.nullcontext()


def get_lr(it):
    if it < warmup_iters:
        return peak_lr * (it + 1) / warmup_iters
    if it > max_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0 over the decay window
    return min_lr + coeff * (peak_lr - min_lr)


class Split:
    """
    One memmapped token file plus the positions of the tokens get_batch() needs to
    rebuild context: every <bos> (piece start), every Key_, Time_, Tempo_, Mode_ token,
    and every dynamic level (Dyn_ppp..fff; sf/fp are accents, not a level).
    """

    def __init__(self, path, meta):
        self.ids = np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r")
        itos = meta["itos"]
        key_ids = [i for i, t in enumerate(itos) if t.startswith("Key_")]
        time_ids = [i for i, t in enumerate(itos) if t.startswith("Time_")]
        tempo_ids = [i for i, t in enumerate(itos) if t.startswith("Tempo_")]
        mode_ids = [i for i, t in enumerate(itos) if t.startswith("Mode_")]
        dyn_ids = [i for i, t in enumerate(itos) if t.startswith("Dyn_") and t not in ("Dyn_sf", "Dyn_fp")]
        arr = np.asarray(self.ids)
        self.bos_pos = np.flatnonzero(arr == meta["bos_id"])
        self.piece_starts = self.bos_pos[self.bos_pos < len(arr) - block_size - 1]
        self.key_pos = np.flatnonzero(np.isin(arr, key_ids))
        self.time_pos = np.flatnonzero(np.isin(arr, time_ids))
        self.tempo_pos = np.flatnonzero(np.isin(arr, tempo_ids))
        self.mode_pos = np.flatnonzero(np.isin(arr, mode_ids))
        self.dyn_pos = np.flatnonzero(np.isin(arr, dyn_ids))

    def __len__(self):
        return len(self.ids)

    def context(self, i):
        """Key_, Time_, Tempo_, Mode_ and dynamic level in force at position i (each only if it
        comes before i in the same piece), in that order."""
        b = np.searchsorted(self.bos_pos, i, side="right") - 1      # last <bos> at or before i
        piece_start = self.bos_pos[b] if b >= 0 else -1
        prefix = []
        for pos in (self.key_pos, self.time_pos, self.tempo_pos, self.mode_pos, self.dyn_pos):
            k = np.searchsorted(pos, i) - 1                          # last one strictly before i
            if k >= 0 and pos[k] > piece_start:
                prefix.append(int(self.ids[pos[k]]))
        return prefix


def load_data():
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    train = Split(os.path.join(data_dir, "train.bin"), meta)
    val = Split(os.path.join(data_dir, "val.bin"), meta)
    return train, val, meta


def get_batch(split, train, val):
    data = train if split == "train" else val
    # Pick micro_batch random starting points. Each window is [Key_, Time_, Tempo_, Mode_, Dyn_] context (when
    # the window starts after them in its piece) followed by block_size - len(prefix)
    # real tokens; targets are the same tokens shifted by one, with the prefix masked.
    n_seq = micro_batch
    ix = torch.randint(len(data) - block_size - 1, (n_seq,)).tolist()
    # A share of windows starts exactly at a piece's <bos>: otherwise position 0 only
    # ever holds a (masked) prefix token, the model never learns to begin a piece, and
    # generation -- which starts with <bos> at position 0 -- starts from noise.
    starts = torch.rand(n_seq) < piece_start_frac
    for k in torch.nonzero(starts).flatten().tolist():
        ix[k] = int(data.piece_starts[torch.randint(len(data.piece_starts), (1,))])
    xs, ys = [], []
    for i in ix:
        prefix = data.context(i)
        n = block_size - len(prefix)
        chunk = data.ids[i:i + n + 1].astype(np.int64)
        xs.append(np.concatenate([np.array(prefix, dtype=np.int64), chunk[:-1]]))
        ys.append(np.concatenate([np.full(len(prefix), -100, dtype=np.int64), chunk[1:]]))
    x = torch.from_numpy(np.stack(xs))
    y = torch.from_numpy(np.stack(ys))
    return x.to(device), y.to(device)


def grad_norm(params):
    """L2 norm of gradients across a group of parameters (None if none have grads yet)."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return None
    return torch.sqrt(sum((g ** 2).sum() for g in grads)).item()


@torch.no_grad()
def estimate_loss(model, train, val):
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for i in range(eval_iters):
            x, y = get_batch(split, train, val)
            with autocast_ctx:
                _, loss = model(x, y)
            losses[i] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    print(f"device: {device}  patience: {args.patience} evals")
    train, val, meta = load_data()
    vocab_size = meta["vocab_size"]
    tokens_per_step = batch_size * block_size
    print(f"data: {len(train):,} train tokens, {len(val):,} val tokens, vocab_size={vocab_size}")
    print(f"hyperparams: n_layer={n_layer} n_head={n_head} n_embd={n_embd} block_size={block_size} "
          f"batch_size={batch_size} (micro {micro_batch} x {grad_accum}) tied={tied} weight_decay={weight_decay} dropout={dropout}")
    print(f"lr schedule: warmup_iters={warmup_iters} peak_lr={peak_lr:.2e} min_lr={min_lr:.2e} "
          f"max_iters={max_iters} (~{max_iters * tokens_per_step / len(train):.1f} epochs)")
    print(f"console every ~{console_interval_seconds}s, eval every ~{eval_interval_seconds}s, "
          f"checkpoint every ~{checkpoint_interval_seconds}s ({tokens_per_step:,} tokens/step)")

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        dropout=dropout,
        tied=tied,
    )
    model = GPT(config).to(device)

    start_it = 0
    best_val_loss = float("inf")
    best_iter = 0
    ckpt = None
    if args.init:
        init = checkpoint.load(args.init, device)
        sd, own = init["model"], model.state_dict()
        old_vocab = init.get("vocab") or meta["itos"][:init["config"].vocab_size]
        for name, w in sd.items():
            if w.shape != own[name].shape:        # embedding / head rows: vocabulary grew
                assert w.shape[1:] == own[name].shape[1:] and w.shape[0] < own[name].shape[0], name
                new = own[name].clone()
                new[:w.shape[0]] = w
                for i, tok in enumerate(meta["itos"]):
                    if i >= w.shape[0] and tok.startswith("Next_"):
                        new[i] = w[old_vocab.index("Deg_" + tok[5:])]   # a related start
                sd[name] = new
        model.load_state_dict(sd)
        print(f"fine-tuning from {args.init}: step {init['iter']}, best val {init.get('best_val_loss')}, "
              f"vocab {init['config'].vocab_size} -> {vocab_size}")
    if args.resume:
        ckpt = checkpoint.load(args.resume, device)
        model.load_state_dict(ckpt["model"])
        start_it = ckpt["iter"] + 1
        best_val_loss = ckpt["best_val_loss"]
        best_iter = ckpt["best_iter"]
        print(f"resumed from {args.resume}: step {ckpt['iter']}, val_loss {ckpt['val_loss']:.4f}, "
              f"best_val_loss {best_val_loss:.4f}@{best_iter}")
        # optimizer state (momentum/variance) isn't checkpointed, so AdamW restarts fresh
        # here -- a brief re-warmup of its adaptive estimates, not a correctness issue

    optimizer = torch.optim.AdamW(model.parameters(), lr=get_lr(start_it), weight_decay=weight_decay)

    watch = {
        "Whead": model.head.weight,
        "layer0.qkv_proj (Wq/Wk/Wv)": model.blocks[0].attn.qkv_proj.weight,
    }

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    last_console_time = t0
    last_eval_time = t0
    last_checkpoint_time = t0

    stale_evals = 0
    last_grad_norm = None
    last_train_loss = None
    last_val_loss = ckpt["val_loss"] if ckpt else None
    last_lr = get_lr(start_it)
    stopped_early = False

    def save_checkpoint(it, name="ckpt.safetensors"):
        checkpoint.save({
                "model": model.state_dict(),
                "config": config,
                "iter": it,
                "val_loss": last_val_loss,
                "best_val_loss": best_val_loss,
                "best_iter": best_iter,
                "vocab": meta["itos"],   # so generation never depends on a separate file
            },
            os.path.join(out_dir, name),
        )

    for it in range(start_it, max_iters + 1):
        now = time.time()
        elapsed = now - t0
        steps_this_run = it - start_it
        tok_per_sec = (steps_this_run * tokens_per_step) / elapsed if steps_this_run > 0 else 0.0

        due_for_eval = it == start_it or (now - last_eval_time) >= eval_interval_seconds
        due_for_checkpoint = it == start_it or (now - last_checkpoint_time) >= checkpoint_interval_seconds
        due_for_console = it == start_it or (now - last_console_time) >= console_interval_seconds

        if due_for_eval:
            last_eval_time = now
            losses = estimate_loss(model, train, val)
            last_train_loss = losses["train"]
            last_val_loss = losses["val"]
            train_ppl = math.exp(min(losses["train"], 20))
            val_ppl = math.exp(min(losses["val"], 20))

            improved = losses["val"] < best_val_loss
            if improved:
                best_val_loss = losses["val"]
                best_iter = it
                stale_evals = 0
                status = "* new best *"
                save_checkpoint(it, "best.safetensors")
            else:
                stale_evals += 1
                status = f"(no improvement: {stale_evals}/{args.patience})"

            print(
                f"[eval] step {it:6d}/{max_iters} | train loss {losses['train']:.4f} (ppl {train_ppl:6.2f}) | "
                f"val loss {losses['val']:.4f} (ppl {val_ppl:6.2f}) | best val {best_val_loss:.4f}@{best_iter} | "
                f"lr {last_lr:.2e} | grad_norm {f'{last_grad_norm:.2f}' if last_grad_norm else 'n/a'} | "
                f"{tok_per_sec:,.0f} tok/s | {elapsed:.0f}s elapsed | {status}"
            )

            if stale_evals >= args.patience:
                print(
                    f"val loss hasn't improved for {args.patience} consecutive evals -- stopping early "
                    f"at step {it} (best: val loss {best_val_loss:.4f} at step {best_iter})"
                )
                save_checkpoint(it)
                stopped_early = True
                break

        if due_for_checkpoint:
            last_checkpoint_time = now
            save_checkpoint(it)
            print(f"[checkpoint] saved at step {it} (val_loss {last_val_loss:.4f}, "
                  f"best {best_val_loss:.4f}@{best_iter})")

        if due_for_console and not due_for_eval:
            last_console_time = now
            train_loss_str = f"{last_train_loss:.4f}" if last_train_loss is not None else "n/a"
            print(
                f"[console] step {it:6d}/{max_iters} | train loss {train_loss_str} | "
                f"lr {last_lr:.2e} | grad_norm {f'{last_grad_norm:.2f}' if last_grad_norm else 'n/a'} | "
                f"{tok_per_sec:,.0f} tok/s | {elapsed:.0f}s elapsed"
            )
        elif due_for_console:
            last_console_time = now

        last_lr = get_lr(it)
        for param_group in optimizer.param_groups:
            param_group["lr"] = last_lr

        optimizer.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(grad_accum):
            x, y = get_batch("train", train, val)
            with autocast_ctx:
                _, loss = model(x, y)
            (loss / grad_accum).backward()
            tot += loss.item() / grad_accum
        last_train_loss = tot
        last_grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0).item()

        debug_this_step = DEBUG and due_for_eval
        if debug_this_step:
            print(f"  [debug] this batch's loss: {loss.item():.4f}")
            print("  [debug] gradient norms by weight group:")
            print(f"    tok_emb + pos_emb        {grad_norm([model.tok_emb.weight, model.pos_emb.weight]):.4f}")
            for i, block in enumerate(model.blocks):
                qkv = grad_norm([block.attn.qkv_proj.weight])
                wo = grad_norm([block.attn.out_proj.weight])
                mlp = grad_norm([block.mlp.fc.weight, block.mlp.proj.weight])
                print(f"    layer {i}: qkv_proj(Wq/Wk/Wv)={qkv:.4f}  out_proj(Wo)={wo:.4f}  mlp(W1/W2)={mlp:.4f}")
            print(f"    Whead                    {grad_norm([model.head.weight]):.4f}")
            before = {name: w.detach().clone() for name, w in watch.items()}

        optimizer.step()

        if debug_this_step:
            print("  [debug] weight nudge this step:")
            for name, w in watch.items():
                change = (w.detach() - before[name]).norm().item()
                print(f"    {name}: ||change|| = {change:.6f}")
            print("")

    if not stopped_early:
        save_checkpoint(it)

    total_elapsed = time.time() - t0
    reason = "early stopping (val loss rising)" if stopped_early else "max_iters reached"
    print(
        f"done in {total_elapsed:.0f}s ({reason}). "
        f"best checkpoint: step {best_iter}, val loss {best_val_loss:.4f}, "
        f"saved to {os.path.join(out_dir, 'best.safetensors')}"
    )


if __name__ == "__main__":
    main()
