#!/usr/bin/env python3
"""Per-token probability changes on the fixed 64-trajectory OPD set.

For every response token of every frozen trajectory, evaluate the teacher and a
set of student checkpoints on the *same* token sequence and record

    H_T, p_T(y), teacher top-1 / top-5
    H_S, p_S(y), p_S(teacher top-1), teacher-top5 student mass
    KL(p_S || p_T), top-1 agreement

The trajectory tokens are the ones used by the fixed-trajectory dh_neg /
dh_pos / all-token runs (response truncated to the training length, 8192).
The resulting dump is consumed by
``scripts/eval/summarize_fixedtraj_token_probabilities.py``.

The forward pass keeps only the final hidden state and streams the LM head in
position chunks, so peak GPU memory stays small even with all checkpoints
loaded.

Example:
  CUDA_VISIBLE_DEVICES=0 python scripts/eval/analyze_fixedtraj_token_probabilities.py \
    --out outputs/analysis/dhneg_fixed_prob_20261117/stats_early.pt \
    --teacher /workspace/models/models/teacher \
    --model base=/workspace/models/models/student \
    --model dhneg30=outputs/.../merged/global_step_30 \
    --model baseline40=outputs/...-k500.../eval_all_steps/merged/global_step_40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_model(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--model must be name=path")
    name, path = value.split("=", 1)
    return name, path


def load_model(path: str, device: str) -> AutoModelForCausalLM:
    if Path(path).exists():
        path = str(Path(path).resolve())
    return AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": device},
        trust_remote_code=True,
    ).eval()


@torch.inference_mode()
def response_hidden(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    prompt_len: int, n_resp: int) -> torch.Tensor:
    out = model.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=False,
    )
    # hidden state at position p-1 predicts token p; response token i sits at
    # absolute position prompt_len + i.
    return out.last_hidden_state[0, prompt_len - 1: prompt_len - 1 + n_resp].detach()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="outputs/analysis/dapo_state_pool_20261103_114612/selection_k500/selected_64_train.parquet")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--model", action="append", type=parse_model, default=[],
                    help="name=path student checkpoint (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-response-length", type=int, default=8192,
                    help="Same response truncation as the fixed-trajectory training runs.")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tokenizer", default="/workspace/models/models/student")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if args.limit is not None:
        df = df.iloc[: args.limit]
    log(f"trajectories: {len(df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    teacher = load_model(args.teacher, args.device)
    students = [(name, load_model(path, args.device)) for name, path in args.model]
    log("loaded models: teacher + " + ", ".join(name for name, _ in students))

    all_names = ["teacher"] + [name for name, _ in students]
    # Per-model per-token columns; teacher also gets the same H_S/p_S_y slots
    # filled by its own distribution for convenient bookkeeping.
    per_model: dict[str, dict[str, list[torch.Tensor]]] = {
        name: {
            "H_S": [], "p_S_y": [], "p_S_top1T": [], "p_S_top1S": [],
            "top1_agree": [], "top5T_mass_S": [], "kl_ST": [], "kl_TS": [],
        }
        for name in all_names
    }
    meta = {
        "traj": [], "token_pos": [], "rel_pos": [], "token_id": [],
        "correct": [], "question_index": [], "prompt_len": [], "response_len": [],
    }
    meta_str = {"source": [], "traj_id": []}
    teacher_meta = {
        "H_T": [], "p_T_y": [], "teacher_top1_id": [], "teacher_top1_prob": [],
        "teacher_top5_id": [], "teacher_top5_prob": [],
        "teacher_top5_contains_y": [],
    }

    t0 = time.time()
    for ti, row in df.iterrows():
        prompt_ids = [int(x) for x in row.fixed_prompt_ids]
        response_ids = [int(x) for x in row.fixed_response_ids][: args.max_response_length]
        n_resp = len(response_ids)
        if n_resp == 0:
            continue
        input_ids = torch.tensor([prompt_ids + response_ids], dtype=torch.long, device=args.device)
        attention_mask = torch.ones_like(input_ids)
        y = torch.tensor(response_ids, dtype=torch.long, device=args.device)

        h = {"teacher": response_hidden(teacher, input_ids, attention_mask, len(prompt_ids), n_resp)}
        for name, model in students:
            h[name] = response_hidden(model, input_ids, attention_mask, len(prompt_ids), n_resp)

        for start in range(0, n_resp, args.chunk_size):
            with torch.inference_mode():
                end = min(start + args.chunk_size, n_resp)
                yc = y[start:end]
                log_t = F.log_softmax(teacher.lm_head(h["teacher"][start:end]).float(), dim=-1)
                p_t = log_t.exp()
                h_tok = -(p_t * log_t).sum(-1)
                p_t_y = p_t.gather(1, yc[:, None]).squeeze(1)
                top1_logp, top1_id = log_t.max(dim=-1)
                top1_prob = top1_logp.exp()
                top5_logp, top5_id = log_t.topk(5, dim=-1)
                top5_prob = top5_logp.exp()
                top5_contains_y = (top5_id == yc[:, None]).any(dim=-1)

                teacher_meta["H_T"].append(h_tok.cpu())
                teacher_meta["p_T_y"].append(p_t_y.cpu())
                teacher_meta["teacher_top1_id"].append(top1_id.cpu().to(torch.int32))
                teacher_meta["teacher_top1_prob"].append(top1_prob.cpu())
                teacher_meta["teacher_top5_id"].append(top5_id.cpu().to(torch.int32))
                teacher_meta["teacher_top5_prob"].append(top5_prob.cpu())
                teacher_meta["teacher_top5_contains_y"].append(top5_contains_y.cpu())

                for name, model in [("teacher", teacher)] + students:
                    log_s = F.log_softmax(model.lm_head(h[name][start:end]).float(), dim=-1)
                    p_s = log_s.exp()
                    s_tok = -(p_s * log_s).sum(-1)
                    p_s_y = p_s.gather(1, yc[:, None]).squeeze(1)
                    p_s_top1t = p_s.gather(1, top1_id[:, None]).squeeze(1)
                    top1s_logp, top1s_id = log_s.max(dim=-1)
                    top1_agree = top1s_id == top1_id
                    top5t_mass = p_s.gather(1, top5_id).sum(dim=-1)
                    kl_st = (p_s * (log_s - log_t)).sum(dim=-1)
                    kl_ts = (p_t * (log_t - log_s)).sum(dim=-1)

                    per_model[name]["H_S"].append(s_tok.cpu())
                    per_model[name]["p_S_y"].append(p_s_y.cpu())
                    per_model[name]["p_S_top1T"].append(p_s_top1t.cpu())
                    per_model[name]["p_S_top1S"].append(top1s_logp.exp().cpu())
                    per_model[name]["top1_agree"].append(top1_agree.cpu())
                    per_model[name]["top5T_mass_S"].append(top5t_mass.cpu())
                    per_model[name]["kl_ST"].append(kl_st.cpu())
                    per_model[name]["kl_TS"].append(kl_ts.cpu())
                    del p_s, log_s

                del log_t, p_t
                torch.cuda.empty_cache()

        meta["traj"].append(torch.full((n_resp,), ti, dtype=torch.int32))
        meta["token_pos"].append(torch.arange(n_resp, dtype=torch.int32))
        meta["rel_pos"].append(torch.linspace(0, 1, n_resp, dtype=torch.float32))
        meta["token_id"].append(torch.tensor(response_ids, dtype=torch.int32))
        meta["correct"].append(torch.full((n_resp,), float(row.extra_info.get("score", 0.0)), dtype=torch.float32))
        meta_str["source"].extend([str(row.extra_info.get("source", ""))] * n_resp)
        meta_str["traj_id"].extend([str(row.extra_info.get("traj_id", ""))] * n_resp)
        meta["question_index"].append(torch.full((n_resp,), int(row.extra_info.get("question_index", -1)), dtype=torch.int32))
        meta["prompt_len"].append(torch.full((n_resp,), len(prompt_ids), dtype=torch.int32))
        meta["response_len"].append(torch.full((n_resp,), n_resp, dtype=torch.int32))

        del h
        torch.cuda.empty_cache()
        if (ti + 1) % 8 == 0 or ti == len(df) - 1:
            log(f"trajectory {ti + 1}/{len(df)}  elapsed={time.time() - t0:.1f}s  "
                f"gpu={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    def cat(d):
        return {k: torch.cat(v) for k, v in d.items()}

    out = {
        "meta": cat(meta),
        "meta_str": {k: v for k, v in meta_str.items()},
        "teacher": cat(teacher_meta),
        "models": {name: cat(cols) for name, cols in per_model.items()},
        "config": {
            "data": str(args.data),
            "teacher": args.teacher,
            "models": {name: path for name, path in args.model},
            "max_response_length": args.max_response_length,
            "n_trajectories": len(df),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    log(f"saved {args.out}  tokens={out['meta']['traj'].numel()}  "
        f"size={Path(args.out).stat().st_size/1e6:.1f}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
