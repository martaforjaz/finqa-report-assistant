"""Outcome-reward GRPO on operand actions of a frozen FinQANet decoder.

The recurrent policy follows its *chosen* inputs (including sampled operands).
Operation and closing-token scores come only from the frozen model. The compact
option list retains the official model's mask, IDs, and original order.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class OperandPolicy(nn.Module):
    """A zero-initialized residual bilinear score on decoder and pointer states."""
    def __init__(self, hidden_size=768, rank=16):
        super().__init__()
        self.query = nn.Linear(hidden_size, rank, bias=False)
        self.key = nn.Linear(hidden_size, rank, bias=False)
        nn.init.zeros_(self.query.weight)

    def forward(self, queries, options):
        q = self.query(F.layer_norm(queries.float(), (queries.size(-1),)))
        k = self.key(F.layer_norm(options.float(), (options.size(-1),)))
        return (k * q.unsqueeze(1)).sum(-1) / q.shape[-1]**0.5


@dataclass
class RolloutTrace:
    group_size: int
    temperature: float
    states: list
    initial_scores: torch.Tensor | None = None


def attend(values, query, valid=None):
    scores = torch.bmm(values, query.transpose(1, 2))
    if valid is not None:
        scores = scores.masked_fill(~valid.unsqueeze(-1), -1e4)
    return torch.bmm(scores.softmax(1).transpose(1, 2), values)


@torch.no_grad()
def rollout(model, batch, policy=None, group_size=1, sample=False, temperature=1.0, return_scores=False):
    """Return generated full-vocabulary token IDs and detached operand decisions.

    Rows are repeated consecutively for each question. Returned programs stop at EOF.
    Greedy prediction does not construct a training trace. No gold programs, numbers,
    operations or outputs are given to the decoder.
    """
    if temperature <= 0 or group_size < 1:
        raise ValueError("Temperature and group size must be positive")
    if model.training:
        raise ValueError("Put frozen FinQANet into evaluation mode before rollout")
    device = model.reserved_ind.device
    def tensor(attr):
        return torch.as_tensor([getattr(row[0],attr) for row in batch],device=device)

    ix, attention = tensor('input_ids'), tensor('input_mask')
    segments, choice_mask = tensor('segment_ids'), tensor('option_mask').bool()
    # Retain all actual tokens through the longest input. BERT masking makes
    # trailing padding invisible. Only number positions need pointer vectors.
    length = int(attention.sum(1).max())
    ix, attention, segments = ix[:, :length], attention[:, :length], segments[:, :length]
    r = model.reserved_token_size
    valid_lists = [row.nonzero().flatten() for row in choice_mask[:,:r+length]]
    indices = nn.utils.rnn.pad_sequence(valid_lists, batch_first=True, padding_value=-1)
    padding = indices < 0
    indices = indices.clamp_min(0)
    b = len(batch)*group_size
    def repeat(x):
        return x.repeat_interleave(group_size,dim=0)
    history_steps = []
    decisions = []
    initial_scores = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
        bert = model.bert(input_ids=ix,attention_mask=attention,token_type_ids=segments).last_hidden_state
        seq = model.seq_dropout(model.seq_prj(bert))
        vocab = model.reserved_token_embedding(model.reserved_ind).expand(len(batch),-1,-1)
        all_opts = torch.cat([vocab, seq],dim=1)
        initial = repeat(all_opts.gather(1,indices.unsqueeze(-1).expand(-1,-1,model.hidden_size)))
        seq, indices, padding = repeat(seq), repeat(indices), repeat(padding)
        valid = repeat(attention.bool())
        state = model.reserved_token_embedding(model.reserved_go).expand(b,1,-1)
        history = state
        h = torch.zeros(1,b,model.hidden_size,device=device)
        c = torch.zeros_like(h)
        options = initial
        ended = torch.zeros(b,dtype=torch.bool,device=device)
        close_id = model.op_list.index(')')
        for step in range(model.program_length):
            phase = step % 4
            hist = attend(history,model.decoder_history_attn_prj(state))
            question = attend(seq,model.question_attn_prj(state),valid)
            summary = attend(seq,model.question_summary_attn_prj(state),valid)
            cat = torch.cat([hist,question,state],dim=-1)
            decoder_query = model.input_embeddings_layernorm(model.input_embeddings_prj(cat))
            opt = model.option_embeddings_prj(torch.cat([options,options*summary],dim=-1))
            raw = torch.bmm(opt,decoder_query.transpose(1,2)).squeeze(-1).float()
            if phase in (1,2):
                allowed = (~padding) & (indices >= model.op_list_size)
            elif phase == 3:
                allowed = (~padding) & (indices == close_id)
            else:
                allowed = (~padding) & (indices < model.op_list_size)
            raw = raw.masked_fill(~allowed,-1e8)
            if phase in (1,2):
                q = decoder_query.squeeze(1)
                with torch.autocast(device.type, enabled=False):
                    logits = raw if policy is None else raw+policy(q,opt)
                    logp = (logits/temperature).log_softmax(-1)
                action = torch.multinomial(logp.exp(),1) if sample else logits.argmax(-1,keepdim=True)
                if sample:
                    history_steps.append((q,opt,raw,action,logp.gather(1,action).squeeze(1),~ended))
            else:
                logits = raw
                action = raw.argmax(-1,keepdim=True)
            if return_scores and step < 3:
                full = raw.new_full((b, choice_mask.shape[1]), -1e8)
                full.scatter_reduce_(1, indices, logits, reduce="amax")
                initial_scores.append(full)
            token_id = indices.gather(1,action).squeeze(1)
            decisions.append(token_id)
            if phase==0:
                ended=ended | (token_id==0)
                if ended.all(): break
            if phase==3:
                refid=(model.op_list+model.const_list).index('#'+str(step//4))
                # The released generator refreshes this step's reference against
                # the original (rather than cumulatively overwritten) options.
                options=torch.where((indices==refid).unsqueeze(-1),model.decoder_step_proj(cat),initial)
            recurrent_input=opt.gather(1,action.unsqueeze(-1).expand(-1,1,model.hidden_size))
            state,(h,c)=model.rnn(recurrent_input,(h,c))
            history=torch.cat([history,recurrent_input],dim=1)
    ids=torch.stack(decisions,dim=1).tolist()
    ids=[row[:row.index(0)+1] if 0 in row else row for row in ids]
    scores = torch.stack(initial_scores, dim=1).cpu() if return_scores else None
    if return_scores and not sample:
        return ids,scores
    return ids,RolloutTrace(group_size,temperature,history_steps,scores)


def grpo_update(policy,optimizer,trace,rewards,*,clip=0.2,beta=0.02,updates=2):
    """Normalize execution rewards within each group; update operand actions only."""
    if not trace.states:
        return dict(reward=sum(rewards)/len(rewards),active_groups=0)
    device=next(policy.parameters()).device
    r=torch.tensor(rewards,dtype=torch.float32,device=device).reshape(-1,trace.group_size)
    sd=r.std(dim=1,unbiased=False,keepdim=True)
    adv=((r-r.mean(dim=1,keepdim=True))/(sd+1e-6)).flatten()
    active_groups=int((sd>0).sum())
    if active_groups:
        lengths=torch.stack([s[-1] for s in trace.states]).sum(0).clamp_min(1)
        for _ in range(updates):
            terms=[]
            for q,opt,ref,action,old,valid in trace.states:
                lp=((ref+policy(q,opt))/trace.temperature).log_softmax(-1)
                lp_ref=(ref/trace.temperature).log_softmax(-1)
                ratio=(lp.gather(1,action).squeeze(1)-old).exp()
                gain=torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
                kl=(lp.exp()*(lp-lp_ref)).sum(-1)
                terms.append((((-gain+beta*kl)*valid)/lengths).mean())
            optimizer.zero_grad(set_to_none=True)
            torch.stack(terms).sum().backward()
            nn.utils.clip_grad_norm_(policy.parameters(),1.0)
            optimizer.step()
    return dict(reward=r.mean().item(),active_groups=active_groups)
