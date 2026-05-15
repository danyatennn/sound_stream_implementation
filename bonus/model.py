import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel


class TTSModel(nn.Module):
    def __init__(
        self,
        lm_name="HuggingFaceTB/SmolLM2-135M",
        audio_vocab=1024,
        use_lora=True,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
    ):
        super().__init__()
        self.audio_vocab = audio_vocab
        self.boa = audio_vocab
        self.eoa = audio_vocab + 1
        self.pad = audio_vocab + 2
        self.audio_total = audio_vocab + 3

        self.backbone = AutoModel.from_pretrained(lm_name)
        hidden = self.backbone.config.hidden_size

        for p in self.backbone.parameters():
            p.requires_grad = False

        if use_lora:
            cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
            )
            self.backbone = get_peft_model(self.backbone, cfg)

        self.audio_embed = nn.Embedding(self.audio_total, hidden)
        self.audio_head = nn.Linear(hidden, self.audio_total - 1, bias=False)

    def _embed_text(self, text_ids):
        if hasattr(self.backbone, "get_input_embeddings"):
            emb = self.backbone.get_input_embeddings()
        else:
            emb = self.backbone.base_model.get_input_embeddings()
        return emb(text_ids)

    def forward(self, text_ids, audio_ids, text_mask, audio_mask):
        text_emb = self._embed_text(text_ids)
        audio_emb = self.audio_embed(audio_ids).to(dtype=text_emb.dtype)
        inputs_embeds = torch.cat([text_emb, audio_emb], dim=1)
        attention_mask = torch.cat([text_mask, audio_mask], dim=1).long()
        out = self.backbone(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        h = out.last_hidden_state
        audio_h = h[:, text_ids.size(1) :, :].to(dtype=self.audio_head.weight.dtype)
        logits = self.audio_head(audio_h)
        return logits

    @torch.no_grad()
    def generate(
        self,
        text_ids,
        text_mask,
        max_new_tokens=600,
        temperature=0.9,
        top_k=50,
    ):
        device = text_ids.device
        B = text_ids.size(0)
        audio_ids = torch.full((B, 1), self.boa, dtype=torch.long, device=device)
        audio_mask = torch.ones((B, 1), dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        for _ in range(max_new_tokens):
            logits = self.forward(text_ids, audio_ids, text_mask, audio_mask.float())
            next_logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(next_logits, top_k)
                thresh = v[:, -1:].expand_as(next_logits)
                next_logits = torch.where(
                    next_logits < thresh,
                    torch.full_like(next_logits, float("-inf")),
                    next_logits,
                )
            probs = torch.softmax(next_logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            nxt = nxt.squeeze(-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad), nxt)
            audio_ids = torch.cat([audio_ids, nxt.unsqueeze(-1)], dim=1)
            audio_mask = torch.cat(
                [audio_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1
            )
            finished = finished | (nxt == self.eoa)
            if finished.all():
                break
        return audio_ids
