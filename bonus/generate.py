import torch


def codes_to_audio(codec, codes, device):
    codes = codes.to(device).long().view(1, 1, -1)
    with torch.no_grad():
        out = codec.decode(audio_codes=codes)
    audio = out.audio_values if hasattr(out, "audio_values") else out[0]
    return audio.squeeze().detach().cpu().numpy()


def filter_audio_codes(audio_ids, boa, eoa, audio_vocab):
    seq = audio_ids.tolist()
    if seq and seq[0] == boa:
        seq = seq[1:]
    if eoa in seq:
        seq = seq[: seq.index(eoa)]
    seq = [c for c in seq if 0 <= c < audio_vocab]
    return seq


def synthesize(
    model,
    codec,
    tokenizer,
    text,
    device,
    max_new_tokens=600,
    temperature=0.9,
    top_k=50,
    max_text_len=128,
):
    model.eval()
    enc = tokenizer(
        text,
        max_length=max_text_len,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True,
    )
    text_ids = enc["input_ids"].to(device)
    text_mask = enc["attention_mask"].to(device).float()
    with torch.no_grad():
        out_ids = model.generate(
            text_ids,
            text_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )
    seq = filter_audio_codes(out_ids[0], model.boa, model.eoa, model.audio_vocab)
    if not seq:
        return None
    codes = torch.tensor(seq, dtype=torch.long)
    audio = codes_to_audio(codec, codes, device)
    return audio
