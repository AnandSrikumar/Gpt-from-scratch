from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizers import decoders, trainers
import torch


def text_to_token_ids(text, tokenizer: Tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded.ids).unsqueeze(0) # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0) # remove batch dimension
    return tokenizer.decode(flat.tolist(), skip_special_tokens=False)


def tokenize_corpus(corpus: list[str], 
                    tokenizer: Tokenizer,
                    split: str, 
                    save_path: str):
    output_dir = Path(save_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.bin"
    eot_id = tokenizer.token_to_id("<|endoftext|>")
    if eot_id is None:
        raise ValueError("EOT token not found")
    with output_path.open("wb") as fp:
        for text in corpus:
            token_ids = text_to_token_ids(text, tokenizer)
            token_ids = token_ids.squeeze(0).tolist()
            token_ids.append(eot_id)
            np.asarray(token_ids, dtype="<u2").tofile(fp)
    print(f"Saved {split} tokens to {output_path}")

def train_tokenizer(corpus: list[str], vocab_size: int, save_path: str):
    tokenizer = Tokenizer(models.BPE())    
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
        ],
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)
    tokenizer.save(f"{save_path}tokenizer.json")
    return tokenizer