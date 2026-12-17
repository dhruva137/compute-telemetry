"""Tokenise WikiText-2 (train split) with the GPT-2 tokenizer and save a flat uint16 token array."""
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
ids = tok("\n".join(ds["text"]))["input_ids"]
np.save("../data/wikitext2_train_gpt2.npy", np.array(ids, dtype=np.uint16))
print(len(ids))
