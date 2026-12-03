import os
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.processors import TemplateProcessing

def load_local_pairs(src_path,tgt_path):                   
    with open(src_path, "r", encoding="utf-8") as f_src, \
         open(tgt_path, "r", encoding="utf-8") as f_tgt:                                  
        return [(s.strip(), t.strip()) for s, t in zip(f_src, f_tgt)]     

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = ByteLevelDecoder()
trainer = BpeTrainer(
    vocab_size=37000,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
)

tokenizer.train(["train.en", "train.de"],trainer)

bos_id = tokenizer.token_to_id("[BOS]")
eos_id = tokenizer.token_to_id("[EOS]")
tokenizer.post_processor = TemplateProcessing(
    single="[BOS] $A [EOS]",
    special_tokens=[("[BOS]", bos_id),("[EOS]", eos_id)],
)

tokenizer.save("wmt_shared_bpe.json")

class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len = 5000):
        self.samples = []
        for src_text, tgt_text in pairs:
            src_ids = tokenizer.encode(src_text).ids
            tgt_ids = tokenizer.encoder(tgt_text).ids

        if len(src_ids) > 2:
            self.samples.append((src_ids, tgt_ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        src_ids, tgt_ids = self.samples[index]
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long)
        )


def prepare_datasets(save_path="wmt_shared_bpe.json", vocab_size=37000, max_len=5000):
    train_pairs, val_pairs, test_pairs = 
    if os.path.exists(save_path):
        tokenizer = Tokenizer.from_file(save_path)
    else:
        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        )
        tokenizer.train(["train.en", "train.de"], trainer)
        bos_id = tokenizer.token_to_id("[BOS]")
        eos_id = tokenizer.token_to_id("[EOS]")
        tokenizer.post_processor = TemplateProcessing(
            single="[BOS] $A [EOS]",
            special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
        )
        tokenizer.save(save_path)
    train_ds = TranslationDataset(train_pairs, tokenizer, max_len)
    val_ds = TranslationDataset(val_pairs, tokenizer, max_len)
    test_ds = TranslationDataset(test_pairs, tokenizer, max_len)
    return train_ds, val_ds, test_ds, tokenizer