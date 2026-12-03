import torch
from torch.utils.data import Dataset
from datasets import load_from_disk
from tokenizers import Tokenizer

DATA_DIR = r"D:\wmt14_processed"

class WMT14Dataset(Dataset):
    def __init__(self, split:str, data_dir = DATA_DIR):
        self.ds = load_from_disk(fr"{data_dir}\{split}")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        item = self.ds[index]
        return (
            torch.tensor(item["src_ids"], dtype=torch.long),
            torch.tensor(item["tgt_ids"], dtype=torch.long)
        )

def load_wmt14(data_dir:str = DATA_DIR):
    tokenizer = Tokenizer.from_file(fr"{data_dir}\bpe_37k.json")
    train_dataset = WMT14Dataset(split="train", data_dir=data_dir)
    val_dataset = WMT14Dataset(split="validation", data_dir=data_dir)
    test_dataset = WMT14Dataset(split="test", data_dir=data_dir)
    return train_dataset, val_dataset, test_dataset, tokenizer

if __name__ == "__main__":
    train_dataset, val_dataset, test_dataset, tokenizer = load_wmt14()
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")