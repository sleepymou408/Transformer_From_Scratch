import random
from functools import partial
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler

class Batch:
    def __init__(self, src, raw_tgt, pad_id=0):
        self.src = src
        self.src_mask = (src != pad_id).unsqueeze(1).unsqueeze(2)
        self.tgt =raw_tgt[:, :-1]
        self.tgt_y = raw_tgt[:, 1:]
        self.tgt_mask = self.make_tgt_mask(self.tgt, pad_id)
        self.ntokens = (self.tgt_y != pad_id).sum()

    @staticmethod
    def make_tgt_mask(tgt, pad_id): 
        T = tgt.size(1)
        tgt_pad_mask = (tgt != pad_id).unsqueeze(1).unsqueeze(2)
        causal_mask = torch.tril(torch.ones((1, T, T), device=tgt.device)).bool()
        return tgt_pad_mask & causal_mask

    def to(self, device, non_blocking=False):
        self.src = self.src.to(device, non_blocking=non_blocking)
        self.src_mask = self.src_mask.to(device, non_blocking=non_blocking)
        self.tgt = self.tgt.to(device, non_blocking=non_blocking)
        self.tgt_y = self.tgt_y.to(device, non_blocking=non_blocking)
        self.tgt_mask = self.tgt_mask.to(device, non_blocking=non_blocking)
        self.ntokens = self.ntokens.to(device, non_blocking=non_blocking)
        return self

    def pin_memory(self):
        self.src = self.src.pin_memory()
        self.tgt = self.tgt.pin_memory()
        self.tgt_y = self.tgt_y.pin_memory()
        self.src_mask = self.src_mask.pin_memory()
        self.tgt_mask = self.tgt_mask.pin_memory()
        self.ntokens = self.ntokens.pin_memory()
        return self

class TokenBatchSampler(Sampler):
    def __init__(self, lengths, max_tokens=4096, pool_size=20000, shuffle=True):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.pool_size = pool_size
        self.shuffle = shuffle
        self.batches = self._build_batches()

    def _build_batches(self):
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            random.shuffle(indices)
        batches = []
        for i in range(0,len(indices), self.pool_size):
            pool = indices[i : i + self.pool_size]
            pool.sort(key=lambda idx: self.lengths[idx])
            batch = []
            max_len = 0
            for idx in pool:
                cur_len = int(self.lengths[idx])
                new_max = max(max_len, cur_len)
                if batch and (len(batch) + 1) * new_max > self.max_tokens:
                    batches.append(batch)
                    batch = [idx]
                    max_len = cur_len
                else:
                    batch.append(idx)
                    max_len = new_max
            if batch:
                batches.append(batch)

        if self.shuffle:
            random.shuffle(batches)
        return batches

    def __iter__(self):
        if self.shuffle:
            self.batches = self._build_batches()
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)

def collate_batch(samples, pad_id=0)->Batch:
    src_list, tgt_list = zip(*samples)
    src_padded = pad_sequence(src_list, batch_first=True, padding_value=pad_id)
    raw_tgt_padded = pad_sequence(tgt_list, batch_first=True, padding_value=pad_id)
    return Batch(src_padded, raw_tgt_padded, pad_id=pad_id)

def create_dataloader(dataset, max_tokens=4096, shuffle=True, pad_id=0, num_workers=0, pin_memory=False):
    src_lens = dataset.ds.data.column("src_len").to_numpy()
    tgt_lens = dataset.ds.data.column("tgt_len").to_numpy()
    lengths = src_lens.clip(min=tgt_lens)
    sampler = TokenBatchSampler(lengths, max_tokens=max_tokens, shuffle=shuffle)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=partial(collate_batch, pad_id=pad_id), num_workers=num_workers, pin_memory=pin_memory)


if __name__ == "__main__":                                                                
        import sys, os                                                                        
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))          
        from data_loading import load_wmt14                                             
        from model.transformer import Transformer                                            
                                                                                              
        train_ds, val_ds, test_ds, tokenizer = load_wmt14()                                   
        pad_id = tokenizer.token_to_id("<pad>")                                               
                                                                                              
        # 先用验证集（3000条，秒启动）自检                                                    
        val_loader = create_dataloader(val_ds, max_tokens=1024, shuffle=False, pad_id=pad_id) 
        print("val_loader 总 batch 数:", len(val_loader))                                     
                                                                                              
        batch = next(iter(val_loader))                                                        
        print("src      :", batch.src.shape)                                                  
        print("tgt      :", batch.tgt.shape)                                                  
        print("tgt_y    :", batch.tgt_y.shape)                                                
        print("src_mask :", batch.src_mask.shape)                                             
        print("tgt_mask :", batch.tgt_mask.shape)                                             
        print("ntokens  :", batch.ntokens.item())                                             
        print("第 0 条样本的 tgt_mask 左上角 5x5:\n", batch.tgt_mask[0, 0, :5, :5].int())     
                                                                                              
        # 顺手喂进你的 Transformer 验一次前向传播！                                           
        model = Transformer(vocab_size=tokenizer.get_vocab_size())                            
        with torch.no_grad():                                                                 
            logits = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)              
        print("模型前向输出 logits shape:", logits.shape, "| 有无 NaN:",                      
        torch.isnan(logits).any().item())