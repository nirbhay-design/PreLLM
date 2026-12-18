from pathlib import Path
from typing import Iterable, Iterator, List, Optional
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
]

print(SPECIAL_TOKENS)

def iter_parquet_texts(
    parquet_files: List[str],
    text_column: str = "text",
    max_docs: Optional[int] = None,
    batch_size: int = 1024
):
    """Streams non-empty text strings from one or more local Parquet files."""
    yielded = 0
    for file_path in parquet_files:
        pf = pq.ParquetFile(file_path)
        for batch in pf.iter_batches(batch_size=batch_size, columns=[text_column]):
            for text in batch[text_column].to_pylist():
                if isinstance(text, str) and text.strip():
                    yield text
                    yielded += 1
                    if max_docs is not None and yielded >= max_docs:
                        return

def train_bpe(
    texts: Iterable[str],
    save_dir: str = "tokenizer_32k",
    vocab_size: int = 32768,
    min_frequency: int = 2,
):
    """Trains a Byte-Level BPE tokenizer from scratch and saves tokenizer.json."""
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    tokenizer_file = out_path / "tokenizer.json"
    tok.save(str(tokenizer_file))
    print(f"Saved tokenizer (vocab_size={tok.get_vocab_size()}) -> {tokenizer_file}")
    return tok

def encode_text(tok: Tokenizer, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if add_bos:
        bos_id = tok.token_to_id("<|bos|>")
        ids = [bos_id] + ids
    if add_eos:
        eos_id = tok.token_to_id("<|eos|>")
        ids = ids + [eos_id]
    return ids

def decode_ids(tok: Tokenizer, ids: List[int], skip_special_tokens: bool = True) -> str:
    if skip_special_tokens:
        special_ids = {
            tok.token_to_id(sp) for sp in SPECIAL_TOKENS if tok.token_to_id(sp) is not None
        }
        ids = [i for i in ids if i not in special_ids]
    return tok.decode(ids, skip_special_tokens=False)


if __name__ == "__main__":
    parquet_files = [
        "dataset/sample/10BT/000_00000.parquet",
    ]

    # text_data = list(iter_parquet_texts(parquet_files, text_column="text", max_docs=500_000))
    # print(f"Collected {len(text_data)} text entries from Parquet files")

    # print(text_data[0])

    # train_bpe(
    #     texts=iter_parquet_texts(parquet_files, text_column="text", max_docs=150_000),
    #     save_dir="tokenizer_32k",
    #     vocab_size=32768,
    #     min_frequency=2,
    # )

    tok = Tokenizer.from_file("tokenizer_32k/tokenizer.json")
    sample = "Hi, I am nirbhay sharma and I like to boss around in the park!"
    encoded = encode_text(tok, sample, add_bos=True, add_eos=True)
    decoded = decode_ids(tok, encoded, skip_special_tokens=True)

    print(encoded)
    print(decoded)