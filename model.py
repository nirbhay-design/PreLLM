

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


def iter_parquet_texts(
    parquet_files: List[str],
    text_column: str = "text",
    max_docs: Optional[int] = None,
    batch_size: int = 1024,
) -> Iterator[str]:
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
) -> Tokenizer:
    """Trains a Byte-Level BPE tokenizer from scratch and saves tokenizer.json."""
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token="<|eos|>"))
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


def write_tokens_to_bin(
    parquet_files: List[str],
    tokenizer_path: str = "tokenizer_32k/tokenizer.json",
    out_bin: str = "./data/prepared/train.bin",
    text_column: str = "text",
    chunk_tokens: int = 5_000_000,
) -> Path:
    """Tokenizes local Parquet shards into a flat uint16 binary file separated by <|eos|>."""
    tok = Tokenizer.from_file(tokenizer_path)
    vocab_size = tok.get_vocab_size()
    assert vocab_size <= 65535, f"vocab_size={vocab_size} exceeds uint16 max (65535)"

    eos_id = tok.token_to_id("<|eos|>")
    assert eos_id is not None

    out_path = Path(out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token_buffer: List[int] = []
    total_tokens = 0

    with out_path.open("wb") as f_out:
        for file_path in parquet_files:
            pf = pq.ParquetFile(file_path)
            for batch in pf.iter_batches(batch_size=2048, columns=[text_column]):
                valid_texts = [
                    t for t in batch[text_column].to_pylist()
                    if isinstance(t, str) and t.strip()
                ]
                if not valid_texts:
                    continue

                encodings = tok.encode_batch(valid_texts)
                for enc in encodings:
                    token_buffer.extend(enc.ids)
                    token_buffer.append(eos_id)

                while len(token_buffer) >= chunk_tokens:
                    arr = np.asarray(token_buffer[:chunk_tokens], dtype=np.uint16)
                    f_out.write(arr.tobytes())
                    total_tokens += chunk_tokens
                    token_buffer = token_buffer[chunk_tokens:]
                    print(f"Wrote {total_tokens:,} tokens -> {out_path}")

        if token_buffer:
            arr = np.asarray(token_buffer, dtype=np.uint16)
            f_out.write(arr.tobytes())
            total_tokens += len(token_buffer)

    print(f"Done. Total tokens in {out_path}: {total_tokens:,} ({out_path.stat().st_size / 1e9:.2f} GB)")
    return out_path


if __name__ == "__main__":
    # Update this path to match where you saved 000_00000.parquet
    parquet_files = [
        "./data/fineweb_edu_sample/sample/10BT/000_00000.parquet",
    ]

    # 1. Train BPE tokenizer on up to 150,000 documents from your local shard
    train_bpe(
        texts=iter_parquet_texts(parquet_files, text_column="text", max_docs=150_000),
        save_dir="tokenizer_32k",
        vocab_size=32768,
        min_frequency=2,
    )

    # 2. Load saved tokenizer and run encode/decode sanity check
    tok = Tokenizer.from_file("tokenizer_32k/tokenizer.json")
    sample = "How does a decoder-only transformer predict the next token?"
    encoded = encode_text(tok, sample, add_bos=True, add_eos=True)
    decoded = decode_ids(tok, encoded, skip_special_tokens=True)
    print("Sample token count:", len(encoded))
    print("Round-trip decoded:", decoded)
    assert decoded == sample

    # 3. Pack the shard into a flat uint16 binary file for fast pretraining
    write_tokens_to_bin(
        parquet_files=parquet_files,
        tokenizer_path="tokenizer_32k/tokenizer.json",
        out_bin="./data/prepared/train.bin",
    )
