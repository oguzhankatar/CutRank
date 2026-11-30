import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402

from cutrank.llm import LLMValueFunction, coalition_texts, split_words  # noqa: E402


def _tiny_model():
    words = ["[PAD]", "[UNK]", "positive", "Positive", "negative", "Negative", "answer", "good", "film", "not",
             "bad", "at", "all", "."]
    vocab = {w: i for i, w in enumerate(words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=len(words), n_embd=32, n_layer=2, n_head=2, n_positions=64,
                                   bos_token_id=0, eos_token_id=0)
    return transformers.GPT2LMHeadModel(cfg).eval(), tok


def test_value_tensor_is_batch_independent():
    model, tok = _tiny_model()
    vf = LLMValueFunction(model, tok, prompt="{text} answer", chat=False, batch_size=5)
    text = split_words("good film , not bad at all .")
    V = vf.value_tensor(text)
    assert V.shape == (2,) * text.n
    texts = coalition_texts(text)
    single = vf.evaluate([texts[0], texts[37], texts[-1]], batch_size=1)
    assert np.allclose(single, V.reshape(-1)[[0, 37, -1]], atol=1e-5)
