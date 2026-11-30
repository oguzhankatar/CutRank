from cutrank.llm import coalition_texts, split_words


def test_split_and_render():
    t = split_words("It isn't the film's fault, but the ending (sadly) doesn't work...")
    assert t.tokens[:3] == ["It", "is", "n't"]
    assert t.render([1] * t.n) == "It isn't the film's fault, but the ending (sadly) doesn't work..."
    keep = [1] * t.n
    keep[1] = 0
    assert t.render(keep).startswith("It n't the")


def test_coalition_order():
    texts = coalition_texts(split_words("good bad film"))
    assert len(texts) == 8
    assert texts[0] == "" and texts[-1] == "good bad film"
    assert texts[0b100] == "good" and texts[0b001] == "film"
