"""Run: pip install pytest && DATABASE_URL=x pytest tests  (no database needed for these)."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api.index import chunk, hash_pw, check_pw, HUMAN, ORDERW, EMAIL, strip_html

def test_chunk_keeps_sentences():
    t = " ".join(f"Rule {i} applies to all orders." for i in range(60))
    parts = chunk(t, 300)
    assert len(parts) > 1 and all(p.endswith(".") for p in parts)
def test_password_hash():
    h = hash_pw("secret123"); assert check_pw("secret123", h) and not check_pw("wrong", h)
def test_intents():
    assert HUMAN.search("I want to talk to a human") and ORDERW.search("where is my order")
    assert EMAIL.findall("mail me at a@b.com") == ["a@b.com"]
def test_html():
    assert strip_html("<p>Hi <b>there</b></p>") == "Hi there"
