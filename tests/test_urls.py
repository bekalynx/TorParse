import random

import pytest

from torparse.urls import normalize, onion_of

A = "a" * 56 + ".onion"


@pytest.mark.parametrize("raw,want", [
    (f"HTTP://{A.upper()}:80//a//b#frag", f"http://{A}/a/b"),
    (f"http://{A}", f"http://{A}/"),
    (f"http://{A}:8080/x", f"http://{A}:8080/x"),
    (f"http://{A}/?b=2&utm_source=x&a=1&PHPSESSID=9", f"http://{A}/?a=1&b=2"),
    (f"http://{A}/a/../b/./c", f"http://{A}/b/c"),
    (f"http://{A}/?q=%EF%F0%E8", f"http://{A}/?q=%EF%F0%E8"),      # cp1251 survives
    (f"http://{A}/каз", f"http://{A}/%D0%BA%D0%B0%D0%B7"),
    (f"http://user:pw@{A}/", f"http://{A}/"),
    ("mailto:a@b.cc", None), ("javascript:void(0)", None), ("http://x:99999/", None),
    ("http://[bad/", None), (f"http://{A}/\ud800", None), (f"http://\x00.{A}/", None),
    (f"http://a b.{A}/", None), (f"http://{A}//;jsessionid=1//", f"http://{A}/"), (f"http://{A}/" + "x" * 3000, None),
])
def test_normalize(raw, want):
    assert normalize(raw) == want
    if want:
        assert normalize(want) == want


def test_relative():
    assert normalize("../p?id=1", f"http://{A}/shop/cat/") == f"http://{A}/shop/p?id=1"


def test_onion_of():
    assert onion_of(f"http://www.{A}:81/") == A
    assert onion_of("https://example.com/") is None
    assert onion_of(f"http://{A}.example.com/") is None


def test_fuzz_never_raises_and_is_stable():
    rnd = random.Random(1)
    bits = ["http://", "//", "/", "..", ".", "?", "&", "=", "#", "%", "%zz", "\x00", "\ud800", "каз", " ", "\n",
            "\t", "@", ":", ":80", "[", "]", A, "www.", ";jsessionid=1", "sid=1", "a", "b=1", "\\", "'", '"', "😀"]
    for _ in range(30_000):
        s = rnd.choice(["", f"http://{A}", f"http://{A}/"]) + "".join(rnd.choices(bits, k=rnd.randint(1, 7)))
        for n in (normalize(s), normalize(s, f"http://{A}/x/y?z=1")):
            if n:
                assert normalize(n) == n, s
                assert n.isascii() and n.isprintable() and " " not in n
