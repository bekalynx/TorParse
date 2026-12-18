import base64
import random

import pytest

from torparse.entities import MAX_PER_KIND, find, limit
from torparse.parse import parse, simhash

TOR = "2gzyxa5ihm7nsggfxnu52rck2vv4rvmdlkiu3zzui5du4xyclen53wid.onion"
DDG = "duckduckgogg42xjoc72x3sjasowoarfbgcmvfimaftt6twagswzczad.onion"
URL = f"http://{TOR}/shop/"


def page(body, head="", ctype="text/html; charset=utf-8"):
    return parse(f"<html><head>{head}</head><body>{body}</body></html>".encode(), URL, ctype)


@pytest.mark.parametrize("text,want", [
    ("mail: Shop.One@Proton.me.", ("email", "shop.one@proton.me")),
    ("Jabber: shop@xmpp.jp", ("jabber", "shop@xmpp.jp")),
    ("https://t.me/KzShop_77?start=1", ("telegram", "kzshop_77")),
    ("t.me/joinchat/AbCdEf123456", ("telegram", "+AbCdEf123456")),
    ("telegram:bulkbrigade", ("telegram", "bulkbrigade")),
    ("Telegram channel: @kzshop77", ("telegram", "kzshop77")),
    ("Телеграм - @almaty_shop", ("telegram", "almaty_shop")),
    ("threema:H674RA3F", ("threema", "H674RA3F")),
    ("Signal:deadxdrops.90", ("signal", "deadxdrops.90")),
    ("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", ("btc", "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa")),
    ("BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4", ("btc", "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4")),
    ("bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0",
     ("btc", "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0")),
    ("USDT TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t", ("trx", "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t")),
    ("0xdAC17F958D2ee523a2206206994597C13D831ec7", ("eth", "0xdac17f958d2ee523a2206206994597c13d831ec7")),
    ("05" + "ab" * 32, ("session", "05" + "ab" * 32)),
    ("Call +7 (701) 123-45-67 now", ("phone", "+77011234567")),
    ("тел: 8 (701) 123-45-67", ("phone", "+77011234567")),
    ('<a href="tel:+77011234567">', ("phone", "+77011234567")),
    ("https://wa.me/77011234567?text=hi", ("whatsapp", "+77011234567")),
    ("WhatsApp: +7 701 123 45 67", ("whatsapp", "+77011234567")),
    ("Wickr Me: shop_kz", ("wickr", "shop_kz")), ("ICQ: 123456789", ("icq", "123456789")),
    ("discord.gg/AbC123", ("discord", "AbC123")), ("write @boss:matrix.org", ("matrix", "@boss:matrix.org")),
    ("https://vk.com/id12345", ("vk", "id12345")),
    ("DH5yaieqoZN36fDVciNyRueRGvGLR3mr7L", ("doge", "DH5yaieqoZN36fDVciNyRueRGvGLR3mr7L")),
    ("EQCxE6mUtQJKFnGfaROTKOt1lZbDiiX1kCixRv7Nw2Id_sDs", ("ton", "EQCxE6mUtQJKFnGfaROTKOt1lZbDiiX1kCixRv7Nw2Id_sDs")),
    (f"mirror: {TOR}", ("onion", TOR)),
])
def test_contacts_found(text, want):
    assert want in find(text)


@pytest.mark.parametrize("text", [
    "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb", "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5",
    "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6u", "0x" + "0" * 40, "a" * 56 + ".onion", "ab" * 38,
    "select2@4.1.0-rc.0", "logo@2x.png", "you@example.com", "WhatsApp, Telegram, PayPal and Google",
    "our Telegram bot sends codes", "contact us on telegram: https://", "t.me/share", "Threema CONTACTS",
    "signal 4.50 bars", "4111 1111 1111 1111", "+1 000 000 0000", "2026-10-31 11.02.48",
    "order 87012345678901", "+48 hours or +10 000 000 coins", "IIN 900101300123", "likes: +1 31.03.2022 09:15",
])
def test_noise_is_not_a_contact(text):
    assert find(text) == set()


def test_pgp_fingerprint():
    import hashlib
    key = b"\x04" + bytes(range(200))
    armor = base64.encodebytes(b"\x99" + len(key).to_bytes(2, "big") + key).decode()
    text = f"-----BEGIN PGP PUBLIC KEY BLOCK-----\nComment: x\n\n{armor}=abcd\n-----END PGP PUBLIC KEY BLOCK-----"
    want = hashlib.sha1(b"\x99" + len(key).to_bytes(2, "big") + key).hexdigest().upper()
    assert find(text) == {("pgp", want)}
    assert ("pgp", want) in page(f"<pre>{text}</pre>").entities


def test_hidden_contacts():
    p = page('<!-- old: boss@mail.kz --><a href="mailto:a%40b">x</a><a data-cfemail="42212402312a2d326c2938">mail</a>'
             '<input value="TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t">Telegram: <b>@split_tags</b>'
             r'<script>w={"url":"https:\/\/telegram.me\/widget_shop"};ym="mc.yandex.ru/watch/12345678"</script>')
    assert {("email", "boss@mail.kz"), ("telegram", "split_tags"), ("telegram", "widget_shop"),
            ("trx", "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t"), ("yandex-metrika", "12345678"),
            ("email", "cf@shop.kz")} <= set(p.entities)


def test_contact_flood_is_capped():
    found = find(" ".join(f"user{i}@mail.com" for i in range(5000))) | {("btc", "x")}
    assert len(limit(found)) == MAX_PER_KIND + 1


def test_page_facts():
    p = page('<nav>Menu</nav><p>Hello&nbsp;  world</p><script>var a</script><style>b{}</style>',
             '<title> My\n Shop </title><meta name="Description" content="Best"><meta name=generator content="WordPress 6">')
    assert (p.title, p.description, p.generator) == ("My Shop", "Best", "WordPress 6")
    assert p.text.split("\n") == ["Menu", "Hello world"]


def test_links():
    p = page(f'<a href="item?id=1">1</a><a href="item?id=1#x">dup</a><a href="http://www.{TOR}/sub">s</a>'
             f'<a href="http://{DDG}/">d</a><a href="https://t.me/x">t</a><a href="javascript:1">j</a>'
             f'<iframe src="/frame"></iframe>', '<base href="/base/"><meta http-equiv=Refresh content="5; URL=/next">')
    assert p.internal == [f"http://{TOR}/base/item?id=1", f"http://www.{TOR}/sub", f"http://{TOR}/frame",
                          f"http://{TOR}/next"]
    assert p.external == [f"http://{DDG}/", "https://t.me/x"]


def test_flags():
    assert page('<div id="root"></div><script src="/app.js"></script>').flags == ["needs_js"]
    assert page('<p>Solve the captcha</p><img src=c><input name=captcha>').flags == ["challenge"]
    assert page('<input type="PassWord">').flags == ["login"]
    assert page("<p>" + "We offer captcha solving services. " * 100).flags == []


@pytest.mark.parametrize("text,lang", [
    ("Сәлеметсіз бе, бұл дүкенде құжаттар және басқа да тауарлар бар, бізге жазыңыз", "kk"),
    ("Здравствуйте, в нашем магазине вы найдёте документы и другие товары", "ru"),
    ("Welcome to the shop, you can order with the form and we ship to you", "en"),
    ("Bienvenue dans notre boutique, commandez vos produits maintenant ici", None), ("ok", None),
])
def test_language(text, lang):
    assert page(text).lang == lang


def test_cyrillic_encodings():
    for enc in ("cp1251", "koi8-r", "utf-8", "utf-16"):
        body = f"<title>Магазин</title><meta charset={enc}>".encode(enc)
        assert parse(body, URL, f"text/html; charset={enc}").title == "Магазин"


def test_simhash_measures_similarity():
    rnd = random.Random(1)
    words = [f"w{rnd.randrange(5000)}" for _ in range(2000)]
    edited = words[:1000] + ["new", "price"] + words[1002:]
    other = [f"w{rnd.randrange(5000)}" for _ in range(2000)]
    dist = lambda a, b: ((simhash(a, 3) ^ simhash(b, 3)) & (2**64 - 1)).bit_count()
    assert dist(words, edited) <= 6
    assert dist(words, other) > 20


@pytest.mark.parametrize("body", [
    b"", b" ", b"\x00", b"<", b"<!-- ", b"<html>", b"\xff\xfe", b"<a href='http://[bad'>", b"<base href='http://[bad'>",
    b"&#xD800;&#0;<title>&#xDFFF;</title>", b"<div>" * 50_000, b"<?xml version='1.0' encoding='bogus'?><p>x",
    b"<p>" + b"a@" * 200_000, b"telegram " * 100_000, b"1" * 500_000, b"-----BEGIN PGP PUBLIC KEY BLOCK-----" * 5000,
    b"<a data-cfemail='zz'>", b"a." * 200_000 + b"@b", b"x@" + b"a." * 200_000, b"http://" * 50_000,
])
def test_hostile_pages_are_handled_fast(body):
    import time
    t = time.monotonic()
    for ctype in ("text/html", "text/plain", None):
        parse(body, URL, ctype)
    assert time.monotonic() - t < 10


def test_fuzz():
    rnd = random.Random(3)
    bits = [b"<a href=", b"<title>", b"</title>", b"<!--", b"-->", b"<script>", b"</script>", b"'", b'"', b">", b"<",
            b"\x00", b"\xff", b"&#xD800;", "каз".encode(), b"<meta content=", b"<base href=//x", b"data-cfemail='0a", b"\\u00"]
    for _ in range(3000):
        body = b"".join(rnd.choices(bits, k=rnd.randint(1, 25)))
        assert parse(body, URL) == parse(body, URL)
