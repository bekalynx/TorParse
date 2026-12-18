"""Find contacts and wallets in text. Checksums are verified wherever they exist,
because random strings on a page otherwise look like wallets."""
from __future__ import annotations

import base64
import binascii
import hashlib
import re

import phonenumbers

Entity = tuple[str, str]

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BECH = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

_EMAIL = re.compile(r"(?<![\w.+-])[a-z0-9][\w.+-]{0,63}@(?:[a-z0-9-]{1,63}\.){1,5}[a-z]{2,24}(?![\w-])",
                    re.IGNORECASE | re.ASCII)
_JABBER = re.compile(r"(?:jabber|xmpp|джаббер|жаббер)\s*(?:id)?\W{0,8}$", re.IGNORECASE)
_TG_LINK = re.compile(r"(?:\bt\.me|\btelegram\.(?:me|dog))/(?:s/)?(\+[\w-]{10,32}|joinchat/[\w-]{10,32}|[a-z]\w{3,31})\b",
                      re.IGNORECASE | re.ASCII)
_TG_LABEL = re.compile(r"(?:\btelegram|\btg\b|\bтелеграм\w*|\bтелега|\bтг\b)[^\w@:\n]{0,4}(?:[\w-]{1,12}[^\w@:\n]{0,3})?"
                       r"(?::\s{0,3}@?|@)([a-z](?a:\w){4,31})\b(?![.@/])", re.IGNORECASE)
_TG_NOT_NAMES = {"share", "joinchat", "addstickers", "addemoji", "proxy", "socks", "login", "https", "http",
                 "contact", "contacts", "support", "telegram", "channel", "group", "username", "click", "email",
                 "signal", "whatsapp", "wickr", "threema", "session", "jabber", "available", "write", "message"}
_THREEMA = re.compile(r"(?i:threema)\W{0,8}(?:(?i:id)\W{0,4})?([A-Z0-9*][A-Z0-9]{7})\b")
_SIGNAL = re.compile(r"\bsignal\W{0,6}(?:(?:id|username)\W{0,4})?([a-z_]\w{2,31}\.\d{2,9})\b", re.IGNORECASE | re.ASCII)
_B58_ADDR = re.compile(r"(?<![A-Za-z0-9])[139ADLMTX][1-9A-HJ-NP-Za-km-z]{25,33}(?![A-Za-z0-9])")
_BECH_ADDR = re.compile(r"(?<![A-Za-z0-9])(?:bc|ltc)1[02-9ac-hj-np-z]{11,87}(?![A-Za-z0-9])", re.IGNORECASE)
_ETH = re.compile(r"(?<![A-Za-z0-9])0x[a-f0-9]{40}(?![A-Za-z0-9])", re.IGNORECASE)
_XMR = re.compile(r"(?<![A-Za-z0-9])(?:[48][0-9AB][1-9A-HJ-NP-Za-km-z]{93}|4[1-9A-HJ-NP-Za-km-z]{105})(?![A-Za-z0-9])")
_HEX = re.compile(r"(?<![A-Za-z0-9])(?:05[a-f0-9]{64}|[a-f0-9]{76})(?![A-Za-z0-9])", re.IGNORECASE)
_ONION = re.compile(r"(?<![a-z0-9])([a-z2-7]{56})\.onion\b", re.IGNORECASE)
_ANALYTICS = re.compile(r"\b(UA-\d{4,10}-\d{1,3}|G-[A-Z0-9]{10}|GTM-[A-Z0-9]{5,8})\b")
_METRIKA = re.compile(r"mc\.yandex\.ru/watch/(\d{5,10})")

_VERSIONS = {0x00: "btc", 0x05: "btc", 0x30: "ltc", 0x32: "ltc", 0x41: "trx",
             0x1E: "doge", 0x16: "doge", 0x4C: "dash"}
_PHONE = re.compile(r"(?<![\w+.=/-])(?:\+\s?[1-9]|8[\s(-]{0,3}[679]\d\d[\s)-])[\d\s().-]{6,20}\d(?![\w-])", re.ASCII)
_PHONE_LINK = re.compile(r"(?:\btel:\+?|\bwa\.me/\+?|whatsapp\.com/send/?\?phone=(?:\+|%2B)?)([\d ()-]{8,20})", re.IGNORECASE)
_DATE = re.compile(r"\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d\d|(?:19|20)\d\d[./-]\d{1,2}[./-]\d{1,2}")
_WHATSAPP = re.compile(r"(?:wa\.me/\+?|phone=(?:\+|%2B)?|whats\s?app\W{0,12}|ватсап\W{0,12}|вацап\W{0,12})$", re.IGNORECASE)
_LABELLED = {  # messengers whose names cannot be verified: only with an explicit label and separator
    "wickr": re.compile(r"\bwickr(?:\s?(?:me|id))?\s{0,2}[:=@-]\s{0,3}@?([a-z][\w-]{3,31})\b", re.IGNORECASE | re.ASCII),
    "icq": re.compile(r"\bicq\W{0,6}(\d{5,9})\b", re.IGNORECASE),
    "discord": re.compile(r"\bdiscord(?:\.gg|(?:app)?\.com/invite)/([\w-]{4,32})\b", re.IGNORECASE | re.ASCII),
    "matrix": re.compile(r"(?<![\w@])(@[a-z0-9._=/-]{1,64}:(?:[a-z0-9-]+\.)+[a-z]{2,24})\b"),
    "vk": re.compile(r"\bvk\.com/([a-z][\w.]{4,31}|id\d+|club\d+)\b", re.IGNORECASE | re.ASCII),
    "instagram": re.compile(r"\binstagram\.com/([a-z0-9][\w.]{2,29})\b", re.IGNORECASE | re.ASCII),
    "simplex": re.compile(r"(?:simplex:/|https://simplex\.chat/)(?:contact|invitation)#/?\?\S{0,40}?smp=([^\s&\"'<>]{30,300})"),
}
_NOT_NAMES = {"explore", "accounts", "reel", "stories", "share", "widget", "email", "telegram", "signal", "session",
              "about", "developer", "legal"}
_TON = re.compile(r"(?<![\w-])[EU]Q[\w-]{46}(?![\w-])", re.ASCII)
_FILE_LIKE = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".css", ".js")
_PLACEHOLDER = re.compile(r"@(?:example\.\w+|domain\.\w+|email\.com|yourdomain\.\w+|sentry\.io)$")
MAX_PER_KIND = 1000  # a leaked mailing list is not a thousand contacts


def base58_kind(addr: str) -> str | None:
    n = 0
    for ch in addr:
        n = n * 58 + _B58.index(ch)
    if n >> 200:
        return None
    raw = n.to_bytes(25, "big")
    if hashlib.sha256(hashlib.sha256(raw[:21]).digest()).digest()[:4] != raw[21:]:
        return None
    return _VERSIONS.get(raw[0])


def bech32_ok(addr: str) -> bool:
    if addr != addr.lower() and addr != addr.upper():
        return False
    hrp, data = addr.lower().split("1", 1)
    chk = 1
    for v in [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp] + [_BECH.index(c) for c in data]:
        top = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ v
        for i, g in enumerate((0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)):
            chk ^= g if top >> i & 1 else 0
    return chk in (1, 0x2BC830A3)


def onion_ok(name: str) -> bool:
    raw = base64.b32decode(name.upper())
    return raw[34] == 3 and hashlib.sha3_256(b".onion checksum" + raw[:32] + b"\x03").digest()[:2] == raw[32:34]


def ton_ok(addr: str) -> bool:
    raw = base64.urlsafe_b64decode(addr)
    return raw[0] in (0x11, 0x51) and binascii.crc_hqx(raw[:34], 0) == int.from_bytes(raw[34:], "big")


def phone(raw: str) -> str | None:
    """A valid number as +77011234567, else None. Local 8 (7xx) style means +7."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 11 and digits[0] == "8" and "+" not in raw:
        digits = "7" + digits[1:]
    try:
        n = phonenumbers.parse("+" + digits)
    except phonenumbers.NumberParseException:
        return None
    return phonenumbers.format_number(n, phonenumbers.PhoneNumberFormat.E164) if phonenumbers.is_valid_number(n) else None


def _phones(text: str) -> set[Entity]:
    out = set()
    for rx, g in ((_PHONE, 0), (_PHONE_LINK, 1)):
        for m in rx.finditer(text):
            if not _DATE.search(m[g]) and (v := phone(m[g])):
                out.add(("phone", v))
                if _WHATSAPP.search(text[max(0, m.start(g) - 30):m.start(g)]):
                    out.add(("whatsapp", v))
    return out


def tox_ok(h: str) -> bool:
    raw, a, b = bytes.fromhex(h), 0, 0
    for i in range(0, 36, 2):
        a, b = a ^ raw[i], b ^ raw[i + 1]
    return (a, b) == (raw[36], raw[37])


def pgp_fingerprint(armor: str) -> str | None:
    """SHA-1 fingerprint of the primary (version 4) key in an armored block."""
    body = armor.replace("\r", "").split("\n\n", 1)[-1]
    lines = [ln.strip() for ln in body.split("\n")]
    try:
        raw = base64.b64decode("".join(ln for ln in lines if ln and ln[0] != "=" and ":" not in ln))
        tag, first = raw[0], raw[1]
        if tag & 0xC0 == 0xC0:  # new packet format
            kind = tag & 0x3F
            if first < 192:
                start, size = 2, first
            elif first < 224:
                start, size = 3, ((first - 192) << 8) + raw[2] + 192
            else:
                start, size = 6, int.from_bytes(raw[2:6], "big")
        else:
            kind, n = tag >> 2 & 0x0F, 1 << (tag & 3)
            start, size = 1 + n, int.from_bytes(raw[1:1 + n], "big")
        key = raw[start:start + size]
        if kind != 6 or len(key) != size or key[0] != 4:
            return None
        return hashlib.sha1(b"\x99" + size.to_bytes(2, "big") + key, usedforsecurity=False).hexdigest().upper()
    except (binascii.Error, IndexError, OverflowError, ValueError):
        return None


def _pgp_blocks(text: str) -> list[str]:
    parts = text.split("-----BEGIN PGP PUBLIC KEY BLOCK-----")[1:]
    return [p.split("-----END PGP", 1)[0] for p in parts if "-----END PGP" in p][:50]


def find(text: str) -> set[Entity]:
    out: set[Entity] = set()
    for m in _EMAIL.finditer(text):
        v = m[0].lower()
        if not v.endswith(_FILE_LIKE) and not _PLACEHOLDER.search(v):
            out.add(("jabber" if _JABBER.search(text[max(0, m.start() - 24):m.start()]) else "email", v))
    for m in _TG_LINK.finditer(text):
        v = m[1]
        if v.lower().startswith("joinchat/"):
            v = "+" + v[9:]
        if v[0] == "+":
            out.add(("telegram", v))  # invite codes are case-sensitive
        elif v.lower() not in _TG_NOT_NAMES:
            out.add(("telegram", v.lower()))
    for m in _TG_LABEL.finditer(text):
        if m[1].lower() not in _TG_NOT_NAMES:
            out.add(("telegram", m[1].lower()))
    out |= {("threema", m[1]) for m in _THREEMA.finditer(text) if any(c.isdigit() for c in m[1])}
    out |= {("signal", m[1].lower()) for m in _SIGNAL.finditer(text)}
    out |= {(k, m[0]) for m in _B58_ADDR.finditer(text) if (k := base58_kind(m[0]))}
    out |= {(m[0].lower().split("1")[0].replace("bc", "btc"), m[0].lower())
            for m in _BECH_ADDR.finditer(text) if bech32_ok(m[0])}
    out |= {("eth", m[0].lower()) for m in _ETH.finditer(text) if len(set(m[0].lower()[2:])) > 4}
    out |= {("xmr", m[0]) for m in _XMR.finditer(text)}
    for m in _HEX.finditer(text):
        v = m[0].lower()
        if len(v) == 66:
            out.add(("session", v))
        elif tox_ok(v):
            out.add(("tox", v.upper()))
    out |= {("onion", m[1].lower() + ".onion") for m in _ONION.finditer(text) if onion_ok(m[1])}
    out |= {("ton", m[0]) for m in _TON.finditer(text) if ton_ok(m[0])}
    out |= _phones(text)
    for kind, rx in _LABELLED.items():
        out |= {(kind, m[1].lower() if kind not in ("discord", "simplex") else m[1]) for m in rx.finditer(text)
                if m[1].lower() not in _NOT_NAMES}
    out |= {("pgp", fp) for block in _pgp_blocks(text) if (fp := pgp_fingerprint(block))}
    return out


def find_trackers(html: str) -> set[Entity]:
    """Analytics accounts: the same one on two sites means the same owner."""
    return ({("google-analytics", m) for m in _ANALYTICS.findall(html)}
            | {("yandex-metrika", m) for m in _METRIKA.findall(html)})


def limit(found: set[Entity]) -> list[Entity]:
    kept, seen = [], dict.fromkeys((k for k, _ in found), 0)
    for e in sorted(found):
        seen[e[0]] += 1
        if seen[e[0]] <= MAX_PER_KIND:
            kept.append(e)
    return kept
