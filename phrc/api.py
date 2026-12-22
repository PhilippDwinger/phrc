import hashlib
import zlib

from phrc.sequence_mapping.dynamic_sequences import (
    build_optimal_dynamic_tokens,
    only_dynamic_decode,
    only_dynamic_encode,
)
from phrc.sequence_mapping.hybrid_sequences import hybrid_decode, hybrid_encode
from phrc.sequence_mapping.max_sequences import max_decode, max_encode
from phrc.sequence_mapping.static_sequences import (
    load_static_datasets,
    only_static_decode,
    only_static_encode,
)
from phrc.sequence_mapping.template_segments import (
    build_template_profile,
    profile_template_decode,
    profile_template_encode,
    template_decode,
    template_encode,
)

_MAGIC = b"PHRC"
_VERSION = 1
_HEADER_SIZE = len(_MAGIC) + 2
_DICTIONARY_HASH_SIZE = 8
_CODEC_ZLIB = 0
_CODEC_STATIC = 1
_CODEC_DYNAMIC = 2
_CODEC_HYBRID = 3
_CODEC_MAX = 4
_CODEC_TEMPLATE = 5
_CODEC_PROFILE_TEMPLATE = 6
_STATIC_CODECS = {_CODEC_STATIC, _CODEC_HYBRID, _CODEC_MAX}
_PROFILE_CODECS = {_CODEC_PROFILE_TEMPLATE}
_CODECS_BY_NAME = {
    "zlib": _CODEC_ZLIB,
    "static": _CODEC_STATIC,
    "dynamic": _CODEC_DYNAMIC,
    "hybrid": _CODEC_HYBRID,
    "max": _CODEC_MAX,
    "template": _CODEC_TEMPLATE,
}
_AUTO_CODECS = (
    _CODEC_ZLIB,
    _CODEC_STATIC,
    _CODEC_DYNAMIC,
    _CODEC_HYBRID,
    _CODEC_MAX,
)
_AUTO_SAMPLE_SIZE = 1024


def _dictionary_fingerprint(static_list: list[str]) -> bytes:
  digest = hashlib.sha256()
  for sequence in static_list:
    encoded = sequence.encode("utf-8")
    digest.update(len(encoded).to_bytes(4, "big"))
    digest.update(encoded)
  return digest.digest()[:_DICTIONARY_HASH_SIZE]


def _frame(codec: int, payload: bytes, fingerprint: bytes | None = None) -> bytes:
  frame = _MAGIC + bytes((_VERSION, codec))
  if codec in _STATIC_CODECS | _PROFILE_CODECS:
    if fingerprint is None:
      raise ValueError("Statischer Codec benötigt einen Wörterbuch-Fingerabdruck")
    frame += fingerprint
  return frame + payload


def _encode_codec(
    text: str, codec: int, static_list: list[str], fingerprint: bytes
) -> bytes:
  if codec == _CODEC_ZLIB:
    payload = zlib.compress(text.encode("utf-8"))
  elif codec == _CODEC_STATIC:
    payload = only_static_encode(text, static_list)
  elif codec == _CODEC_DYNAMIC:
    tokens, token_map = build_optimal_dynamic_tokens(text)
    payload = only_dynamic_encode(text, tokens, token_map)
  elif codec == _CODEC_HYBRID:
    payload = hybrid_encode(text, static_list)
  elif codec == _CODEC_MAX:
    payload = max_encode(text, static_list)
  elif codec == _CODEC_TEMPLATE:
    payload = template_encode(text)
    if payload is None:
      raise ValueError("Im Text wurde kein wiederverwendbares Template gefunden")
  else:
    raise ValueError(f"Unbekannter Kompressionsmodus: {codec}")
  return _frame(
      codec,
      payload,
      fingerprint if codec in _STATIC_CODECS else None,
  )


def _available_codecs(static_list: list[str]) -> tuple[int, ...]:
  if len(static_list) > 256:
    return (
        _CODEC_ZLIB,
        _CODEC_STATIC,
        _CODEC_DYNAMIC,
    )
  return _AUTO_CODECS


def _encode_profile_candidate(text: str, profile: bytes) -> bytes:
  fingerprint = hashlib.sha256(profile).digest()[:_DICTIONARY_HASH_SIZE]
  return _frame(
      _CODEC_PROFILE_TEMPLATE,
      profile_template_encode(text, profile),
      fingerprint,
  )


def _sample_text(text: str) -> str:
  if len(text) <= _AUTO_SAMPLE_SIZE:
    return text
  chunk = _AUTO_SAMPLE_SIZE // 3
  middle = len(text) // 2
  return text[:chunk] + text[middle - chunk // 2 : middle + chunk // 2] + text[-chunk:]


def _choose_auto_codec(
    text: str, static_list: list[str], template_profile: bytes | None = None
) -> int:
  sample = _sample_text(text)
  fingerprint = _dictionary_fingerprint(static_list)
  candidates = [
      _encode_codec(sample, codec, static_list, fingerprint)
      for codec in _available_codecs(static_list)
      if codec != _CODEC_MAX
  ]
  template = template_encode(sample)
  if template is not None:
    candidates.append(_frame(_CODEC_TEMPLATE, template))
  if template_profile is not None:
    candidates.append(_encode_profile_candidate(sample, template_profile))
  return min(candidates, key=len)[5]


def compress_text(
    text: str,
    static_list: list[str] | None = None,
    mode: str = "hybrid",
    template_profile: bytes | None = None,
) -> bytes:
  """Encode text using static, dynamic, hybrid, max, template, or auto mode."""
  if static_list is None:
    static_list = load_static_datasets()
  if mode not in {*_CODECS_BY_NAME, "auto"}:
    raise ValueError(
        f"Unbekannter Kompressionsmodus {mode!r}; "
        f"erlaubt: {', '.join((*_CODECS_BY_NAME, 'auto'))}"
    )

  fingerprint = _dictionary_fingerprint(static_list)
  if mode == "auto":
    codec = _choose_auto_codec(text, static_list, template_profile)
    if codec == _CODEC_PROFILE_TEMPLATE:
      return _encode_profile_candidate(text, template_profile)
    return _encode_codec(text, codec, static_list, fingerprint)
  if mode == "max":
    candidates = [
        _encode_codec(text, codec, static_list, fingerprint)
        for codec in _available_codecs(static_list)
        if codec not in {_CODEC_ZLIB, _CODEC_MAX}
    ]
    template = template_encode(text)
    if template is not None:
      candidates.append(_frame(_CODEC_TEMPLATE, template))
    if template_profile is not None:
      candidates.append(_encode_profile_candidate(text, template_profile))
    if len(static_list) <= 256:
      candidates.append(
          _encode_codec(text, _CODEC_MAX, static_list, fingerprint)
      )
    return min(candidates, key=len)

  codec = _CODECS_BY_NAME[mode]
  if codec == _CODEC_HYBRID:
    candidates = []
    template = template_encode(text)
    if template is not None:
      candidates.append(_frame(_CODEC_TEMPLATE, template))
    if template_profile is not None:
      candidates.append(_encode_profile_candidate(text, template_profile))
    if len(static_list) <= 256:
      candidates.append(_encode_codec(text, codec, static_list, fingerprint))
    if not candidates:
      candidates.append(
          _encode_codec(text, _CODEC_DYNAMIC, static_list, fingerprint)
      )
    return min(candidates, key=len)
  return _encode_codec(text, codec, static_list, fingerprint)


def decompress_text(
    data: bytes,
    static_list: list[str] | None = None,
    template_profile: bytes | None = None,
) -> str:
  """Decode data produced by :func:`compress_text`."""
  if len(data) < _HEADER_SIZE or data[: len(_MAGIC)] != _MAGIC:
    raise ValueError("Ungültiger PHRC-Header")
  version, codec = data[len(_MAGIC) : _HEADER_SIZE]
  if version != _VERSION:
    raise ValueError(f"Nicht unterstützte PHRC-Version: {version}")

  payload_offset = _HEADER_SIZE
  if codec in _STATIC_CODECS | _PROFILE_CODECS:
    if len(data) < payload_offset + _DICTIONARY_HASH_SIZE:
      raise ValueError("Abgeschnittener PHRC-Wörterbuch-Fingerabdruck")
    if codec in _PROFILE_CODECS:
      if template_profile is None:
        raise ValueError("Zum Dekodieren wird das Template-Profil benötigt")
      expected = hashlib.sha256(template_profile).digest()[
          :_DICTIONARY_HASH_SIZE
      ]
    else:
      if static_list is None:
        static_list = load_static_datasets()
      expected = _dictionary_fingerprint(static_list)
    actual = data[payload_offset : payload_offset + _DICTIONARY_HASH_SIZE]
    if actual != expected:
      raise ValueError("Das statische Wörterbuch stimmt nicht mit den Daten überein")
    payload_offset += _DICTIONARY_HASH_SIZE

  payload = data[payload_offset:]
  if codec == _CODEC_ZLIB:
    return zlib.decompress(payload).decode("utf-8")
  if codec == _CODEC_STATIC:
    return only_static_decode(payload, static_list)
  if codec == _CODEC_DYNAMIC:
    return only_dynamic_decode(payload)
  if codec == _CODEC_HYBRID:
    return hybrid_decode(payload, static_list)
  if codec == _CODEC_MAX:
    return max_decode(payload, static_list)
  if codec == _CODEC_TEMPLATE:
    return template_decode(payload)
  if codec == _CODEC_PROFILE_TEMPLATE:
    if template_profile is None:
      raise ValueError("Zum Dekodieren wird das Template-Profil benötigt")
    return profile_template_decode(payload, template_profile)
  raise ValueError(f"Unbekannter PHRC-Codec: {codec}")
