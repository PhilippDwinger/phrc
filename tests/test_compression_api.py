import unittest
import zlib
import random
import string

from phrc import build_template_profile, compress_text, decompress_text
from phrc.compression import (
    _CODEC_DYNAMIC,
    _CODEC_HYBRID,
    _CODEC_STATIC,
    _CODEC_TEMPLATE,
    _CODEC_PROFILE_TEMPLATE,
    _choose_auto_codec,
    _dictionary_fingerprint,
    _frame,
)
from phrc.sequence_mapping.static_sequences import load_static_datasets
from phrc.sequence_mapping.static_sequences import only_static_encode
from phrc.sequence_mapping.template_segments import template_decode, template_encode


class CompressionApiTests(unittest.TestCase):
  def test_round_trip_for_varied_text(self):
    samples = [
        "",
        "Hello, world!",
        "Bestellung erstellt; Zahlung erfolgreich. " * 8,
        "Unicode: Grüße, 世界, 🌍",
        bytes(range(256)).decode("latin1"),
    ]
    for text in samples:
      with self.subTest(text=text[:30]):
        self.assertEqual(decompress_text(compress_text(text, mode="auto")), text)

  def test_hybrid_uses_templates_when_they_help_and_falls_back_otherwise(self):
    rng = random.Random(7)
    names = string.ascii_letters
    structured_text = "".join(
        f'Name = {"".join(rng.choices(names, k=14))}; '
        f"Age = {rng.randrange(18, 80)}; "
        f"City = {rng.choice(('Paris', 'Tokyo', 'Berlin'))}\n"
        for _ in range(8)
    )
    template_encoded = compress_text(structured_text, mode="hybrid")
    self.assertEqual(template_encoded[5], _CODEC_TEMPLATE)
    self.assertEqual(decompress_text(template_encoded), structured_text)

    ordinary_text = "hello world"
    hybrid_encoded = compress_text(ordinary_text, mode="hybrid")
    self.assertEqual(hybrid_encoded[5], _CODEC_HYBRID)
    self.assertEqual(decompress_text(hybrid_encoded), ordinary_text)
    with self.assertRaisesRegex(ValueError, "Template"):
      compress_text(ordinary_text, mode="template")

  def test_max_includes_templates_when_searching_phrc_codecs(self):
    rng = random.Random(7)
    names = string.ascii_letters
    text = "".join(
        f'Name = {"".join(rng.choices(names, k=14))}; '
        f"Age = {rng.randrange(18, 80)}; "
        f"City = {rng.choice(('Paris', 'Tokyo', 'Berlin'))}\n"
        for _ in range(5)
    )
    encoded = compress_text(text, mode="max")
    self.assertEqual(encoded[5], _CODEC_TEMPLATE)
    self.assertEqual(decompress_text(encoded), text)

  def test_static_and_dynamic_modes_use_only_their_named_codec(self):
    text = "Bestellung erstellt; Zahlung erfolgreich. " * 8
    static_data = compress_text(text, mode="static")
    dynamic_data = compress_text(text, mode="dynamic")
    self.assertEqual(static_data[5], _CODEC_STATIC)
    self.assertEqual(dynamic_data[5], _CODEC_DYNAMIC)
    self.assertEqual(decompress_text(static_data), text)
    self.assertEqual(decompress_text(dynamic_data), text)

  def test_auto_selects_its_sampled_mode_then_encodes_full_input(self):
    text = "status: 200 Bestellung erstellt\n" * 30
    selected = _choose_auto_codec(text, load_static_datasets())
    encoded = compress_text(text, mode="auto")
    self.assertEqual(encoded[5], selected)
    self.assertEqual(decompress_text(encoded), text)

  def test_template_segments_preserve_values_and_separators(self):
    rng = random.Random(7)
    names = string.ascii_letters
    text = "".join(
        f'Name = {"".join(rng.choices(names, k=14))}; '
        f"Age = {rng.randrange(18, 80)}; "
        f"City = {rng.choice(('Paris', 'Tokyo', 'Berlin'))}\n"
        for _ in range(500)
    )
    encoded = template_encode(text)
    self.assertIsNotNone(encoded)
    self.assertEqual(template_decode(encoded), text)
    self.assertLess(len(encoded), len(zlib.compress(text.encode("utf-8"))))
    self.assertEqual(compress_text(text, mode="template")[5], _CODEC_TEMPLATE)
    self.assertEqual(
        decompress_text(compress_text(text, mode="template")),
        text,
    )

  def test_auto_supports_static_dictionaries_larger_than_256(self):
    words = [f"unused-{index}" for index in range(256)]
    words.append("repeated phrase")
    text = "repeated phrase " * 30
    encoded = compress_text(text, words, mode="auto")
    self.assertEqual(decompress_text(encoded, words), text)

  def test_shared_template_profile_round_trip_and_validation(self):
    training = (
        "transaction_id = A; user_name = B; response_status = 200; "
        "service_name = checkout-api\n"
    ) * 4
    profile = build_template_profile(training)
    records = (
        "transaction_id = 9af03eabc821; user_name = "
        "random-user-123; response_status = 200; "
        "service_name = checkout-api\n"
    ) * 40

    encoded = compress_text(records, mode="hybrid", template_profile=profile)
    self.assertEqual(encoded[5], _CODEC_PROFILE_TEMPLATE)
    self.assertEqual(
        decompress_text(encoded, template_profile=profile),
        records,
    )
    max_encoded = compress_text(
        records, mode="max", template_profile=profile
    )
    self.assertEqual(max_encoded[5], _CODEC_PROFILE_TEMPLATE)
    self.assertEqual(
        decompress_text(max_encoded, template_profile=profile),
        records,
    )
    with self.assertRaisesRegex(ValueError, "Profil"):
      decompress_text(encoded)
    with self.assertRaisesRegex(ValueError, "Wörterbuch"):
      decompress_text(encoded, template_profile=profile + b"x")

  def test_rejects_a_different_static_dictionary(self):
    words = load_static_datasets()
    text = "Bestellung erstellt " * 20
    encoded = _frame(
        _CODEC_STATIC,
        only_static_encode(text, words),
        _dictionary_fingerprint(words),
    )
    other_words = words.copy()
    other_words[0] += "!"
    with self.assertRaisesRegex(ValueError, "Wörterbuch"):
      decompress_text(encoded, other_words)

  def test_rejects_invalid_headers(self):
    with self.assertRaisesRegex(ValueError, "Header"):
      decompress_text(b"")
    with self.assertRaisesRegex(ValueError, "Codec"):
      decompress_text(b"PHRC\x01\xff")


if __name__ == "__main__":
  unittest.main()
