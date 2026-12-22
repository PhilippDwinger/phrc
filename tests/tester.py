import random
import string
import time
import zlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phrc import build_template_profile, compress_text, decompress_text
from phrc.sequence_mapping.dynamic_sequences import (
    build_optimal_dynamic_tokens,
    only_dynamic_decode,
    only_dynamic_encode,
)
from phrc.sequence_mapping.hybrid_sequences import (
    hybrid_decode,
    hybrid_encode,
)
from phrc.sequence_mapping.max_sequences import (
    max_decode,
    max_encode,
)
from phrc.sequence_mapping.static_sequences import (
    load_static_datasets,
    only_static_decode,
    only_static_encode,
)

random.seed(42)

services = [
    "auth-api",
    "order-api",
    "payment-api",
    "inventory-service",
    "notification-worker",
]
users = [
    "Anna",
    "Lukas",
    "Mia",
    "Maximilian",
    "Sophie",
    "Alexander",
    "Leon",
    "Hannah",
]
cities = [
    "Berlin",
    "Hamburg",
    "Muenchen",
    "Koeln",
    "Duesseldorf",
    "Stuttgart",
    "Leipzig",
]
roles = ["Admin", "User", "Moderator", "EnterpriseCustomer"]
events = [
    ("INFO", 200, "Login erfolgreich"),
    ("INFO", 200, "Bestellung erstellt"),
    ("INFO", 200, "Token erneuert"),
    ("INFO", 201, "Rechnung als PDF generiert und versendet"),
    ("WARN", 402, "Zahlung ausstehend"),
    ("WARN", 404, "Artikel nicht gefunden"),
    ("WARN", 429, "Rate-Limit ueberschritten fuer API-Key"),
    ("ERROR", 500, "Verbindung zum Gateway fehlgeschlagen"),
    ("ERROR", 503, "Datenbank-Replikat nicht erreichbar"),
]

lines = []
for i in range(500):
  lvl, status, msg = random.choice(events)
  sec = i % 60
  minute = (i // 60) % 60
  line = (
      f"[2026-12-21 10:{minute:02d}:{sec:02d}] {lvl} | "
      f"service: {random.choice(services)} | "
      f"user: {random.choice(users)} | "
      f"stadt: {random.choice(cities)} | "
      f"rolle: {random.choice(roles)} | "
      f"status: {status} | "
      f"tx: TX-{100000 + i} | "
      f"msg: {msg}"
  )
  lines.append(line)

Text = "\n".join(lines)

header_list, token_map = build_optimal_dynamic_tokens(text=Text, token_cost=1)
dyn_data = only_dynamic_encode(Text, header_list, token_map)
dyn_decoded = only_dynamic_decode(dyn_data)

static_list = load_static_datasets()
stat_data = only_static_encode(Text, static_list)
stat_decoded = only_static_decode(stat_data, static_list)

hyb_data, hyb_stats = hybrid_encode(Text, static_list, stats=True)
hyb_decoded = hybrid_decode(hyb_data, static_list)

max_data, max_stats = max_encode(Text, static_list, stats=True)
max_decoded = max_decode(max_data, static_list)

print("Original Bytes:", len(Text.encode("utf-8")))
print("Zlib Bytes:", len(zlib.compress(Text.encode("utf-8"))))
print("\n--- DYNAMIC MODE ---")
print("Dynamic Bytes:", len(dyn_data))
print("Dynamic Lossless:", dyn_decoded == Text)
print("\n--- STATIC MODE ---")
print("Static Tokens loaded:", len(static_list))
print("Static Bytes:", len(stat_data))
print("Static Lossless:", stat_decoded == Text)
print("\n--- HYBRID MODE ---")
print("Hybrid Bytes:", len(hyb_data))
print("Hybrid Lossless:", hyb_decoded == Text)
print(
    f"Anteil Sequenzen: {hyb_stats['static_share_pct']}% Static"
    f" ({hyb_stats['static_tokens_used']}x) | {hyb_stats['dynamic_share_pct']}%"
    f" Dynamic ({hyb_stats['dynamic_tokens_used']}x)"
)
print(
    f"Static: {hyb_stats['static_original_bytes']} B ->"
    f" {hyb_stats['static_compressed_bytes']} B (gespart:"
    f" {hyb_stats['static_saved_bytes']} B)"
)
print(
    f"Dynamic (inkl. Header): {hyb_stats['dynamic_original_bytes']} B ->"
    f" {hyb_stats['dynamic_compressed_bytes_incl_header']} B (gespart:"
    f" {hyb_stats['dynamic_saved_bytes']} B)"
)
print(
    f"Unkomprimierte Einzelzeichen ({hyb_stats['raw_chars_used']}x):"
    f" {hyb_stats['raw_bytes_compressed']} B"
)
print("\n--- MAX MODE ---")
print("Max Bytes:", len(max_data))
print("Max Lossless:", max_decoded == Text)
print(
    f"Anteil Sequenzen: {max_stats['static_share_pct']}% Static"
    f" ({max_stats['static_tokens_used']}x) | {max_stats['dynamic_share_pct']}%"
    f" Dynamic ({max_stats['dynamic_tokens_used']}x)"
)
print(
    f"Static: {max_stats['static_original_bytes']} B ->"
    f" {max_stats['static_compressed_bytes']} B (gespart:"
    f" {max_stats['static_saved_bytes']} B)"
)
print(
    f"Dynamic (inkl. Header): {max_stats['dynamic_original_bytes']} B ->"
    f" {max_stats['dynamic_compressed_bytes_incl_header']} B (gespart:"
    f" {max_stats['dynamic_saved_bytes']} B)"
)
print(
    f"Unkomprimierte Einzelzeichen ({max_stats['raw_chars_used']}x):"
    f" {max_stats['raw_bytes_compressed']} B"
)

print("\n--- SHARED TEMPLATE PROFILE BENCHMARK ---")
profile_training = "".join(
    f"transaction_id = T{i}; "
    f"user_name = U{i % 8}; "
    f"response_status = 200; "
    f"service_name = checkout-api; "
    f"city = Berlin\n"
    for i in range(20)
)
template_profile = build_template_profile(profile_training)
profile_zlib_dictionary = template_profile[-32768:]
profile_rng = random.Random(20261222)


def make_profile_records(record_count: int) -> str:
  records = []
  for _ in range(record_count):
    transaction_id = "".join(
        profile_rng.choices(string.hexdigits.lower(), k=24)
    )
    user_name = "".join(
        profile_rng.choices(string.ascii_lowercase + string.digits, k=16)
    )
    response_status = profile_rng.choice((200, 201, 404, 500))
    city = profile_rng.choice(("Berlin", "Tokyo", "Paris", "Seattle"))
    records.append(
        f"transaction_id = {transaction_id}; "
        f"user_name = {user_name}; "
        f"response_status = {response_status}; "
        f"service_name = checkout-api; "
        f"city = {city}\n"
    )
  return "".join(records)


profile_files = [make_profile_records(50) for _ in range(5)]
profile_results = {
    "zlib": 0,
    "zlib_shared_dictionary": 0,
    "hybrid": 0,
    "hybrid_profile": 0,
}
hybrid_seconds = 0.0
hybrid_profile_seconds = 0.0
for records in profile_files:
  source_bytes = records.encode("utf-8")
  profile_results["zlib"] += len(zlib.compress(source_bytes))

  zlib_compressor = zlib.compressobj(
      level=9, zdict=profile_zlib_dictionary
  )
  profile_results["zlib_shared_dictionary"] += len(
      zlib_compressor.compress(source_bytes) + zlib_compressor.flush()
  )

  start = time.perf_counter()
  hybrid_plain = compress_text(records, mode="hybrid")
  hybrid_seconds += time.perf_counter() - start
  profile_results["hybrid"] += len(hybrid_plain)
  assert decompress_text(hybrid_plain) == records

  start = time.perf_counter()
  hybrid_with_profile = compress_text(
      records, mode="hybrid", template_profile=template_profile
  )
  hybrid_profile_seconds += time.perf_counter() - start
  profile_results["hybrid_profile"] += len(hybrid_with_profile)
  assert decompress_text(
      hybrid_with_profile, template_profile=template_profile
  ) == records

print(
    f"Dateien: {len(profile_files)} x 50 Zeilen | "
    f"Profil einmalig: {len(template_profile)} B"
)
print(f"Zlib Standard: {profile_results['zlib']} B")
print(
    "Zlib mit geteiltem Profil-Woerterbuch: "
    f"{profile_results['zlib_shared_dictionary']} B"
)
print(
    f"Hybrid ohne Profil: {profile_results['hybrid']} B "
    f"({hybrid_seconds:.2f} s)"
)
print(
    f"Hybrid mit Profil: {profile_results['hybrid_profile']} B Daten + "
    f"{len(template_profile)} B Profil = "
    f"{profile_results['hybrid_profile'] + len(template_profile)} B "
    f"({hybrid_profile_seconds:.2f} s)"
)
print("Alle Hybrid-Dateien verlustfrei:", True)

max_sample = profile_files[0].splitlines(keepends=True)[:12]
max_records = "".join(max_sample)
for label, profile in (
    ("ohne Profil", None),
    ("mit Profil", template_profile),
):
  start = time.perf_counter()
  max_encoded = compress_text(
      max_records, mode="max", template_profile=profile
  )
  elapsed = time.perf_counter() - start
  restored = decompress_text(max_encoded, template_profile=profile)
  print(
      f"Max {label}: {len(max_encoded)} B, "
      f"Codec-ID {max_encoded[5]}, {elapsed:.2f} s, "
      f"verlustfrei={restored == max_records}"
  )
