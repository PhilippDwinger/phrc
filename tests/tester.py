import zlib
import phrc
import sequence_mapping
from sequence_mapping.dynamic_sequences import (
    build_optimal_dynamic_tokens,
    only_dynamic_decode,
    only_dynamic_encode,
)
from sequence_mapping.hybrid_sequences import (
    hybrid_decode,
    hybrid_encode,
)
from sequence_mapping.static_sequences import (
    load_static_datasets,
    only_static_decode,
    only_static_encode,
)

Text = """[2026-12-21 10:01:12] INFO | service: auth-api | user: Anna | stadt: Berlin | rolle: Admin | status: 200 | msg: Login erfolgreich
[2026-12-21 10:01:15] INFO | service: order-api | user: Lukas | stadt: Berlin | rolle: User | status: 200 | msg: Bestellung erstellt
[2026-12-21 10:01:18] WARN | service: payment-api | user: Anna | stadt: Hamburg | rolle: User | status: 402 | msg: Zahlung ausstehend
[2026-12-21 10:01:22] INFO | service: auth-api | user: Mia | stadt: Berlin | rolle: Admin | status: 200 | msg: Login erfolgreich
[2026-12-21 10:01:25] ERROR | service: payment-api | user: Lukas | stadt: Hamburg | rolle: User | status: 500 | msg: Verbindung zum Gateway fehlgeschlagen
[2026-12-21 10:01:30] INFO | service: order-api | user: Anna | stadt: Berlin | rolle: Admin | status: 200 | msg: Bestellung erstellt
[2026-12-21 10:01:33] INFO | service: auth-api | user: Lukas | stadt: Berlin | rolle: User | status: 200 | msg: Login erfolgreich
[2026-12-21 10:01:38] WARN | service: order-api | user: Mia | stadt: Muenchen | rolle: User | status: 404 | msg: Artikel nicht gefunden
[2026-12-21 10:01:41] INFO | service: auth-api | user: Anna | stadt: Berlin | rolle: Admin | status: 200 | msg: Token erneuert
[2026-12-21 10:01:45] ERROR | service: payment-api | user: Lukas | stadt: Hamburg | rolle: User | status: 500 | msg: Verbindung zum Gateway fehlgeschlagen
[2026-12-21 10:01:49] INFO | service: order-api | user: Mia | stadt: Berlin | rolle: Admin | status: 200 | msg: Bestellung erstellt
[2026-12-21 10:01:52] INFO | service: auth-api | user: Lukas | stadt: Berlin | rolle: User | status: 200 | msg: Login erfolgreich
[2026-12-21 10:01:56] WARN | service: payment-api | user: Anna | stadt: Hamburg | rolle: User | status: 402 | msg: Zahlung ausstehend
[2026-12-21 10:02:01] INFO | service: order-api | user: Mia | stadt: Muenchen | rolle: User | status: 200 | msg: Bestellung erstellt"""

header_list, token_map = build_optimal_dynamic_tokens(text=Text, token_cost=1)
dyn_data = only_dynamic_encode(Text, header_list, token_map)
dyn_decoded = only_dynamic_decode(dyn_data)

static_list = load_static_datasets()
stat_data = only_static_encode(Text, static_list)
stat_decoded = only_static_decode(stat_data, static_list)

hyb_data = hybrid_encode(Text, static_list)
hyb_decoded = hybrid_decode(hyb_data, static_list)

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
