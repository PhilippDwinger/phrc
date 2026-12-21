import heapq
from pathlib import Path

def load_static_datasets() -> list[str]:
  base_dir = Path(__file__).resolve().parent / "sequence_map_data_set"
  prio_dict = {}

  if base_dir.exists():
    for csv_file in sorted(base_dir.glob("*.csv")):
      content = csv_file.read_text(encoding="utf-8")
      for entry in content.split(","):
        if ":" not in entry:
          continue
        seq, prio_str = entry.rsplit(":", 1)
        seq = seq.strip("\r\n")
        if seq:
          prio_dict[seq] = int(prio_str.strip())

  sorted_items = sorted(prio_dict.items(), key=lambda x: (-x[1], x[0]))
  return [seq for seq, _ in sorted_items[:256]]

def _build_static_huffman(static_list: list[str]):
  heap = []
  uid = 0
  n_stat = len(static_list)
  for idx in range(n_stat):
    weight = (n_stat - idx) * 10 + 100
    heapq.heappush(heap, (weight, uid, (True, idx)))
    uid += 1

  for b in range(256):
    weight = 50 if (48 <= b <= 57 or 65 <= b <= 122) else 10
    heapq.heappush(heap, (weight, uid, (False, b)))
    uid += 1

  while len(heap) > 1:
    w1, _, left = heapq.heappop(heap)
    w2, _, right = heapq.heappop(heap)
    heapq.heappush(heap, (w1 + w2, uid, (left, right)))
    uid += 1

  root = heap[0][2]
  codes = {}

  def walk(node, path):
    if isinstance(node[0], bool):
      codes[node] = path
      return
    walk(node[0], path + "0")
    walk(node[1], path + "1")

  walk(root, "")
  return codes, root

def only_static_encode(text: str, static_list: list[str] | None = None) -> bytes:
  if static_list is None:
    static_list = load_static_datasets()

  trie = {}
  for token_id, seq in enumerate(static_list):
    node = trie
    for ch in seq:
      if ch not in node:
        node[ch] = {}
      node = node[ch]
    node["_id"] = token_id

  n = len(text)
  dp_cost = [0] * (n + 1)
  dp_choice = [None] * (n + 1)

  codes, _ = _build_static_huffman(static_list)

  for i in range(n - 1, -1, -1):
    raw_b = text[i].encode("utf-8")
    char_bits = sum(len(codes[(False, b)]) for b in raw_b)
    best_cost = char_bits + dp_cost[i + 1]
    best_choice = (False, 1, None)

    node = trie
    j = i
    while j < n and text[j] in node:
      node = node[text[j]]
      j += 1
      if "_id" in node:
        seq_len = j - i
        cost = len(codes[(True, node["_id"])]) + dp_cost[j]
        if cost < best_cost:
          best_cost = cost
          best_choice = (True, seq_len, node["_id"])

    dp_cost[i] = best_cost
    dp_choice[i] = best_choice

  bit_chunks = []
  i = 0
  while i < n:
    is_token, step_len, token_id = dp_choice[i]
    if is_token:
      bit_chunks.append(codes[(True, token_id)])
    else:
      for b in text[i].encode("utf-8"):
        bit_chunks.append(codes[(False, b)])
    i += step_len

  bitstream = "".join(bit_chunks)
  pad_len = (8 - (len(bitstream) % 8)) % 8
  bitstream += "0" * pad_len

  out = bytearray([pad_len])
  for k in range(0, len(bitstream), 8):
    out.append(int(bitstream[k : k + 8], 2))

  return bytes(out)

def only_static_decode(data: bytes, static_list: list[str] | None = None) -> str:
  if static_list is None:
    static_list = load_static_datasets()

  _, root = _build_static_huffman(static_list)
  pad_len = data[0]
  bitstream = "".join(f"{b:08b}" for b in data[1:])
  if pad_len:
    bitstream = bitstream[:-pad_len]

  out = bytearray()
  node = root
  for bit in bitstream:
    node = node[0] if bit == "0" else node[1]
    if isinstance(node[0], bool):
      is_token, val = node
      if is_token:
        out.extend(static_list[val].encode("utf-8"))
      else:
        out.append(val)
      node = root

  return out.decode("utf-8")
