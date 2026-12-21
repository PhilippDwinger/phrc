import heapq
import lzma
from phrc.sequence_mapping.sequence_detection import find_raw_sequences
from phrc.sequence_mapping.static_sequences import load_static_datasets

def _build_hybrid_huffman(static_list: list[str], dynamic_list: list[str]):
  heap = []
  uid = 0

  n_stat = len(static_list)
  for idx in range(n_stat):
    weight = (n_stat - idx) * 10 + 100
    heapq.heappush(heap, (weight, uid, (0, idx)))
    uid += 1

  n_dyn = len(dynamic_list)
  for idx in range(n_dyn):
    weight = (n_dyn - idx) * 25 + 300
    heapq.heappush(heap, (weight, uid, (1, idx)))
    uid += 1

  for b in range(256):
    weight = 50 if (48 <= b <= 57 or 65 <= b <= 122) else 10
    heapq.heappush(heap, (weight, uid, (2, b)))
    uid += 1

  while len(heap) > 1:
    w1, _, left = heapq.heappop(heap)
    w2, _, right = heapq.heappop(heap)
    heapq.heappush(heap, (w1 + w2, uid, (left, right)))
    uid += 1

  root = heap[0][2]
  codes = {}

  def walk(node, path):
    if isinstance(node[0], int):
      codes[node] = path
      return
    walk(node[0], path + "0")
    walk(node[1], path + "1")

  walk(root, "")
  return codes, root

def _optimal_parse(
    text: str, static_list: list[str], dynamic_list: list[str], codes: dict
):
  trie = {}
  for idx, seq in enumerate(static_list):
    node = trie
    for ch in seq:
      node = node.setdefault(ch, {})
    node["_tok"] = (0, idx)

  for idx, seq in enumerate(dynamic_list):
    node = trie
    for ch in seq:
      node = node.setdefault(ch, {})
    node["_tok"] = (1, idx)

  n = len(text)
  dp_cost = [0] * (n + 1)
  dp_choice = [None] * (n + 1)

  for i in range(n - 1, -1, -1):
    raw_b = text[i].encode("utf-8")
    char_bits = sum(len(codes[(2, b)]) for b in raw_b)
    best_cost = char_bits + dp_cost[i + 1]
    best_choice = (2, 1, None)

    node = trie
    j = i
    while j < n and text[j] in node:
      node = node[text[j]]
      j += 1
      if "_tok" in node:
        kind, tok_id = node["_tok"]
        cost = len(codes[(kind, tok_id)]) + dp_cost[j]
        if cost < best_cost:
          best_cost = cost
          best_choice = (kind, j - i, tok_id)

    dp_cost[i] = best_cost
    dp_choice[i] = best_choice

  return dp_choice

def hybrid_encode(text: str, static_list: list[str] | None = None) -> bytes:
  if static_list is None:
    static_list = load_static_datasets()

  base_codes, _ = _build_hybrid_huffman(static_list, [])
  base_choices = _optimal_parse(text, static_list, [], base_codes)

  uncovered_chunks = []
  curr = []
  i = 0
  n = len(text)
  while i < n:
    kind, step_len, _ = base_choices[i]
    if kind == 2:
      curr.append(text[i])
    else:
      if curr:
        uncovered_chunks.append("".join(curr))
        curr = []
    i += step_len
  if curr:
    uncovered_chunks.append("".join(curr))

  uncovered_text = "\x00".join(uncovered_chunks)
  dynamic_list = []

  for _ in range(128):
    raw = find_raw_sequences(uncovered_text)
    if not raw:
      break

    best_seq = None
    best_savings = 0
    for seq, count in raw.items():
      if "\x00" in seq:
        continue
      seq_bytes = len(seq.encode("utf-8"))
      savings = (seq_bytes * count) - (seq_bytes + 2 + count)
      if savings > best_savings:
        best_savings = savings
        best_seq = seq

    if best_seq is None:
      break

    dynamic_list.append(best_seq)
    uncovered_text = uncovered_text.replace(best_seq, "\x00")

  raw_header = bytearray()
  for seq in dynamic_list:
    raw_seq = seq.encode("utf-8")
    raw_header.extend(len(raw_seq).to_bytes(2, "big"))
    raw_header.extend(raw_seq)

  if not raw_header:
    header_block = b"\x00"
  else:
    comp_header = lzma.compress(bytes(raw_header))
    if len(comp_header) < len(raw_header):
      header_block = (
          b"\x01" + len(comp_header).to_bytes(4, "big") + comp_header
      )
    else:
      header_block = (
          b"\x02" + len(raw_header).to_bytes(4, "big") + bytes(raw_header)
      )

  codes, _ = _build_hybrid_huffman(static_list, dynamic_list)
  choices = _optimal_parse(text, static_list, dynamic_list, codes)

  bit_chunks = []
  i = 0
  while i < n:
    kind, step_len, tok_id = choices[i]
    if kind in (0, 1):
      bit_chunks.append(codes[(kind, tok_id)])
    else:
      for b in text[i].encode("utf-8"):
        bit_chunks.append(codes[(2, b)])
    i += step_len

  bitstream = "".join(bit_chunks)
  pad_len = (8 - (len(bitstream) % 8)) % 8
  bitstream += "0" * pad_len

  body = bytearray([pad_len])
  for k in range(0, len(bitstream), 8):
    body.append(int(bitstream[k : k + 8], 2))

  return header_block + bytes(body)

def hybrid_decode(data: bytes, static_list: list[str] | None = None) -> str:
  if static_list is None:
    static_list = load_static_datasets()

  flag = data[0]
  if flag == 0:
    dynamic_list = []
    i = 1
  else:
    header_len = int.from_bytes(data[1:5], "big")
    header_payload = data[5 : 5 + header_len]
    i = 5 + header_len
    raw_header = (
        lzma.decompress(header_payload) if flag == 1 else header_payload
    )

    dynamic_list = []
    h_idx = 0
    while h_idx < len(raw_header):
      length = int.from_bytes(raw_header[h_idx : h_idx + 2], "big")
      h_idx += 2
      dynamic_list.append(raw_header[h_idx : h_idx + length].decode("utf-8"))
      h_idx += length

  _, root = _build_hybrid_huffman(static_list, dynamic_list)
  pad_len = data[i]
  bitstream = "".join(f"{b:08b}" for b in data[i + 1 :])
  if pad_len:
    bitstream = bitstream[:-pad_len]

  out = bytearray()
  node = root
  for bit in bitstream:
    node = node[0] if bit == "0" else node[1]
    if isinstance(node[0], int):
      kind, val = node
      if kind == 0:
        out.extend(static_list[val].encode("utf-8"))
      elif kind == 1:
        out.extend(dynamic_list[val].encode("utf-8"))
      else:
        out.append(val)
      node = root

  return out.decode("utf-8")
