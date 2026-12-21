import lzma

from phrc.sequence_mapping.sequence_detection import find_raw_sequences

def build_optimal_dynamic_tokens(
    text: str, token_cost: int = 1
) -> tuple[list[str], dict[str, int]]:
  raw = find_raw_sequences(text, max_len=48)
  candidates = []

  for seq, count in raw.items():
    if "\x00" in seq:
      continue
    seq_len = len(seq.encode("utf-8"))
    savings = (seq_len * count) - (seq_len + 2 + count * token_cost)
    if savings > 0:
      candidates.append((savings, seq))

  candidates.sort(reverse=True)

  working_text = text
  header_list = []

  for _, seq in candidates:
    if len(header_list) >= 254:
      break
    real_count = working_text.count(seq)
    if real_count < 2:
      continue
    seq_len = len(seq.encode("utf-8"))
    real_savings = (seq_len * real_count) - (
        seq_len + 2 + real_count * token_cost
    )
    if real_savings > 0:
      header_list.append(seq)
      working_text = working_text.replace(seq, "\x00")

  items = []
  i = 0
  n = len(text)
  trie = {}
  for idx, seq in enumerate(header_list):
    node = trie
    for ch in seq:
      node = node.setdefault(ch, {})
    node["_id"] = idx

  while i < n:
    node = trie
    j = i
    best_id = None
    best_j = i
    while j < n and text[j] in node:
      node = node[text[j]]
      j += 1
      if "_id" in node:
        best_id = node["_id"]
        best_j = j
    if best_id is not None:
      items.append((True, best_id))
      i = best_j
    else:
      items.append((False, text[i]))
      i += 1

  while len(header_list) < 254 and len(items) >= 2:
    pair_counts = {}
    for idx in range(len(items) - 1):
      pair = (items[idx], items[idx + 1])
      pair_counts[pair] = pair_counts.get(pair, 0) + 1

    best_pair = None
    best_savings = 0
    for pair, count in pair_counts.items():
      if count < 2:
        continue
      p1_str = header_list[pair[0][1]] if pair[0][0] else pair[0][1]
      p2_str = header_list[pair[1][1]] if pair[1][0] else pair[1][1]
      combined_str = p1_str + p2_str
      raw_len = len(combined_str.encode("utf-8"))
      savings = (count * 2) - (raw_len + 2 + count * 1)
      if savings > best_savings:
        best_savings = savings
        best_pair = pair

    if best_pair is None:
      break

    p1_str = header_list[best_pair[0][1]] if best_pair[0][0] else best_pair[0][1]
    p2_str = header_list[best_pair[1][1]] if best_pair[1][0] else best_pair[1][1]
    new_token_id = len(header_list)
    header_list.append(p1_str + p2_str)

    new_items = []
    idx = 0
    while idx < len(items):
      if idx < len(items) - 1 and (items[idx], items[idx + 1]) == best_pair:
        new_items.append((True, new_token_id))
        idx += 2
      else:
        new_items.append(items[idx])
        idx += 1
    items = new_items

  header_list.sort(key=len, reverse=True)
  token_map = {seq: idx for idx, seq in enumerate(header_list)}
  return header_list, token_map


def only_dynamic_encode(
    text: str, header_list: list[str], token_map: dict[str, int]
) -> bytes:
  raw_header = bytearray()
  for seq in header_list:
    raw_seq = seq.encode("utf-8")
    raw_header.extend(len(raw_seq).to_bytes(2, "big"))
    raw_header.extend(raw_seq)

  comp_header = lzma.compress(bytes(raw_header))
  if len(comp_header) < len(raw_header):
    header_block = (
        b"\x01" + len(comp_header).to_bytes(4, "big") + comp_header
    )
  else:
    header_block = (
        b"\x00" + len(raw_header).to_bytes(4, "big") + bytes(raw_header)
    )

  items = []
  i = 0
  n = len(text)
  while i < n:
    matched = False
    for seq in header_list:
      if text.startswith(seq, i):
        items.append((True, bytes([token_map[seq]])))
        i += len(seq)
        matched = True
        break
    if not matched:
      for b in text[i].encode("utf-8"):
        items.append((False, bytes([b])))
      i += 1

  body = bytearray()
  for start in range(0, len(items), 8):
    chunk = items[start : start + 8]
    mask = 0
    for bit_idx, (is_token, _) in enumerate(chunk):
      if is_token:
        mask |= 1 << bit_idx
    body.append(mask)
    for _, raw_byte in chunk:
      body.extend(raw_byte)

  return header_block + bytes(body)

def only_dynamic_decode(data: bytes) -> str:
  if not data:
    raise ValueError("Leere Dynamic-Sequenzdaten")
  is_compressed = data[0] == 1
  header_len = int.from_bytes(data[1:5], "big")
  header_payload = data[5 : 5 + header_len]
  i = 5 + header_len

  raw_header = (
      lzma.decompress(header_payload) if is_compressed else header_payload
  )

  header_list = []
  h_idx = 0
  while h_idx < len(raw_header):
    length = int.from_bytes(raw_header[h_idx : h_idx + 2], "big")
    h_idx += 2
    header_list.append(raw_header[h_idx : h_idx + length].decode("utf-8"))
    h_idx += length

  out = bytearray()
  n = len(data)
  while i < n:
    mask = data[i]
    i += 1
    for bit_idx in range(8):
      if i >= n:
        break
      val = data[i]
      i += 1
      if mask & (1 << bit_idx):
        out.extend(header_list[val].encode("utf-8"))
      else:
        out.append(val)

  return out.decode("utf-8")
