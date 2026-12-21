import heapq
import zlib
from phrc.sequence_mapping.sequence_detection import find_raw_sequences
from phrc.sequence_mapping.static_sequences import load_static_datasets

def _build_huffman_from_counts(counts: dict[tuple[int, int], int]):
  if not counts:
    return {}, None
  if len(counts) == 1:
    only_sym = next(iter(counts))
    return {only_sym: "0"}, (only_sym, None)

  heap = []
  uid = 0
  for sym, freq in sorted(counts.items()):
    heapq.heappush(heap, (freq, uid, sym))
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

def _default_counts(static_list: list[str], dynamic_list: list[str]):
  counts = {}
  n_stat = len(static_list)
  for idx in range(n_stat):
    counts[(0, idx)] = (n_stat - idx) * 10 + 100
  n_dyn = len(dynamic_list)
  for idx in range(n_dyn):
    counts[(1, idx)] = (n_dyn - idx) * 25 + 300
  for b in range(256):
    counts[(2, b)] = 50 if (48 <= b <= 57 or 65 <= b <= 122) else 10
  return counts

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
    char_bits = sum(len(codes.get((2, b), "0" * 8)) for b in raw_b)
    best_cost = char_bits + dp_cost[i + 1]
    best_choice = (2, 1, None)

    node = trie
    j = i
    while j < n and text[j] in node:
      node = node[text[j]]
      j += 1
      if "_tok" in node:
        kind, tok_id = node["_tok"]
        cost = len(codes.get((kind, tok_id), "0" * 6)) + dp_cost[j]
        if cost < best_cost:
          best_cost = cost
          best_choice = (kind, j - i, tok_id)

    dp_cost[i] = best_cost
    dp_choice[i] = best_choice

  return dp_choice

def _pack_bitstream(text: str, choices: list, codes: dict) -> bytes:
  bit_chunks = []
  i = 0
  n = len(text)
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

  out = bytearray([pad_len])
  for k in range(0, len(bitstream), 8):
    out.append(int(bitstream[k : k + 8], 2))
  return bytes(out)

def hybrid_encode(
    text: str, static_list: list[str] | None = None, stats: bool = False
):
  if static_list is None:
    static_list = load_static_datasets()

  base_codes, _ = _build_huffman_from_counts(_default_counts(static_list, []))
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

  raw = find_raw_sequences(uncovered_text, max_len=48)
  candidates = []
  for seq, count in raw.items():
    if "\x00" in seq:
      continue
    seq_bytes = len(seq.encode("utf-8"))
    savings = (seq_bytes * count) - (seq_bytes + 2 + count)
    if savings >= 3:
      candidates.append((savings, seq))

  candidates.sort(reverse=True)

  for _, seq in candidates:
    if len(dynamic_list) >= 64:
      break
    real_count = uncovered_text.count(seq)
    if real_count < 2:
      continue
    seq_bytes = len(seq.encode("utf-8"))
    if (seq_bytes * real_count) - (seq_bytes + 2 + real_count) >= 3:
      dynamic_list.append(seq)
      uncovered_text = uncovered_text.replace(seq, "\x00")

  mid_codes, _ = _build_huffman_from_counts(
      _default_counts(static_list, dynamic_list)
  )
  mid_choices = _optimal_parse(text, static_list, dynamic_list, mid_codes)

  seq_items = []
  i = 0
  while i < n:
    kind, step_len, tok_id = mid_choices[i]
    if kind == 0:
      seq_items.append((static_list[tok_id], len(mid_codes[(0, tok_id)])))
    elif kind == 1:
      seq_items.append((dynamic_list[tok_id], len(mid_codes[(1, tok_id)])))
    else:
      ch_str = text[i]
      ch_bits = sum(len(mid_codes[(2, b)]) for b in ch_str.encode("utf-8"))
      seq_items.append((ch_str, ch_bits))
    i += step_len

  while len(dynamic_list) < 96 and len(seq_items) >= 2:
    pair_stats = {}
    for idx in range(len(seq_items) - 1):
      pair = (seq_items[idx][0], seq_items[idx + 1][0])
      saved_bits = seq_items[idx][1] + seq_items[idx + 1][1]
      if pair not in pair_stats:
        pair_stats[pair] = [0, 0]
      pair_stats[pair][0] += 1
      pair_stats[pair][1] += saved_bits

    best_pair = None
    best_bit_gain = 0
    new_tok_bits = 7
    for pair, (count, old_total_bits) in pair_stats.items():
      if count < 3:
        continue
      combined = pair[0] + pair[1]
      if combined in dynamic_list or combined in static_list:
        continue
      header_bits = (len(combined.encode("utf-8")) + 2) * 8
      bit_gain = old_total_bits - (header_bits + count * new_tok_bits)
      if bit_gain > best_bit_gain:
        best_bit_gain = bit_gain
        best_pair = pair

    if best_pair is None:
      break

    combined_str = best_pair[0] + best_pair[1]
    dynamic_list.append(combined_str)

    new_seq_items = []
    idx = 0
    while idx < len(seq_items):
      if (
          idx < len(seq_items) - 1
          and (seq_items[idx][0], seq_items[idx + 1][0]) == best_pair
      ):
        new_seq_items.append((combined_str, new_tok_bits))
        idx += 2
      else:
        new_seq_items.append(seq_items[idx])
        idx += 1
    seq_items = new_seq_items

  fixed_codes, _ = _build_huffman_from_counts(
      _default_counts(static_list, dynamic_list)
  )
  fixed_choices = _optimal_parse(text, static_list, dynamic_list, fixed_codes)
  fixed_body = _pack_bitstream(text, fixed_choices, fixed_codes)

  raw_dyn = bytearray()
  raw_dyn.append(len(dynamic_list))
  for seq in dynamic_list:
    raw_seq = seq.encode("utf-8")
    raw_dyn.extend(len(raw_seq).to_bytes(2, "big"))
    raw_dyn.extend(raw_seq)

  if len(dynamic_list) == 0:
    fixed_total = b"\x00" + fixed_body
    fixed_header_len = 1
  else:
    comp_dyn = zlib.compress(bytes(raw_dyn), level=9)
    if len(comp_dyn) < len(raw_dyn):
      fixed_total = (
          b"\x01" + len(comp_dyn).to_bytes(4, "big") + comp_dyn + fixed_body
      )
      fixed_header_len = 5 + len(comp_dyn)
    else:
      fixed_total = (
          b"\x02"
          + len(raw_dyn).to_bytes(4, "big")
          + bytes(raw_dyn)
          + fixed_body
      )
      fixed_header_len = 5 + len(raw_dyn)

  real_counts = {}
  i = 0
  while i < n:
    kind, step_len, tok_id = fixed_choices[i]
    if kind in (0, 1):
      sym = (kind, tok_id)
      real_counts[sym] = real_counts.get(sym, 0) + 1
    else:
      for b in text[i].encode("utf-8"):
        sym = (2, b)
        real_counts[sym] = real_counts.get(sym, 0) + 1
    i += step_len

  adapt_choices = fixed_choices
  adapt_codes = fixed_codes
  for _ in range(8):
    adapt_counts = {}
    i = 0
    while i < n:
      kind, step_len, tok_id = adapt_choices[i]
      if kind in (0, 1):
        sym = (kind, tok_id)
        adapt_counts[sym] = adapt_counts.get(sym, 0) + 1
      else:
        for b in text[i].encode("utf-8"):
          sym = (2, b)
          adapt_counts[sym] = adapt_counts.get(sym, 0) + 1
      i += step_len

    new_codes, _ = _build_huffman_from_counts(adapt_counts)
    new_choices = _optimal_parse(text, static_list, dynamic_list, new_codes)
    if new_choices == adapt_choices:
      adapt_codes = new_codes
      break
    adapt_choices = new_choices
    adapt_codes = new_codes
  adapt_counts = {}
  i = 0
  while i < n:
    kind, step_len, tok_id = adapt_choices[i]
    if kind in (0, 1):
      sym = (kind, tok_id)
      adapt_counts[sym] = adapt_counts.get(sym, 0) + 1
    else:
      for b in text[i].encode("utf-8"):
        sym = (2, b)
        adapt_counts[sym] = adapt_counts.get(sym, 0) + 1
    i += step_len
  adapt_codes, _ = _build_huffman_from_counts(adapt_counts)
  real_counts = adapt_counts
  adapt_body = _pack_bitstream(text, adapt_choices, adapt_codes)

  raw_adapt_meta = bytearray(raw_dyn)
  raw_adapt_meta.extend(len(real_counts).to_bytes(2, "big"))
  for (kind, val), freq in sorted(real_counts.items()):
    raw_adapt_meta.append(kind)
    raw_adapt_meta.append(val)
    raw_adapt_meta.extend(freq.to_bytes(4, "big"))

  comp_adapt = zlib.compress(bytes(raw_adapt_meta), level=9)
  if len(comp_adapt) < len(raw_adapt_meta):
    adapt_total = (
        b"\x03"
        + len(comp_adapt).to_bytes(4, "big")
        + comp_adapt
        + adapt_body
    )
    adapt_header_len = 5 + len(comp_adapt)
  else:
    adapt_total = (
        b"\x04"
        + len(raw_adapt_meta).to_bytes(4, "big")
        + bytes(raw_adapt_meta)
        + adapt_body
    )
    adapt_header_len = 5 + len(raw_adapt_meta)

  use_fixed = len(fixed_total) <= len(adapt_total)
  result_bytes = fixed_total if use_fixed else adapt_total

  if not stats:
    return result_bytes

  win_choices = fixed_choices if use_fixed else adapt_choices
  win_codes = fixed_codes if use_fixed else adapt_codes
  win_header_bytes = fixed_header_len if use_fixed else adapt_header_len

  stat_count = 0
  dyn_count = 0
  raw_count = 0
  stat_orig_bytes = 0
  dyn_orig_bytes = 0
  raw_orig_bytes = 0
  stat_comp_bits = 0
  dyn_comp_bits = 0
  raw_comp_bits = 0

  i = 0
  while i < n:
    kind, step_len, tok_id = win_choices[i]
    orig_b = len(text[i : i + step_len].encode("utf-8"))
    if kind == 0:
      stat_count += 1
      stat_orig_bytes += orig_b
      stat_comp_bits += len(win_codes[(0, tok_id)])
    elif kind == 1:
      dyn_count += 1
      dyn_orig_bytes += orig_b
      dyn_comp_bits += len(win_codes[(1, tok_id)])
    else:
      raw_count += 1
      raw_orig_bytes += orig_b
      raw_comp_bits += sum(
          len(win_codes[(2, b)]) for b in text[i].encode("utf-8")
      )
    i += step_len

  total_seq_tokens = stat_count + dyn_count
  stat_pct = (stat_count / total_seq_tokens * 100) if total_seq_tokens else 0.0
  dyn_pct = (dyn_count / total_seq_tokens * 100) if total_seq_tokens else 0.0

  stat_out_bytes = round(stat_comp_bits / 8, 1)
  stat_out_bytes = round(stat_comp_bits / 8, 1)
  dyn_out_bytes = round((dyn_comp_bits / 8) + win_header_bytes, 1)
  raw_out_bytes = round(raw_comp_bits / 8, 1)

  info = {
      "static_tokens_used": stat_count,
      "dynamic_tokens_used": dyn_count,
      "raw_chars_used": raw_count,
      "static_share_pct": round(stat_pct, 1),
      "dynamic_share_pct": round(dyn_pct, 1),
      "static_original_bytes": stat_orig_bytes,
      "static_compressed_bytes": stat_out_bytes,
      "static_saved_bytes": round(stat_orig_bytes - stat_out_bytes, 1),
      "dynamic_original_bytes": dyn_orig_bytes,
      "dynamic_compressed_bytes_incl_header": dyn_out_bytes,
      "dynamic_saved_bytes": round(dyn_orig_bytes - dyn_out_bytes, 1),
      "raw_bytes_compressed": raw_out_bytes,
  }
  return result_bytes, info

def hybrid_decode(data: bytes, static_list: list[str] | None = None) -> str:
  if static_list is None:
    static_list = load_static_datasets()

  mode = data[0]
  if mode == 0:
    dynamic_list = []
    i = 1
    _, root = _build_huffman_from_counts(_default_counts(static_list, []))
  elif mode in (1, 2):
    meta_len = int.from_bytes(data[1:5], "big")
    payload = data[5 : 5 + meta_len]
    i = 5 + meta_len
    raw = zlib.decompress(payload) if mode == 1 else payload
    n_dyn = raw[0]
    idx = 1
    dynamic_list = []
    for _ in range(n_dyn):
      s_len = int.from_bytes(raw[idx : idx + 2], "big")
      idx += 2
      dynamic_list.append(raw[idx : idx + s_len].decode("utf-8"))
      idx += s_len
    _, root = _build_huffman_from_counts(
        _default_counts(static_list, dynamic_list)
    )
  else:
    meta_len = int.from_bytes(data[1:5], "big")
    payload = data[5 : 5 + meta_len]
    i = 5 + meta_len
    raw = zlib.decompress(payload) if mode == 3 else payload
    n_dyn = raw[0]
    idx = 1
    dynamic_list = []
    for _ in range(n_dyn):
      s_len = int.from_bytes(raw[idx : idx + 2], "big")
      idx += 2
      dynamic_list.append(raw[idx : idx + s_len].decode("utf-8"))
      idx += s_len
    n_counts = int.from_bytes(raw[idx : idx + 2], "big")
    idx += 2
    real_counts = {}
    for _ in range(n_counts):
      kind = raw[idx]
      val = raw[idx + 1]
      freq = int.from_bytes(raw[idx + 2 : idx + 6], "big")
      idx += 6
      real_counts[(kind, val)] = freq
    _, root = _build_huffman_from_counts(real_counts)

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
