def find_raw_sequences(text: str, max_len: int = 64) -> dict[str, int]:
  n = len(text)
  ergebnisse = {}
  gesehen = set()

  for i in range(n):
    limit = min(i + max_len + 1, n + 1)
    for j in range(i + 2, limit):
      teil = text[i:j]
      if teil in gesehen:
        continue
      gesehen.add(teil)

      anzahl = text.count(teil)
      if anzahl > 1:
        ergebnisse[teil] = anzahl
      else:
        break

  return dict(sorted(ergebnisse.items(), key=lambda x: x[1], reverse=True))



def filter_raw_sequences(sequences_dict: dict[str, int]) -> dict[str, int]:
  sorted_by_length = sorted(
      sequences_dict.items(), key=lambda x: len(x[0]), reverse=True
  )
  clean = {}

  for seq, count in sorted_by_length:
    is_fragment = any(
        seq in long_seq and long_count >= count
        for long_seq, long_count in clean.items()
    )
    if not is_fragment:
      clean[seq] = count

  return dict(sorted(clean.items(), key=lambda x: x[1], reverse=True))
