def find_raw_sequences(text: str) -> dict[str, int]:
  n = len(text)
  results = {}
  seen = set()

  for i in range(n):
    for j in range(i + 2, n + 1):
      sub = text[i:j]
      if sub in seen:
        continue
      seen.add(sub)

      count = text.count(sub)
      if count > 1:
        results[sub] = count
      else:
        break

  return dict(sorted(results.items(), key=lambda x: x[1], reverse=True))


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

