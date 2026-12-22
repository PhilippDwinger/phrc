import re
import zlib

_MAGIC = b"SEGM\x01"
_PROFILE_MAGIC = b"PHRP\x01"
_RAW_TEMPLATE = 0xFFFF
_PROFILE_RAW_TEMPLATE = 0xFF
_FIELD_PATTERN = re.compile(
    r'(?P<prefix>(?:^|[\s|,;{])"?[\w.-]+"?\s*[:=]\s*)'
    r'(?P<value>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|.*?)'
    r'(?=(?:[\s|,;]+"?[\w.-]+"?\s*[:=]\s*)|$)'
)


def _split_fields(line: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
  fixed_parts = []
  values = []
  position = 0
  for match in _FIELD_PATTERN.finditer(line):
    start, end = match.span("value")
    if start < position:
      continue
    value = match.group("value")
    if not value:
      continue
    fixed_parts.append(line[position:start])
    values.append(value)
    position = end
  if len(values) < 2:
    return None
  fixed_parts.append(line[position:])
  return tuple(fixed_parts), tuple(values)


def _write_bytes(output: bytearray, value: bytes) -> None:
  output.extend(len(value).to_bytes(4, "big"))
  output.extend(value)


def _varint_size(value: int) -> int:
  return max(1, (value.bit_length() + 6) // 7)


def _write_varint(output: bytearray, value: int) -> None:
  while value >= 0x80:
    output.append((value & 0x7F) | 0x80)
    value >>= 7
  output.append(value)


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
  value = 0
  shift = 0
  while offset < len(data) and shift <= 28:
    byte = data[offset]
    offset += 1
    value |= (byte & 0x7F) << shift
    if byte < 0x80:
      return value, offset
    shift += 7
  raise ValueError("Ungültige oder abgeschnittene Template-Länge")


def _read_bytes(data: bytes, offset: int) -> tuple[bytes, int]:
  if offset + 4 > len(data):
    raise ValueError("Abgeschnittene Template-Segmentdaten")
  length = int.from_bytes(data[offset : offset + 4], "big")
  offset += 4
  end = offset + length
  if end > len(data):
    raise ValueError("Abgeschnittene Template-Segmentdaten")
  return data[offset:end], end


def _write_profile_parts(output: bytearray, template: tuple[str, ...]) -> None:
  output.extend((len(template) - 1).to_bytes(2, "big"))
  for part in template:
    _write_bytes(output, part.encode("utf-8"))


def _read_profile(data: bytes) -> tuple[tuple[str, ...], ...]:
  if not data.startswith(_PROFILE_MAGIC):
    raise ValueError("Ungültiger Template-Profil-Header")
  offset = len(_PROFILE_MAGIC)
  if offset + 2 > len(data):
    raise ValueError("Abgeschnittenes Template-Profil")
  count = int.from_bytes(data[offset : offset + 2], "big")
  offset += 2
  templates = []
  for _ in range(count):
    if offset + 2 > len(data):
      raise ValueError("Abgeschnittenes Template-Profil")
    slots = int.from_bytes(data[offset : offset + 2], "big")
    offset += 2
    parts = []
    for _ in range(slots + 1):
      part, offset = _read_bytes(data, offset)
      parts.append(part.decode("utf-8"))
    templates.append(tuple(parts))
  if offset != len(data):
    raise ValueError("Unerwartete Daten im Template-Profil")
  return tuple(templates)


def build_template_profile(text: str) -> bytes:
  counts: dict[tuple[str, ...], int] = {}
  for line in text.splitlines(keepends=True):
    parsed = _split_fields(line)
    if parsed is not None:
      fixed_parts, _ = parsed
      counts[fixed_parts] = counts.get(fixed_parts, 0) + 1

  templates = [
      template for template, count in counts.items() if count >= 2
  ][:_PROFILE_RAW_TEMPLATE]
  if not templates:
    raise ValueError("Keine wiederverwendbaren Schlüssel-Wert-Templates gefunden")

  profile = bytearray(_PROFILE_MAGIC)
  profile.extend(len(templates).to_bytes(2, "big"))
  for template in templates:
    _write_profile_parts(profile, template)
  return bytes(profile)


def profile_template_encode(text: str, profile: bytes) -> bytes:
  templates = _read_profile(profile)
  if len(templates) > _PROFILE_RAW_TEMPLATE:
    raise ValueError("Das Template-Profil enthält zu viele Vorlagen")
  template_ids = {template: index for index, template in enumerate(templates)}
  raw = bytearray()
  raw.extend(len(text.splitlines(keepends=True)).to_bytes(4, "big"))
  for line in text.splitlines(keepends=True):
    parsed = _split_fields(line)
    if parsed is None or parsed[0] not in template_ids:
      raw.append(_PROFILE_RAW_TEMPLATE)
      encoded_line = line.encode("utf-8")
      _write_varint(raw, len(encoded_line))
      raw.extend(encoded_line)
      continue

    fixed_parts, values = parsed
    encoded_values = [value.encode("utf-8") for value in values]
    template_cost = 1 + sum(
        _varint_size(len(value)) + len(value) for value in encoded_values
    )
    encoded_line = line.encode("utf-8")
    raw_cost = 1 + _varint_size(len(encoded_line)) + len(encoded_line)
    if template_cost >= raw_cost:
      raw.append(_PROFILE_RAW_TEMPLATE)
      _write_varint(raw, len(encoded_line))
      raw.extend(encoded_line)
      continue

    raw.append(template_ids[fixed_parts])
    for value in encoded_values:
      _write_varint(raw, len(value))
      raw.extend(value)
  return zlib.compress(bytes(raw), level=9)


def profile_template_decode(data: bytes, profile: bytes) -> str:
  templates = _read_profile(profile)
  raw = zlib.decompress(data)
  if len(raw) < 4:
    raise ValueError("Abgeschnittene profilbasierte Template-Daten")
  record_count = int.from_bytes(raw[:4], "big")
  offset = 4
  output = []
  for _ in range(record_count):
    if offset >= len(raw):
      raise ValueError("Abgeschnittene profilbasierte Template-Daten")
    template_id = raw[offset]
    offset += 1
    if template_id == _PROFILE_RAW_TEMPLATE:
      length, offset = _read_varint(raw, offset)
      end = offset + length
      if end > len(raw):
        raise ValueError("Abgeschnittene profilbasierte Template-Daten")
      line = raw[offset:end]
      offset = end
      output.append(line.decode("utf-8"))
      continue
    if template_id >= len(templates):
      raise ValueError("Ungültige Template-Profil-ID")
    parts = templates[template_id]
    line = [parts[0]]
    for part in parts[1:]:
      length, offset = _read_varint(raw, offset)
      end = offset + length
      if end > len(raw):
        raise ValueError("Abgeschnittene profilbasierte Template-Daten")
      value = raw[offset:end]
      offset = end
      line.extend((value.decode("utf-8"), part))
    output.append("".join(line))
  if offset != len(raw):
    raise ValueError("Unerwartete Daten nach profilbasierten Templates")
  return "".join(output)


def template_encode(text: str) -> bytes | None:
  lines = text.splitlines(keepends=True)
  templates: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
  parsed_lines = []

  for line in lines:
    parsed = _split_fields(line)
    if parsed is None:
      parsed_lines.append((None, line))
      continue
    fixed_parts, values = parsed
    templates.setdefault(fixed_parts, []).append(values)
    parsed_lines.append((fixed_parts, values))

  reusable = [
      (template, records)
      for template, records in templates.items()
      if len(records) >= 2
  ][: _RAW_TEMPLATE - 1]
  if not reusable:
    return None
  template_ids = {template: index for index, (template, _) in enumerate(reusable)}

  raw = bytearray(_MAGIC)
  raw.extend(len(reusable).to_bytes(2, "big"))
  for template, _ in reusable:
    raw.extend((len(template) - 1).to_bytes(2, "big"))
    for fixed_part in template:
      _write_bytes(raw, fixed_part.encode("utf-8"))

  raw.extend(len(parsed_lines).to_bytes(4, "big"))
  for parsed in parsed_lines:
    fixed_parts, values = parsed
    if fixed_parts not in template_ids:
      raw.extend(_RAW_TEMPLATE.to_bytes(2, "big"))
      line = values if isinstance(values, str) else "".join(
          fixed_parts[index] + values[index]
          for index in range(len(values))
      ) + fixed_parts[-1]
      _write_bytes(raw, line.encode("utf-8"))
      continue

    raw.extend(template_ids[fixed_parts].to_bytes(2, "big"))
    for value in values:
      _write_bytes(raw, value.encode("utf-8"))

  return zlib.compress(bytes(raw), level=9)


def template_decode(data: bytes) -> str:
  raw = zlib.decompress(data)
  if not raw.startswith(_MAGIC):
    raise ValueError("Ungültiger Template-Segment-Header")
  offset = len(_MAGIC)
  if offset + 2 > len(raw):
    raise ValueError("Abgeschnittene Template-Segmentdaten")
  template_count = int.from_bytes(raw[offset : offset + 2], "big")
  offset += 2

  templates = []
  for _ in range(template_count):
    if offset + 2 > len(raw):
      raise ValueError("Abgeschnittene Template-Segmentdaten")
    slot_count = int.from_bytes(raw[offset : offset + 2], "big")
    offset += 2
    parts = []
    for _ in range(slot_count + 1):
      part, offset = _read_bytes(raw, offset)
      parts.append(part.decode("utf-8"))
    templates.append(tuple(parts))

  if offset + 4 > len(raw):
    raise ValueError("Abgeschnittene Template-Segmentdaten")
  record_count = int.from_bytes(raw[offset : offset + 4], "big")
  offset += 4
  output = []
  for _ in range(record_count):
    if offset + 2 > len(raw):
      raise ValueError("Abgeschnittene Template-Segmentdaten")
    template_id = int.from_bytes(raw[offset : offset + 2], "big")
    offset += 2
    if template_id == _RAW_TEMPLATE:
      line, offset = _read_bytes(raw, offset)
      output.append(line.decode("utf-8"))
      continue
    if template_id >= len(templates):
      raise ValueError("Ungültige Template-ID")

    parts = templates[template_id]
    line = [parts[0]]
    for part in parts[1:]:
      value, offset = _read_bytes(raw, offset)
      line.extend((value.decode("utf-8"), part))
    output.append("".join(line))
  if offset != len(raw):
    raise ValueError("Unerwartete Daten nach Template-Segmenten")
  return "".join(output)
