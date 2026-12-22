# PhiliRecipe (.phrc)

Ein universelles, rezeptbasiertes Daten- und Kompressionsformat entwickelt in Python.

## Konzept: SequenceMapping
- **System-Sequenzen:** Fest hinterlegte Tokens für häufige Begriffe (0 Bytes Overhead).
- **Eigene Sequenzen:** Dynamisches Wörterbuch für wiederkehrende Muster in den Daten.

## Komprimieren und Dekomprimieren

Standardmäßig verwendet die API **Hybrid**. Das Template-Segment-Encoding wird
ebenfalls geprüft und verwendet, wenn es kleiner ist.

```python
from phrc import compress_text, decompress_text

encoded = compress_text("Wiederkehrender Text " * 100)
original = decompress_text(encoded)
```

Der Modus kann explizit gewählt werden: `static` und `dynamic` verwenden
ausschließlich ihren benannten Codec. `hybrid` ist der Standard. `max` probiert
alle implementierten PHRC-Wege, einschließlich der gründlicheren Max-Suche, und
nimmt die kleinste Ausgabe. `auto` komprimiert repräsentative Textproben mit den
schnelleren Optionen, schätzt damit den passendsten Codec und kodiert dann den
gesamten Text nur mit diesem Codec. `template` aktiviert direkt die
Segmentierung wiederholter Schlüssel-Wert-Zeilen und meldet einen Fehler, wenn
keine wiederverwendbare Vorlage gefunden wird.

```python
encoded = compress_text(text, mode="auto")
```

Für statische Codecs muss beim Dekodieren dasselbe statische Wörterbuch verfügbar
sein. Der gespeicherte Fingerabdruck erkennt inkompatible Wörterbücher. Hybrid
und Max überspringen bei Maps über 256 Einträgen die Codecs, deren Format
statische Token-IDs in einem Byte speichert.

### Geteiltes Template-Profil

Für viele Dateien mit demselben Zeilenformat kann ein Profil einmal aus
Beispieldaten erzeugt und separat an Sender und Empfänger verteilt werden. Die
komprimierten Dateien speichern dann vor allem Feldwerte statt jedes Mal die
Feldnamen und festen Textteile:

```python
from phrc import build_template_profile, compress_text, decompress_text

profile = build_template_profile(training_records)
encoded = compress_text(records, mode="hybrid", template_profile=profile)
restored = decompress_text(encoded, template_profile=profile)
```

Hybrid, Max und Auto vergleichen dieses Profil mit ihren eigenen PHRC-Verfahren.
Die Profil-ID wird in den Daten geprüft; ein fehlendes oder abweichendes Profil
führt zu einem klaren Fehler. Das Profil muss separat gespeichert und verteilt
werden. Beim Vergleich mit Zlib mit Wörterbuch sollte dasselbe Schema als
vorinstalliertes Wörterbuch auf beiden Seiten berücksichtigt werden.
