# PhiliRecipe (.phrc)

Ein universelles, rezeptbasiertes Daten- und Kompressionsformat entwickelt in Python.

## Konzept: SequenceMapping
- **System-Sequenzen:** Fest hinterlegte Tokens für häufige Begriffe (0 Bytes Overhead).
- **Eigene Sequenzen:** Dynamisches Wörterbuch für wiederkehrende Muster in den Daten.
