# A oder B – deinen Geschmack lernen

Zwei Clips laufen nebeneinander. Du drückst links oder rechts. Aus vielen Entscheidungen lernt der Rechner, was dich packt.

Führe die Befehle im Stammverzeichnis des Projekts aus. In den Beispielen steht `python` für `.venv/Scripts/python.exe` unter Windows oder `.venv/bin/python` unter macOS und Linux.

## 1. Clips schneiden

```
python ab/clips_schneiden.py <Video | Ordner | Link>
```

- Schneidet aus jedem Video 3-Sekunden-Clips, am liebsten um harte Schnitte herum.
- Links werden mit yt-dlp nach `ab/quellen/` geladen.
- Mehrmals aufrufen ist ok: es kommen nur neue Clips dazu.
- Ergebnis: `ab/clips/` und `ab/clips.json`.

## 2. Vektoren berechnen

```
python ab/einbetten.py
```

Rechnet für jeden neuen Clip einen Vektor (Bewegung und Stil) mit V-JEPA 2. Das dauert auf dem Prozessor etwa eine halbe Minute pro Clip. Beim ersten Mal wird das Modell geladen (1,3 GB, nach `ab/modelle/`).

## 3. Spielen

```
python ab/server.py
```

Dann im Browser öffnen: http://127.0.0.1:8765/ (öffnet sich nicht von selbst). Beenden mit Strg+C.

| Taste | Bedeutung |
|---|---|
| Pfeil links | linker Clip gewinnt |
| Pfeil rechts | rechter Clip gewinnt |
| Pfeil runter | beide egal |
| Leertaste | Pause / weiter (Videos und Zeitmessung) |
| M | Ton an / aus (wird gemerkt) |
| Rücktaste | letzte Entscheidung zurücknehmen |
| Esc | zurück zum Start |

Alles geht auch per Klick oder Tippen. Eine Runde hat standardmäßig 30 Paare.

**Satz gegen Satz:** Ein Clip läuft, darunter stehen zwei Beschreibungen. Du wählst die, die besser passt. Dafür braucht es die Datei `ab/saetze.json`. Ein Beispiel liegt in `ab/saetze.beispiel.json`. Ohne Datei zeigt der Modus einen Hinweis.

**Neu:**

- **Ton:** `python ab/ton_einfuegen.py` legt für Clips aus `ab/quellen/fremd/` Versionen mit Originalton in `ab/clips_ton/` an (`ab/clips/` bleibt unverändert). Der Server liefert automatisch die Tonfassung. Bei Clip gegen Clip spielen A und B abwechselnd je einmal durch; Maus drüber (oder Tastaturfokus) startet sofort den Clip. Lehnt der Browser Ton ab, läuft es stumm und „Ton einschalten“ erscheint.
- **Pause:** Leertaste oder Knopf oben. Pausierte Zeit zählt nicht in `antwortzeit_ms`.
- **Gemischt:** Auf dem Start empfohlen. Clip- und Satzrunden wechseln zufällig (nie mehr als dreimal derselbe Modus in Folge). Schon entschiedene Satz-Paare und schon gezeigte Clip-Paare kommen nicht wieder. Der Lauf endet erst, wenn nichts Neues mehr da ist; oben steht der Zähler „n entschieden“, Esc verlässt ihn jederzeit. Die Zeilen in `entscheidungen.jsonl` bleiben wie bisher (`modus` ist `clip` oder `satz`), dazu kommt `"lauf": "gemischt"`.
- **Server:** `--port <Zahl>` (Standard 8765) und `--entscheidungen <Datei>` (Standard `ab/entscheidungen.jsonl`), z. B. zum Testen.

Jede Entscheidung steht sofort in `ab/entscheidungen.jsonl`. Zurücknehmen löscht nichts, es kommt eine Zeile `"zurueck": true` dazu.

## 4. Geschmack lernen

```
python ab/geschmack.py trainieren        # braucht möglichst 40 oder mehr Entscheidungen
python ab/geschmack.py rangliste         # Clips nach Wert sortiert
python ab/geschmack.py bewerten <clip-id oder Datei.mp4>
python ab/geschmack.py naechste_paare 30 # welche Paare als Nächstes sinnvoll sind
```

`trainieren` zeigt die Trefferquote auf Paaren, die das Modell nie gesehen hat. 50 % wäre Raten. Je höher, desto besser kennt es dich. Der Server wählt neue Paare dort, wo das Modell noch unsicher ist.

## Test

```
python ab/tests/test_geschmack.py
```

Nutzt nur ausgedachte Entscheidungen in einem Temp-Ordner, nicht deine echten.
