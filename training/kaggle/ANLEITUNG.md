# Viria-Training auf Kaggle

Kaggle stellt kostenlos Linux-Rechner mit 4 CPU-Kernen bereit, bis zu 12 Stunden pro Lauf.
Der Laptop kann währenddessen aus sein.

## Einmalig einrichten (etwa 10 Minuten)

1. **Konto** auf <https://www.kaggle.com> anlegen.
2. **Telefonnummer bestätigen**: kaggle.com → Profilbild → *Settings* → *Phone verification*.
   Nötig, damit ein Lauf Internet hat (er lädt damit Node.js von nodejs.org).
3. **API-Token**: *Settings* → Abschnitt *API*. Es gibt zwei Varianten, beide funktionieren:
   - **neu** (*Generate New Token*): Der angezeigte Token kommt als einzige Zeile in die Datei
     `C:\Users\bernh\.kaggle\access_token`.
   - **alt** (*Create Legacy API Key*): lädt `kaggle.json` herunter → nach
     `C:\Users\bernh\.kaggle\kaggle.json` verschieben.

   Den Ordner `.kaggle` ggf. anlegen. Der Token ist wie ein Passwort – nicht weitergeben, nicht ins Repository.
4. **Kommandozeilenwerkzeug** (ist auf dem Laptop schon installiert):
   ```powershell
   pip install kaggle
   ```
5. **Verbindung prüfen** (Benutzername steht in deinem Kaggle-Profil):
   ```powershell
   python training/kaggle/kaggle_lauf.py einrichten --benutzer DEINNAME
   ```

## Benutzen

```powershell
cd "C:\Users\bernh\Desktop\Claude projects\Viria"
python training/kaggle/kaggle_lauf.py starten              # neuer Lauf, 11 Stunden
python training/kaggle/kaggle_lauf.py starten --checkpoint nacht   # lokalen Lauf "nacht" fortsetzen
python training/kaggle/kaggle_lauf.py status               # läuft / fertig / Fehler
python training/kaggle/kaggle_lauf.py holen                # Ergebnisse nach training/ergebnisse/kaggle/
python training/kaggle/kaggle_lauf.py starten --checkpoint kaggle  # nächste Nacht: dort weitermachen
```

Dataset und Lauf sind **privat** (nur in deinem Konto sichtbar). Den Lauf kann man auch im Browser
verfolgen: kaggle.com → *Code* → *Viria Training Run* → *Log*.

## Was passiert dort

`kaggle_start.py` richtet Node ein, kopiert den Code, übernimmt einen mitgeschickten Checkpoint und
startet `train_nacht.py` mit 3 Spielprozessen (4 Kerne: 3 × Node + 1 × Python). Alles, was unter
`/kaggle/working/ergebnisse/` liegt, speichert Kaggle als *Output* – genau das holt `holen` ab.

## Ohne Kommandozeile (alles im Browser)

1. `python training/kaggle/pack.py` erzeugt `training/kaggle/viria-training.zip`.
2. kaggle.com → *Datasets* → *New Dataset* → Zip hochladen, Name `viria-training`, privat.
3. *Code* → *New Notebook* → rechts *Add Input* → das Dataset; *Settings* → *Internet* an.
4. In eine Zelle:
   ```python
   !python /kaggle/input/viria-training/kaggle_start.py --stunden 11
   ```
5. *Save Version* → *Save & Run All (Commit)*. Läuft im Hintergrund; Browser darf zu.
6. Danach im Notebook unter *Output* die Dateien aus `ergebnisse/kaggle/` herunterladen.
