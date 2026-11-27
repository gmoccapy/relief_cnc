# ReliefCNC

Wandelt Fotos und Grafiken in ein Relief um und exportiert es als **STL** oder als
**LinuxCNC-G-Code** für eine 3-Achs-Fräse (Schruppen + Schlichten).

## Installation (Debian/Ubuntu/Mint)

```bash
sudo apt install python3-gi python3-gi-cairo gir1.2-gtk-3.0 python3-numpy python3-pil python3-scipy
```

`python3-scipy` ist optional, macht die Werkzeugkorrektur aber deutlich schneller.

## Start

```bash
python3 relief_cnc.py [bild.png]
```

## Bedienung

1. **Bild öffnen** (PNG, JPG, BMP, TIFF, 16-Bit-Graustufen-PNG, **SVG** …). SVG-Dateien werden
   mit Transparenz in ein Rasterbild umgerechnet (über librsvg, Paket `librsvg2-common`, auf
   Desktop-Systemen meist vorhanden). Für SVG mit transparentem Hintergrund passt die Grundform
   „Aus Transparenz“. Hell = hoch, dunkel = tief
   (umkehrbar), transparente Bereiche = tief.
2. Reiter **Relief**: Breite/Höhe in mm (mit gesperrtem Seitenverhältnis), Skalierung in %,
   Rasterauflösung, Relieftiefe, Gamma, Spiegeln, Nullpunkt XY (unten links / Mitte)
   und Nullpunkt Z (Werkstückoberfläche / Werkstückunterseite).
   **Glättung gegen Spitzen** (wichtig bei Fotos):
   * *Entrauschen (Median)*: entfernt einzelne Ausreißer (Lichtreflexe, Bildrauschen), Kanten bleiben erhalten.
   * *Weichzeichnen (Gauß)*: rundet alles weich ab.
   * *Max. Flankenwinkel*: verändert die **Reliefform** (nicht den Fräsweg): Keine Flanke wird
     steiler als der eingestellte Winkel, Nadeln werden zu druckbaren Kegeln.
     „Flanken abflachen durch“: *Beides* = halb abtragen, halb auffüllen, Kanten bleiben an ihrem
     Platz; *Abtragen* = Erhebungen werden schmaler; *Auffüllen* = Vertiefungen werden schmaler.
   * Startwerte für Fotos: Median 0,5–1 mm, Gauß 0,3–0,6 mm, Flankenwinkel 55–65°.
   **Grundform / Umriss** (z. B. für runde Medaillen und Plaketten):
   * *Rechteck*: das ganze Bild.
   * *Ellipse*: in Breite × Höhe des Bildes eingepasst.
   * *Kreis (Durchmesser frei)*: echter Kreis, auch bei breiten Bildern. Den Durchmesser stellst du
     ein (0 = Bild passt ganz hinein). Das Bild liegt mittig und lässt sich mit „Bild im Kreis
     verschieben X/Y“ versetzen. Die Fläche außerhalb des Bildes wird mit der Randfarbe des Bildes
     aufgefüllt (bei transparentem Hintergrund schwarz, sonst z. B. weiß). Breite/Höhe bestimmen
     weiterhin die Bildgröße.
   * *Weißer Hintergrund weg*: helle Flächen, die mit dem Bildrand verbunden sind, werden
     weggeschnitten. Weiße Schrift innerhalb der Form bleibt erhalten. Die Schwelle legt fest,
     was als „weiß“ gilt.
     Mit **„Innere weiße Flächen als Loch“** (Standard: an) werden auch ganz umschlossene weiße
     Flächen ab der „Loch-Mindestgröße“ entfernt, z. B. das Loch einer Anhänger-Lasche. Die
     Mindestgröße ist ein Anteil an der Werkstückfläche (Standard 0,2 %) und hängt daher nicht
     vom Maßstab ab. Kleinere weiße Flächen (z. B. Schrift) bleiben erhalten. Bei „Weißer Hintergrund weg“ und „Aus Transparenz“ wird
     das Raster auf das Werkstück zugeschnitten. Nullpunkt und Maße beziehen sich dann auf das
     Werkstück, die Statuszeile zeigt dessen Größe. Breite/Höhe gelten weiterhin für das ganze Bild.
   * *Aus Transparenz*: transparente Bildbereiche liegen außerhalb (PNG/SVG mit Alphakanal).
     Eingeschlossene transparente Flächen werden nach derselben Loch-Regel behandelt wie bei
     „Weißer Hintergrund weg“. Kleine Fehlstellen werden gefüllt.
   * *Aus DXF-Datei*: Die Form kommt aus einer DXF-Zeichnung (z. B. Schlüsselanhänger).
     Innenkonturen wie das Loch für den Ring werden zu echten Löchern (Gerade-Ungerade-Regel).
     Unterstützt: LINE, ARC, CIRCLE, LWPOLYLINE/POLYLINE (auch mit Bögen), ELLIPSE, SPLINE.
     Lose Linien und Bögen werden automatisch zu geschlossenen Konturen verkettet. Einheiten
     werden aus `$INSUNITS` übernommen (Standard mm), „DXF-Maßstab“ skaliert zusätzlich.
     Das Bild wird mittig in die Form gelegt (Größe über Breite/Höhe, Lage über „Bild
     versetzen“). Beispiel: `beispiele/schluesselanhaenger_60x30.dxf`.
     Binäre DXF und Blöcke (INSERT) werden nicht unterstützt.
   * *Umriss verkleinern* (nur bei „Weißer Hintergrund weg“ und „Aus Transparenz“): schneidet einen schmalen Saum ab, damit helle Kantenpixel keinen
     erhöhten Rand bilden.

   Im STL folgen Sockel und Seitenwände dem Umriss. Beim Fräsen bleibt das Rohteil außerhalb
   stehen; nur eine Ringnut (größter Fräserdurchmesser + 1 mm) um die Form wird auf Relieftiefe
   gefräst, damit sich das Teil anschließend aussägen lässt.
3. Reiter **Schruppen** / **Schlichten**: Werkzeug, Richtung (X, Y oder kreuzweise),
   Zickzack oder Einwegfräsen, Zustellung, Bahnabstand, Aufmaß, Drehzahl, Vorschübe.
   Weitere Schlicht-Strategien:
   * **Höhenlinien (Reliefkonturen)**: Der Fräser fährt in dünnen Z-Stufen („Höhenabstand“) die
     Linien gleicher Höhe ab. Die Bahnen folgen damit allen Formen im Relief, beim Auto z. B.
     Karosserie, Räder, Scheiben. Weil Höhenlinien auf flachen Flächen weit auseinanderliegen,
     werden diese Bereiche zusätzlich bearbeitet („Flache Bereiche“: Raster in X,
     umrissparallel oder gar nicht).
   * **Umrissparallel**: Ringbahnen parallel zum äußeren Umriss, von außen nach innen (beim Kreis
     konzentrische Kreise).

   Alle Bahnen werden nach der Punktreduktion noch einmal dicht gegen die Oberfläche geprüft
   und, wo nötig, minimal angehoben: Der Fräser unterschreitet die Sollfläche höchstens um die
   eingestellte Toleranz.
   Die **3D-Ansicht** zeigt das Relief mit Sockel so, wie es gedruckt oder gefräst wird:
   linke Maustaste drehen, rechte/mittlere verschieben, Mausrad zoomen, Doppelklick setzt zurück.
   „Z-Überhöhung“ wirkt nur auf die Anzeige. Nach „Werkzeugwege berechnen“ werden Schrupp-,
   Schlichtbahnen und Eilgänge auch in der 3D-Ansicht eingezeichnet und drehen mit (die Bahnen
   liegen immer obenauf; verdeckte Teile werden nicht ausgeblendet).
   Reiter **Kontur** (optional, standardmäßig aus): schneidet das Teil entlang der Außenkontur
   aus, also entlang des Umrisses der Grundform oder des Rechtecks. Die Bahn liegt um den
   Fräserradius plus Aufmaß außerhalb. Die Kontur wird in Zustellungen bis zur Materialdicke
   (Relieftiefe + Sockeldicke) plus Durchstich gefräst, wahlweise im Gleich- oder Gegenlauf.
   Haltestege (Anzahl, Breite, Höhe ab Unterseite) halten das Teil fest. Innenkonturen
   (Löcher) werden vor der Außenkontur gefräst.
4. **Werkzeugwege berechnen**: Die Bahnen werden in der Vorschau angezeigt, zusammen mit der
   geschätzten Laufzeit.
5. **Exportieren**: STL, G-Code Schruppen, Schlichten, Kontur oder alles in einer Datei.
   Beim STL-Export erscheint vorher ein Dialog mit Ausdünnung (jeder n-te Rasterpunkt) und
   ASCII-Option. Er zeigt live die effektive Auflösung, die Anzahl der Dreiecke und die
   Dateigröße. „G-Code komplett“ enthält alle aktiven Bearbeitungen mit `T… M6`-Werkzeugwechsel
   (Reihenfolge Schruppen → Schlichten → Kontur).

In der Vorschau lassen sich Schrupp-, Schlicht- und Konturbahnen sowie die Eilgänge einzeln
ein- und ausblenden. Die Eilgänge zeigen den Weg aller berechneten Bearbeitungen.

## Projekte

**Projekt ▾ → Neues Projekt** (Strg+N) setzt nur den Reiter „Relief“ zurück. Werkzeug-,
Bearbeitungs- und Maschinendaten bleiben erhalten. Wird ein neues Bild geöffnet, beginnt ebenfalls ein neues Projekt: Beim
Speichern wird der Bildname als Projektname vorgeschlagen.

Über **Projekt ▾** (oder Strg+O / Strg+S) werden alle Einstellungen zusammen mit Bild, DXF-Datei
und 3D-Ansicht als `.rcnc`-Datei gespeichert und wieder geöffnet. Bild und DXF werden relativ
zum Projekt gespeichert. Liegen sie im selben Ordner wie das Projekt, kann der ganze Ordner
verschoben oder auf einen anderen Rechner kopiert werden. Ein Projekt lässt sich auch direkt
starten: `python3 relief_cnc.py mein_projekt.rcnc`.

## Technik

* Werkzeugkorrektur nach dem Drop-Cutter-Prinzip auf dem Höhenraster für Schaft-, Kugel- und
  V-Fräser. Das Werkzeug verletzt die Reliefoberfläche nicht (Abweichung ≤ eingestellte Toleranz).
* Schruppen in Z-Ebenen; bereits freie Bereiche werden übersprungen.
* Verbindungen zwischen benachbarten Bahnen werden ohne Rückzug gefahren, auf der Höhe der
  höchsten Stelle dazwischen.
* Punktreduktion mit fester Z-Toleranz, `G64 P…` für flüssige Bahnsteuerung.
* STL-Ausgabe als geschlossener, wasserdichter Körper mit Sockel. Die Seitenwand folgt bei
  Kreis, Ellipse und DXF exakt der Sollkontur, bei Weiß-/Transparenz-Erkennung einem
  geglätteten Umriss (keine Pixeltreppe).
  Wahlweise binär (klein) oder als Text/ASCII (größer, aber von praktisch jedem Programm lesbar).
  Mit Ausdünnung 2 wird die Datei etwa viermal kleiner (Einstellung im STL-Export-Dialog).
* Die Einstellungen werden in `~/.config/relief-cnc/settings.json` gespeichert.
