# Wie wird ein PyTorch-Modell zu einer iOS-App?

Diese Anleitung erklaert Schritt fuer Schritt, wie ein trainiertes Spracherkennungsmodell (Omni-ASR) vom Python-Training bis auf ein iPhone kommt.
Vorwissen ueber CoreML oder Tracing ist nicht noetig.

---

## 1. Warum CoreML?

Ein neuronales Netz wird typischerweise in Python mit PyTorch trainiert.
PyTorch laeuft aber nicht auf einem iPhone — dort gibt es kein Python, keinen CUDA-Treiber, keine GPU im Server-Sinne.

Apple stellt dafuer **CoreML** bereit: eine Runtime, die ML-Modelle direkt auf dem Geraet ausfuehrt.
CoreML kann dabei die **Neural Engine** nutzen — einen spezialisierten Chip auf dem iPhone, der fuer Matrixoperationen optimiert ist.

Das Problem: CoreML versteht kein PyTorch.
Wir muessen das Modell in ein Format uebersetzen, das CoreML lesen kann: ein **`.mlpackage`**.

```mermaid
graph LR
    subgraph Training["Training (Server)"]
        P[Python + PyTorch]
        G[NVIDIA GPU]
        C[Checkpoint .pt]
    end

    subgraph Export["Export (dieser Schritt)"]
        T[torch.jit.trace]
        CT[coremltools]
    end

    subgraph Deployment["Deployment (iPhone)"]
        ML[CoreML Runtime]
        NE[Neural Engine]
        APP[iOS App]
    end

    C --> T --> CT --> ML
    P -.-> C
    G -.-> P
    ML --> NE
    ML --> APP
```

**Kurz gesagt:** CoreML ist die Bruecke, die ein auf dem Server trainiertes Modell auf das iPhone bringt.

---

## 2. Die Export-Pipeline im Ueberblick

Der gesamte Export-Prozess besteht aus fuenf Hauptschritten.
Jeder Schritt loest ein konkretes Problem.

```mermaid
flowchart TD
    A["1. Modell laden
    (fairseq2 Checkpoint)"] --> B["2. Trace-bar machen
    (Wrapper + Weight Norm entfernen)"]
    B --> C["3. Tracing
    (torch.jit.trace)"]
    C --> D["4. CoreML-Konvertierung
    (coremltools.convert)"]
    D --> E{"Quantisierung?"}
    E -->|Ja| F["5a. INT8-Quantisierung
    (~2x kleiner)"]
    E -->|Nein| G["5b. FP16 beibehalten"]
    F --> H[".mlpackage"]
    G --> H
    A --> V["Vocabulary extrahieren
    (SentencePiece → JSON)"]
    V --> VJ["vocabulary.json"]

    style A fill:#4a90d9,color:#fff
    style C fill:#e67e22,color:#fff
    style D fill:#27ae60,color:#fff
    style H fill:#8e44ad,color:#fff
    style VJ fill:#8e44ad,color:#fff
```

Im Folgenden gehen wir jeden Schritt einzeln durch.

---

## 3. Schritt 1: Modell laden

### Was ist fairseq2?

Unser ASR-Modell (Omni-ASR) basiert auf der **wav2vec2**-Architektur und wurde mit **fairseq2** trainiert — einem ML-Framework von Meta.
fairseq2 speichert trainierte Modelle als **Checkpoints** (`.pt`-Dateien).
Ein Checkpoint enthaelt alle gelernten Parameter (Gewichte) des Modells.

### Was sind Model Cards?

Eine Model Card ist eine Art Steckbrief fuer ein vortrainiertes Modell.
Sie enthaelt:
- Die Download-URL fuer den Checkpoint
- Die Download-URL fuer den Tokenizer
- Die Architektur-Variante (z.B. `300m`, `1b`, `7b`)

Das Export-Script kennt 8 vordefinierte Model Cards.
Wenn man `--model-card omniASR_CTC_300M` angibt, werden Checkpoint (~1.3 GB) und Tokenizer automatisch heruntergeladen.

### Was passiert beim Laden?

1. fairseq2 wird initialisiert und die Omni-ASR-Architekturen werden registriert
2. Der Checkpoint wird geladen und die Gewichte in ein `nn.Module` (PyTorch-Modell) geschrieben
3. Das Modell wird in den **Evaluierungsmodus** (`eval()`) gesetzt — Dropout etc. werden deaktiviert
4. Alle Gewichte werden auf **Float32** gesetzt (volle Praezision fuer stabiles Tracing)

Das Ergebnis: ein normales PyTorch-Modell im Arbeitsspeicher, bereit fuer den naechsten Schritt.

---

## 4. Schritt 2: Das Modell trace-bar machen

Dieser Schritt bereitet das Modell auf das **Tracing** vor.
Tracing ist der Kernschritt des Exports — aber bevor wir tracen koennen, muessen zwei Hindernisse beseitigt werden.

### Was ist Tracing?

Stell dir vor, du beobachtest einen Koch in der Kueche.
Du siehst nicht das Rezept (den Python-Code), sondern nur was er *tut*: Zwiebeln schneiden, Oel erhitzen, wuerzen.
Am Ende hast du eine Schritt-fuer-Schritt-Aufzeichnung aller Aktionen — ohne die Entscheidungslogik dahinter.

Genau das macht `torch.jit.trace`:
- Man schickt **Beispieldaten** (einen Dummy-Audio-Tensor) durch das Modell.
- Der Tracer zeichnet jede **Tensor-Operation** auf (Matrixmultiplikation, Addition, Convolution, ...).
- Das Ergebnis ist ein **statischer Berechnungsgraph** — eine Liste von Operationen ohne Python-Code.

```mermaid
flowchart LR
    subgraph Vorher["Python-Modell"]
        IF["if len > 100:
        &emsp;x = conv(x)
        else:
        &emsp;x = linear(x)"]
    end

    subgraph Tracing["Tracing mit Beispieldaten"]
        D["Dummy: len=160000
        → if-Zweig wird genommen
        → conv(x) wird aufgezeichnet"]
    end

    subgraph Nachher["JIT-Graph"]
        G["conv(x)
        (statisch, kein if/else)"]
    end

    Vorher --> Tracing --> Nachher
```

> **Wichtig:** Tracing zeichnet nur den Pfad auf, den die Beispieldaten nehmen.
> Bedingungen (`if/else`) die von den Daten abhaengen werden "eingefroren".
> Deshalb muss das Modell so umgebaut werden, dass es keine datenabhaengigen Verzweigungen hat.

### Warum brauchen wir Tracing?

CoreML versteht kein Python.
Es braucht einen **statischen Berechnungsgraphen** — eine feste Abfolge von mathematischen Operationen.
Der JIT-Graph aus dem Tracing ist genau das: eine Python-freie Beschreibung der Berechnung.
`coremltools` uebersetzt dann diesen Graphen in CoreML-Operationen.

### Problem 1: BatchLayout (→ Wrapper-Klasse)

Das fairseq2-Modell erwartet ein `BatchLayout`-Objekt als Eingabe.
`BatchLayout` ist eine Python-Klasse, die Metadaten ueber den Batch enthaelt (Batch-Groesse, Sequenzlaengen).
Der Tracer kann damit nichts anfangen — er versteht nur Tensoren.

**Loesung:** Ein duenner Wrapper (`Wav2Vec2ForExport`) der das `BatchLayout` *innerhalb* des Forwards aus der Tensor-Shape konstruiert:

```
Eingabe: waveform [1, T]    (ein einfacher Tensor)
         ↓
Wrapper: Erstellt BatchLayout(shape=(1,T), seq_lens=[T])
         ↓
         Ruft model(waveform, batch_layout) auf
         ↓
Ausgabe: logits [1, T/320, vocab_size]
```

Der Batch-Size ist auf **1** fixiert — auf dem iPhone wird immer nur ein Audiosignal gleichzeitig verarbeitet.

### Problem 2: Weight Normalization (→ entfernen)

Die Convolutional-Layer im Feature Extractor verwenden **Weight Normalization**.
Das ist eine Trainingstechnik, bei der jedes Gewicht `w` als zwei Parameter dargestellt wird:

```
w = g * (v / ||v||)

g = Skalierungsfaktor (Laenge)
v = Richtungsvektor
```

Das hilft beim Training (stabilere Gradienten), aber der Tracer und CoreML unterstuetzen diese Reparametrisierung nicht.

**Loesung:** `torch.nn.utils.remove_weight_norm()` verschmilzt `g` und `v` zurueck in ein einzelnes Gewicht `w`.
Das Modell berechnet danach exakt dasselbe — nur die interne Darstellung ist einfacher.

---

## 5. Schritt 3: CoreML-Konvertierung

Jetzt kommt das eigentliche Uebersetzen.
`coremltools.convert()` nimmt den JIT-Graphen und wandelt ihn in CoreML-Operationen um.

```mermaid
flowchart LR
    JIT["JIT-Graph
    (torch.jit.trace)"] --> CMT["coremltools.convert()"]
    CMT --> MLP[".mlpackage
    (CoreML Format)"]

    CMT --- CFG["Konfiguration:
    - Input-Shapes
    - Praezision (FP16)
    - Ziel-OS (iOS 17)"]
```

### EnumeratedShapes: Variable Audiolaengen

Ein CoreML-Modell muss **zur Kompilierzeit** wissen, welche Eingabegroessen moeglich sind.
Audio hat aber variable Laenge — ein Satz dauert 2 Sekunden, ein anderer 30.

**Loesung: EnumeratedShapes.**
Man gibt CoreML eine Liste erlaubter Shapes vor.
Das Export-Script nutzt **2 Bucket-Shapes**:

| Bucket | Samples | Dauer |
|--------|---------|-------|
| Halbe Max-Dauer | 320.000 | 20 Sekunden |
| Volle Max-Dauer | 640.000 | 40 Sekunden |

Die iOS-App paddet das Audio dann auf den naechstgroesseren Bucket.
Weniger Shapes = schnellere Initialisierung auf der Neural Engine, weil weniger spezialisierte Ausfuehrungspfade vorkompiliert werden muessen.

### FP16 Precision: Halbe Genauigkeit, doppelte Geschwindigkeit

Beim Training verwendet man **Float32** (FP32) — jede Zahl belegt 32 Bit.
Fuer die Inferenz auf dem iPhone reichen **Float16** (FP16) — 16 Bit pro Zahl:

| Format | Bits | Wertebereich | Nutzen |
|--------|------|-------------|--------|
| FP32 | 32 | ~7 Dezimalstellen | Training (volle Praezision) |
| FP16 | 16 | ~3 Dezimalstellen | Inferenz (schneller, kleiner) |
| INT8 | 8 | 256 diskrete Werte | Quantisiert (noch kleiner) |

Die Neural Engine des iPhones ist fuer FP16 optimiert.
FP16 halbiert den Speicherverbrauch und beschleunigt die Berechnung, ohne merklichen Qualitaetsverlust bei der Spracherkennung.

### Deployment Target: iOS 17

Das Minimum Deployment Target bestimmt, welche CoreML-Operationen verfuegbar sind.
Neuere iOS-Versionen unterstuetzen mehr Operatoren und Optimierungen.
iOS 17 wurde gewaehlt, weil es die benoetigen Operatoren fuer wav2vec2 bereitstellt.

---

## 6. Schritt 4: INT8-Quantisierung (optional)

Nach der CoreML-Konvertierung kann man die Gewichte noch weiter komprimieren.

### Was ist Quantisierung?

Quantisierung stellt Zahlen mit weniger Bits dar.
Statt jedes Gewicht als 16-Bit-Fliesskommazahl zu speichern, wird es auf eine von 256 Ganzzahlen (INT8) abgebildet.

```mermaid
flowchart LR
    subgraph FP16["FP16 Gewicht"]
        F["0.3728...
        (16 Bit)"]
    end

    subgraph INT8["INT8 Gewicht"]
        I["95 von 256
        (8 Bit) + Skalierungsfaktor"]
    end

    FP16 -->|Quantisierung| INT8
```

### Warum macht man das?

| | FP16 (ohne Quantisierung) | INT8 (mit Quantisierung) |
|---|---|---|
| **Modellgroesse** | ~600 MB | ~300 MB |
| **Genauigkeit** | Referenz | Minimal weniger (~0.1-0.5% WER) |
| **Ladezeit** | Laenger | Kuerzer (weniger I/O) |

Die Quantisierung ist **post-training** — man braucht das Modell dafuer nicht neu zu trainieren.
Die Gewichte werden einfach auf den naechsten INT8-Wert gerundet.
Das ist ein einmaliger Schritt waehrend des Exports.

Standardmaessig ist die Quantisierung **aktiviert**.
Mit `--no-quantize` kann man sie abschalten und die vollen FP16-Gewichte behalten.

---

## 7. Schritt 5: Vocabulary extrahieren

Das Modell gibt keine Buchstaben oder Woerter aus, sondern **Zahlen** (Token-IDs).
Um diese Zahlen zurueck in Text zu uebersetzen, braucht die App ein **Woerterbuch** — die `vocabulary.json`.

### Was ist SentencePiece?

SentencePiece ist ein Tokenizer, der Text in **Subword-Einheiten** zerlegt.
Statt ganzer Woerter oder einzelner Buchstaben verwendet er haeufige Teilwoerter als Token:

```
"Spracherkennung" → ["▁Sprach", "erkennung"]
"the"             → ["▁the"]
"unconventional"  → ["▁un", "convention", "al"]
```

Das `▁` (Unicode U+2581) markiert dabei eine **Wortgrenze** und wird in der App zu einem Leerzeichen.

### Format der vocabulary.json

Die Datei ist ein JSON-Array.
Der **Array-Index** entspricht der **Token-ID**, die das Modell ausgibt:

```json
["<s>", "<pad>", "</s>", "<unk>", "▁", "e", "n", "a", ...]
```

| Index | Token | Bedeutung |
|-------|-------|-----------|
| 0 | `<s>` | **Blank Token** (CTC-Stille, wird beim Dekodieren entfernt) |
| 1 | `<pad>` | Padding (fuer Batch-Verarbeitung) |
| 2 | `</s>` | Sequenz-Ende |
| 3 | `<unk>` | Unbekanntes Token |
| 4+ | ... | Eigentliche Sprach-Token |

Die Indizes 0–3 sind Sonder-Token und werden bei der Dekodierung herausgefiltert.

---

## 8. Was kommt am Ende raus?

### Das .mlpackage

Das Ergebnis des Exports ist ein **`.mlpackage`** — ein Ordner mit folgendem Inhalt:

```
OmniASR_CTC_300M.mlpackage/
├── Data/
│   └── com.apple.CoreML/
│       ├── model.mlmodel     ← Modell-Spezifikation (Operationen, Metadaten)
│       └── weights/
│           └── weight.bin    ← Die eigentlichen Gewichte (300+ MB)
└── Manifest.json             ← Paket-Metadaten
```

### Kompilierung zu .mlmodelc

Bevor das Modell in die App kann, muss es **kompiliert** werden.
Dabei optimiert Apple den Graphen fuer die Zielhardware:

```bash
xcrun coremlcompiler compile OmniASR_CTC_300M.mlpackage .
```

Das Ergebnis ist ein `.mlmodelc`-Verzeichnis — das finale, optimierte Format fuer die iOS-App.

### Deployment-Ready

Fuer die iOS-App braucht man genau zwei Dateien:

```
OmniASR_CTC_300M.mlmodelc/    ← das kompilierte Modell
vocabulary.json                 ← das Woerterbuch (Token-ID → Text)
```

---

## 9. Vom Export zum iPhone

So sieht der Weg vom Mikrofon zum Text auf dem iPhone aus:

```mermaid
sequenceDiagram
    participant Mic as Mikrofon
    participant Norm as AudioNormalizer
    participant Pad as Padding
    participant ML as CoreML Modell
    participant CTC as CTC-Decoder
    participant Post as Post-Processing
    participant UI as App UI

    Mic->>Norm: Rohes Audio (16kHz, mono)
    Note over Norm: Zero Mean, Unit Variance
    Norm->>Pad: Normalisiertes Audio
    Note over Pad: Auffuellen auf naechsten Bucket
    Pad->>ML: [1, paddedLength] float16
    Note over ML: Neural Engine fuehrt<br/>wav2vec2 aus
    ML->>CTC: Logits [1, T/320, vocab_size]
    Note over CTC: Argmax → Deduplizierung<br/>→ Blank-Entfernung
    CTC->>Post: Token-Sequenz
    Note over Post: Token → Text<br/>(▁ → Leerzeichen)
    Post->>UI: Erkannter Text
```

### CTC-Dekodierung einfach erklaert

Das Modell gibt fuer jeden Zeitschritt (~20ms Audio) eine Wahrscheinlichkeitsverteilung ueber alle Token aus.
**CTC** (Connectionist Temporal Classification) ist das Verfahren, das daraus Text macht:

1. **Argmax:** Fuer jeden Zeitschritt wird das wahrscheinlichste Token gewaehlt.
   ```
   Zeitschritte:  t1   t2   t3   t4   t5   t6   t7
   Argmax:        "H"  "H"  "a"  "a"  "a"  "_"  "l"
   ```

2. **Deduplizierung:** Aufeinanderfolgende gleiche Token werden zu einem zusammengefasst.
   ```
   "H"  "H"  "a"  "a"  "a"  "_"  "l"  →  "H"  "a"  "_"  "l"
   ```

3. **Blank-Entfernung:** Das Blank-Token (Index 0 = `<s>`) wird entfernt.
   Es dient als Trenner, damit das Modell z.B. "aa" von "a" unterscheiden kann.
   ```
   "H"  "_"  "a"  "_"  "_"  "l"  →  "H"  "a"  "l"  →  "Hal..."
   ```

   (`_` steht hier fuer das Blank-Token, nicht fuer ein Leerzeichen.)

---

## 10. Validation: Stimmt das Ergebnis noch?

Bei der Konvertierung (PyTorch → JIT → CoreML → FP16 → INT8) koennen kleine numerische Abweichungen entstehen.
Deshalb gibt es einen optionalen Validierungsschritt.

### Was wird verglichen?

Das selbe Audio wird durch **beide** Modelle geschickt (PyTorch und CoreML).
Dann werden die Logits (Rohausgaben) verglichen:

| Metrik | Beschreibung | Akzeptanzkriterium |
|--------|-------------|-------------------|
| **Max Absolute Difference** | Groesste Abweichung eines einzelnen Logit-Werts | < 0.01 |
| **Mean Absolute Difference** | Durchschnittliche Abweichung | Informativ |
| **Argmax Agreement** | Wie oft stimmt das vorhergesagte Token ueberein? | > 99% |

Die Validation gilt als bestanden, wenn **entweder** die maximale Abweichung unter 0.01 liegt **oder** die Argmax-Uebereinstimmung ueber 99% betraegt.
Kleine Logit-Unterschiede sind normal (durch FP16-Rundung) und aendern das Dekodierungsergebnis meist nicht.

---

## Zusammenfassung

```mermaid
flowchart TD
    subgraph Server["Auf dem Server (Python)"]
        TRAIN["Trainiertes Modell
        (fairseq2 Checkpoint)"]
        WRAP["Wrapper + Weight Norm
        entfernen"]
        TRACE["torch.jit.trace
        (Berechnungsgraph aufzeichnen)"]
        CONVERT["coremltools.convert
        (→ CoreML Format, FP16)"]
        QUANT["INT8 Quantisierung
        (optional, ~2x kleiner)"]
        VOCAB["Vocabulary extrahieren
        (SentencePiece → JSON)"]
    end

    subgraph Artefakte["Ergebnis"]
        PKG[".mlpackage"]
        VJ["vocabulary.json"]
    end

    subgraph iPhone["Auf dem iPhone"]
        COMPILE[".mlmodelc
        (kompiliert)"]
        NE["Neural Engine
        fuehrt Modell aus"]
        CTC["CTC-Decoder
        → Text"]
    end

    TRAIN --> WRAP --> TRACE --> CONVERT --> QUANT --> PKG
    TRAIN --> VOCAB --> VJ
    PKG --> COMPILE --> NE --> CTC
    VJ --> CTC
```

| Schritt | Was passiert | Warum |
|---------|-------------|-------|
| Modell laden | Checkpoint → PyTorch nn.Module | Ausgangspunkt |
| Wrapper | BatchLayout intern konstruieren | fairseq2-Objekte sind nicht trace-bar |
| Weight Norm entfernen | g,v → w verschmelzen | Reparametrisierung ist nicht trace-bar |
| Tracing | Tensor-Operationen aufzeichnen | Statischer Graph fuer CoreML |
| CoreML-Konvertierung | JIT-Graph → .mlpackage (FP16) | iPhone-kompatibles Format |
| INT8-Quantisierung | Gewichte auf 8 Bit komprimieren | ~2x kleineres Modell |
| Vocabulary | Token-IDs → Text-Mapping | Dekodierung auf dem iPhone |

---

*Fuer CLI-Optionen, iOS-Integration und Troubleshooting siehe [COREML_EXPORT.md](COREML_EXPORT.md).*
