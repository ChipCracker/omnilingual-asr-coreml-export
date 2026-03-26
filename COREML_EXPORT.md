# CoreML Export Guide

Export von Omni-ASR CTC Modellen (wav2vec2, fairseq2) nach CoreML fuer die iOS App.

## Voraussetzungen

- Python 3.10+
- Xcode Command Line Tools (fuer `xcrun coremlcompiler`)

```bash
cd omni-asr-export
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e .
```

## Schnellstart

### Pre-trained Modell (automatischer Download)

```bash
omni-asr-export \
    --model-card omniASR_CTC_300M \
    --output OmniASR_CTC_300M.mlpackage \
    --vocab-output vocabulary.json
```

Checkpoint (~1.3 GB) und Tokenizer werden automatisch heruntergeladen und unter `~/.cache/omni-asr-export/` gecached. Wiederholte Aufrufe nutzen den Cache.

### Lokaler Checkpoint (Custom / Fine-tuned)

```bash
omni-asr-export \
    --checkpoint /path/to/finetuned.pt \
    --arch 300m_1024 \
    --spm-model /path/to/tokenizer.model \
    --output OmniASR_Custom.mlpackage \
    --vocab-output vocabulary_custom.json
```

### CoreML kompilieren

Das `.mlpackage` muss vor dem Deployment zu `.mlmodelc` kompiliert werden:

```bash
xcrun coremlcompiler compile OmniASR_CTC_300M.mlpackage .
```

Ergebnis: `OmniASR_CTC_300M.mlmodelc/` (~621 MB fuer das 300M Modell).

## Verfuegbare Model Cards

Alle Modelle werden automatisch von `dl.fbaipublicfiles.com` heruntergeladen:

| Card | Parameter | Tokens | Arch | Tokenizer |
|------|-----------|--------|------|-----------|
| `omniASR_CTC_300M` | 300M | 9812 (v1) | `300m` | `omniASR_tokenizer.model` |
| `omniASR_CTC_1B` | 1B | 9812 (v1) | `1b` | `omniASR_tokenizer.model` |
| `omniASR_CTC_3B` | 3B | 9812 (v1) | `3b` | `omniASR_tokenizer.model` |
| `omniASR_CTC_7B` | 7B | 9812 (v1) | `7b` | `omniASR_tokenizer.model` |
| `omniASR_CTC_300M_v2` | 300M | 10288 (v2) | `300m_v2` | `omniASR_tokenizer_written_v2.model` |
| `omniASR_CTC_1B_v2` | 1B | 10288 (v2) | `1b_v2` | `omniASR_tokenizer_written_v2.model` |
| `omniASR_CTC_3B_v2` | 3B | 10288 (v2) | `3b_v2` | `omniASR_tokenizer_written_v2.model` |
| `omniASR_CTC_7B_v2` | 7B | 10288 (v2) | `7b_v2` | `omniASR_tokenizer_written_v2.model` |

Downloads landen in `~/.cache/omni-asr-export/` und unterstuetzen Resume bei Abbruch.

## CLI-Optionen

| Option | Default | Beschreibung |
|--------|---------|-------------|
| `--model-card` | — | Model Card Name (laedt Checkpoint + Tokenizer automatisch) |
| `--checkpoint` | — | Pfad zum lokalen fairseq2 Checkpoint (.pt) |
| `--arch` | `300m` | Modell-Architektur (nur mit `--checkpoint`) |
| `--output` | `OmniASR_CTC.mlpackage` | Ausgabepfad CoreML-Modell |
| `--spm-model` | — | SentencePiece `.model` Datei |
| `--tokenizer-name` | — | fairseq2 Tokenizer-Name (Alternative zu `--spm-model`) |
| `--vocab-output` | `vocabulary.json` | Ausgabepfad Vocabulary JSON |
| `--validate` | `false` | CoreML vs. PyTorch Logits vergleichen |
| `--test-audio` | — | WAV-Datei fuer Validierung |
| `--min-audio-secs` | `1.0` | Minimale Audio-Dauer (Sekunden) |
| `--max-audio-secs` | `40.0` | Maximale Audio-Dauer (Sekunden) |
| `--device` | `cpu` | Device fuer Model-Loading (`cpu` oder `cuda`) |

`--model-card` und `--checkpoint` schliessen sich gegenseitig aus. Bei `--model-card` werden Tokenizer und Architektur automatisch bestimmt.

## Export-Pipeline im Detail

### 1. Modell laden

- **Model Card:** Checkpoint + Tokenizer werden heruntergeladen, fairseq2 `load_model()` mit `AssetCard`
- **Lokaler Checkpoint:** Direkt via `AssetCard(metadata={checkpoint, model_arch, model_family})`

Die fairseq2-Erweiterung `omnilingual_asr` wird automatisch initialisiert, um die omniASR-Architekturen (`300m`, `1b`, `3b`, `7b`, etc.) zu registrieren.

### 2. Wrapper-Klasse

Das fairseq2 `Wav2Vec2AsrModel` verwendet `BatchLayout`, das nicht mit `torch.jit.trace` kompatibel ist. Der Wrapper `Wav2Vec2ForExport` konstruiert `BatchLayout` intern:

```
waveform [1, T] → BatchLayout(shape=(1,T), seq_lens=[T]) → model.forward() → logits [1, T/320, V]
```

### 3. Weight Normalization entfernen

Die Conv1d-Layers im Feature Extractor verwenden Weight Normalization (`weight_g`, `weight_v`). Diese Reparametrisierung wird vor dem Tracing entfernt via `torch.nn.utils.remove_weight_norm()`.

### 4. Torch JIT Tracing

```
Batch-Size: 1 (iOS Einzelinferenz)
Dummy-Input: torch.randn(1, 160000)  # 10s @ 16kHz
dtype: float32 (CoreML unterstuetzt kein bfloat16)
```

### 5. CoreML-Konvertierung

- **Input:** Variable Audio-Laenge via `EnumeratedShapes` (1s bis 40s in 1s-Schritten)
  - Erlaubte Shapes: `[1, 16000]`, `[1, 32000]`, ..., `[1, 640000]`
- **Precision:** `compute_precision=FLOAT16` — Weights in float16, optimal fuer Neural Engine
- **Input-Typ:** Float16 (automatisch aus `compute_precision`)
- **Target:** `minimum_deployment_target=iOS17`
- **Output:** `logits` als `[1, T/320, vocab_size]`

### 6. Vocabulary-Extraktion

Aus der SentencePiece `.model` Datei werden alle Token als JSON-Array extrahiert:

```bash
# Automatisch bei --model-card:
--vocab-output vocabulary.json

# Manuell bei --checkpoint:
--spm-model /path/to/tokenizer.model --vocab-output vocabulary.json
```

## iOS-Integration

### Option A: App Bundle (Entwicklung/Simulator)

1. `.mlmodelc` + `vocabulary.json` in den Xcode-Projektordner kopieren:

   ```bash
   cp -R OmniASR_CTC_300M.mlmodelc ios/omni-asr/omni-asr/Resources/
   cp vocabulary.json ios/omni-asr/omni-asr/Resources/
   ```

2. Das Projekt nutzt `PBXFileSystemSynchronizedRootGroup` — Xcode erkennt neue Dateien automatisch.

3. Die App discovert Modelle im Bundle: sucht nach `.mlmodelc` (oder `.mlpackage`) neben einer `vocabulary.json`.

### Option B: Application Support (On-demand Download)

Modelle koennen zur Laufzeit in den Application Support Ordner der App gelegt werden:

```
~/Library/Application Support/Models/
├── OmniASR_CTC_300M.mlmodelc/
├── vocabulary.json
└── model_info.json          (optional)
```

### Model Discovery

Die App (`TranscriptionViewModel.swift`) sucht in dieser Reihenfolge:

1. `Application Support/Models/` — fuer heruntergeladene Modelle
2. `Bundle.main.resourceURL` — fuer gebundelte Modelle

Erkannt werden:
- Verzeichnisse mit `model_info.json` (explizite Modell-Beschreibung)
- `.mlmodelc` oder `.mlpackage` Dateien neben einer `vocabulary.json`

### model_info.json (optional)

```json
[
  {
    "id": "OmniASR_CTC_300M",
    "name": "Omni ASR 300M",
    "vocabFile": "vocabulary.json",
    "postProcessorType": "identity"
  }
]
```

`postProcessorType`: `"identity"` (Standard) oder `"syllable"` (entfernt Bindestriche). Ohne `model_info.json` wird der Typ automatisch aus dem Dateinamen abgeleitet (enthält "syllable" → Syllable).

## Modell-Varianten & Architekturen

| `--arch` | vocab_size | PostProcessor | Beschreibung |
|----------|-----------|---------------|-------------|
| `300m` | 9812 | Identity | Pre-trained Basis (v1) |
| `1b` | 9812 | Identity | Pre-trained 1B (v1) |
| `3b` | 9812 | Identity | Pre-trained 3B (v1) |
| `7b` | 9812 | Identity | Pre-trained 7B (v1) |
| `300m_v2` | 10288 | Identity | Aktualisiertes Vocabulary (v2) |
| `1b_v2` | 10288 | Identity | 1B v2 |
| `3b_v2` | 10288 | Identity | 3B v2 |
| `7b_v2` | 10288 | Identity | 7B v2 |
| `300m_512` | 512 | Identity/Syllable | Fine-tuned, kleines Vocab |
| `300m_1024` | 1024 | Identity/Syllable | Fine-tuned, mittleres Vocab |
| `300m_2048` | 2048 | Identity/Syllable | Fine-tuned, grosses Vocab |

## Vocabulary-Format

Die `vocabulary.json` ist ein JSON-Array — der Array-Index entspricht dem Token-Index:

```json
["<s>", "<pad>", "</s>", "<unk>", " ", "ዘ", "љ", "e", "n", ...]
```

| Index | Token | Bedeutung |
|-------|-------|-----------|
| 0 | `<s>` | CTC Blank Token (Stille) |
| 1 | `<pad>` | Padding |
| 2 | `</s>` | Sequenz-Ende |
| 3 | `<unk>` | Unbekanntes Token |
| 4+ | — | Eigentliche Sprachtoken |

- Indizes 0–3 sind Special Tokens und werden bei der CTC-Dekodierung gefiltert
- `▁` (U+2581) = SentencePiece Wortgrenze → wird in der App zu Leerzeichen
- Bei Syllable-Tokenizer: `-` wird in der App entfernt

## Inferenz-Pipeline (iOS)

```
Mikrofon (16kHz mono float32)
    ↓
AudioNormalizer: layer_norm (zero mean, unit variance, ε=1e-5)
    ↓
Padding auf naechste volle Sekunde (z.B. 71760 → 80000 Samples)
    ↓
MLMultiArray [1, paddedLength] float16
    ↓
CoreML Prediction (CPU + GPU + Neural Engine)
    ↓
Logits [1, T/320, vocab_size] float16
    ↓
CTC Decode (nur actualFrames = originalLength/320, nicht padded):
  argmax → consecutive dedup → Special Tokens (0-3) entfernen
    ↓
Post-Processing: ▁ → Leerzeichen, trim
    ↓
Text
```

## Modell-Architektur (Referenz)

```
Audio [1, T] @ 16kHz
  → layer_norm (zero mean, unit variance)
  → Wav2Vec2FeatureExtractor (7x Conv1d, Reduktion ~320x)
      Layer 1: Conv1d(1→512, k=10, s=5) + GroupNorm + GELU
      Layer 2-5: Conv1d(512→512, k=3, s=2) x4 + GELU
      Layer 6-7: Conv1d(512→512, k=2, s=2) x2 + GELU
  → Feature Projection: Linear(512→1024)
  → Positional Encoding: Conv1d(1024, k=128, groups=16)
  → Transformer Encoder: 24 Layers (1024 dim, 16 heads, FFN 4096)
  → Final Projection: Linear(1024→vocab_size)
  → Logits [1, T/320, vocab_size]
```

Output-Beispiel: 10s Audio (160000 Samples) → 500 Frames × vocab_size Logits.

## Troubleshooting

| Problem | Loesung |
|---------|---------|
| `SSL: CERTIFICATE_VERIFY_FAILED` beim Download | macOS Python-Issue. Das Tool nutzt `certifi` automatisch. Ggf. Python neu installieren. |
| Download bricht ab | Erneut ausfuehren — Resume wird automatisch unterstuetzt. Cache: `~/.cache/omni-asr-export/` |
| `AssetCardError: model_arch ... is 300m instead` | fairseq2 omniASR-Configs nicht registriert. Sicherstellen dass `omni-asr-ft/omnilingual-asr/src` im Python-Path liegt. |
| `torch.jit.trace` Warnungen (TracerWarning) | Normal — betrifft `BatchLayout` Checks die zur Trace-Zeit als Konstanten behandelt werden. |
| CoreML Modell akzeptiert Audio-Laenge nicht | Audio muss auf volle Sekunden gepaddet werden (Vielfaches von 16000 Samples). |
| Garbage-Zeichen nach gesprochenem Text | CTC-Decoder muss Output auf `actualFrames = sampleCount/320` begrenzen (nicht padded Frames nutzen). |
| `coremltools` warnt ueber Torch-Version | Ungetestete Torch-Version. In der Regel funktioniert es trotzdem. |
