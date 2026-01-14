# Trenowanie Modelu Anomalib

Ten folder zawiera skrypty i dane do trenowania modelu detekcji anomalii.

## Struktura Folderów

- `dataset/`: Tutaj zapisywane są zdjęcia ciastek.
  - `good/`: Dobre ciastka (używane do treningu).
  - `anomaly/`: Wadliwe ciastka (używane do testów/walidacji).
- `results/`: Wyniki treningu (logi, checkpointy).
- `train.py`: Skrypt uruchamiający trening.

## Instrukcja

1. **Zbieranie Danych**:
   - Uruchom główną aplikację (`main.py`).
   - Wejdź w Ustawienia i włącz "Tryb zbierania danych".
   - Przepuść "dobre" ciastka przez linię. Program automatycznie zapisze ich zdjęcia do `training/dataset/good`.
   - (Opcjonalnie) Możesz ręcznie dodać zdjęcia wadliwych ciastek do `training/dataset/anomaly` w celu weryfikacji.

2. **Instalacja Wymagań**:
   Upewnij się, że masz zainstalowaną bibliotekę `anomalib`:
   ```bash
   pip install anomalib
   ```

3. **Trening**:
   Uruchom skrypt treningowy:
   ```bash
   python training/train.py
   ```
   Skrypt wytrenuje model (domyślnie PatchCore) i zapisze go w folderze `models/` w głównym katalogu projektu.

4. **Użycie w Aplikacji**:
   - Wróć do głównej aplikacji.
   - Wyłącz "Tryb zbierania danych".
   - W Ustawieniach, w sekcji "Quality Control", wybierz wygenerowany plik modelu (np. `models/openvino/model.xml` lub `models/torch/model.pt`).
   - Dostosuj "Anomaly Threshold" jeśli potrzeba.
