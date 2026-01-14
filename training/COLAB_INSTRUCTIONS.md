# Instrukcja treningu na Google Colab

## Krok 1: Przygotowanie paczki na komputerze
1. Upewnij się, że masz zebrane zdjęcia w `training/dataset/good`.
2. Uruchom skrypt pakujący w folderze projektu:
   ```bash
   python training/prepare_pack.py
   ```
   To stworzy plik `training/training_pack.zip`.

## Krok 2: Google Colab
1. Wejdź na stronę [Google Colab](https://colab.research.google.com/).
2. Wybierz **Plik -> Prześlij notatnik** (File -> Upload notebook).
3. Wrzuć tam plik `training/Cookie_Training.ipynb` (który właśnie stworzyłem).

## Krok 3: Uruchomienie
1. W Colabie, upewnij się, że masz włączone GPU:
   - Menu: **Środowisko wykonawcze -> Zmień typ środowiska wykonawczego** (Runtime -> Change runtime type).
   - Wybierz **T4 GPU** (jest darmowe i wystarczy).
2. Klikaj przyciski "Play" przy kolejnych komórkach (lub wciśnij Ctrl+F9 "Uruchom wszystko").
3. W kroku "Wgranie danych" pojawi się przycisk do uploadu pliku - wybierz swój `training_pack.zip`.
4. Czekaj na zakończenie treningu.

## Krok 4: Wyniki
1. Ostatnia komórka automatycznie pobierze plik `models.zip`.
2. Rozpakuj go na swoim komputerze i wrzuć zawartość do folderu `models/` w projekcie.
