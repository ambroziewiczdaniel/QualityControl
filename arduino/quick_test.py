"""
Szybki test komunikacji z Arduino
"""
import serial
import serial.tools.list_ports
import time

def main():
    ports = [p.device for p in serial.tools.list_ports.comports()]
    print(f"Dostępne porty: {ports}")

    if not ports:
        print("Brak portów COM! Podłącz Arduino.")
        return

    if 'COM6' in ports:
        port = 'COM6'
    else:
        port = next((p for p in ports if p != 'COM1'), ports[0])

    print(f"\nŁączenie z {port}...")

    try:
        ser = serial.Serial(port, 9600, timeout=2)
        print("Połączono! Czekam 2s na reset Arduino...")
        time.sleep(2)

        if ser.in_waiting > 0:
            msg = ser.readline().decode('utf-8').strip()
            print(f"Arduino: {msg}")

        print("\nWysyłam: RUN")
        ser.write(b"RUN\n")
        ser.flush()
        time.sleep(0.5)

        if ser.in_waiting > 0:
            response = ser.readline().decode('utf-8').strip()
            print(f"Odpowiedź: {response}")
        else:
            print("BRAK ODPOWIEDZI od Arduino!")

        print("\nSilnik powinien się teraz kręcić przez 3 sekundy...")
        time.sleep(3)

        print("Wysyłam: STOP")
        ser.write(b"STOP\n")
        ser.flush()
        time.sleep(0.5)

        if ser.in_waiting > 0:
            response = ser.readline().decode('utf-8').strip()
            print(f"Odpowiedź: {response}")
        else:
            print("BRAK ODPOWIEDZI od Arduino!")

        ser.close()
        print("\nTest zakończony.")

    except Exception as e:
        print(f"Błąd: {e}")

if __name__ == "__main__":
    main()
