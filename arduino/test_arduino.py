"""
Test ArduinoController
"""
import sys
import os
import serial
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arduino import ArduinoController, ConveyorState

def main():
    print("=== Test Arduino Controller ===\n")

    controller = ArduinoController()

    ports = controller.list_ports()
    print(f"Dostępne porty COM: {ports}")

    if not ports:
        print("\nBrak dostępnych portów COM.")
        print("Podłącz Arduino i uruchom ponownie.")
        return

    port = ports[0]
    print(f"\nPróba połączenia z {port}...")

    if controller.connect(port):
        print(f"Połączono z Arduino na {port}")
        print(f"Stan początkowy: {controller.state}")

        print("\n--- Test komend ---")

        input("Naciśnij Enter aby uruchomić taśmę (RUN)...")
        controller.run()
        print(f"Stan: {controller.state}")

        input("Naciśnij Enter aby zatrzymać taśmę (STOP)...")
        controller.stop()
        print(f"Stan: {controller.state}")

        input("Naciśnij Enter aby symulować odrzucenie (REJECT)...")
        controller.stop_for_rejection()
        print(f"Stan: {controller.state}")

        input("Naciśnij Enter aby potwierdzić usunięcie (CONFIRM)...")
        controller.confirm_removal()
        print(f"Stan: {controller.state}")

        print("\nRozłączanie...")
        controller.disconnect()
        print("Rozłączono.")
    else:
        print("Nie udało się połączyć z Arduino.")

if __name__ == "__main__":
    main()
