"""
ArduinoController - komunikacja z Arduino przez serial
"""
import serial
import serial.tools.list_ports
import threading
import time
from enum import Enum
from typing import Optional, Callable, List


class ConveyorState(Enum):
    DISCONNECTED = "disconnected"
    STOPPED = "stopped"
    RUNNING = "running"
    WAITING_FOR_OPERATOR = "waiting"


class ArduinoController:
    """
    Steruje taśmą przez Arduino.
    
    Komendy: RUN, STOP, STATUS, REJECT, CONFIRM
    Odpowiedzi: OK:RUNNING, OK:STOPPED, OK:WAITING, ERROR:msg
    """

    def __init__(self, port: Optional[str] = None, baudrate: int = 9600):
        self.port = port
        self.baudrate = baudrate
        self.serial: Optional[serial.Serial] = None
        self.state = ConveyorState.DISCONNECTED
        self._running = False
        self._read_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.on_state_change: Optional[Callable[[ConveyorState], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    @staticmethod
    def list_ports() -> List[str]:
        """Listuje porty COM, preferuje COM6."""
        ports = serial.tools.list_ports.comports()
        port_names = [port.device for port in ports]

        if 'COM6' in port_names:
            port_names.remove('COM6')
            port_names.insert(0, 'COM6')

        if len(port_names) > 1 and 'COM1' in port_names:
            port_names.remove('COM1')

        return port_names

    def connect(self, port: Optional[str] = None) -> bool:
        if port:
            self.port = port

        if not self.port:
            ports = self.list_ports()
            if ports:
                self.port = ports[0]
            else:
                if self.on_error:
                    self.on_error("Nie znaleziono portów COM")
                return False

        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1
            )
            print(f"[Arduino] Połączono z portem {self.port}, czekam 2s na reset...")
            time.sleep(2)
            print(f"[Arduino] Arduino gotowe, uruchamiam wątek odczytu...")

            self._running = True
            self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._read_thread.start()

            self._set_state(ConveyorState.STOPPED)
            print(f"[Arduino] Połączenie zakończone sukcesem")
            return True

        except serial.SerialException as e:
            if self.on_error:
                self.on_error(f"Błąd połączenia: {e}")
            return False

    def disconnect(self):
        self._running = False
        if self._read_thread:
            self._read_thread.join(timeout=1)
        if self.serial and self.serial.is_open:
            self.serial.close()
        self._set_state(ConveyorState.DISCONNECTED)

    def is_connected(self) -> bool:
        return self.serial is not None and self.serial.is_open

    def run(self) -> bool:
        return self._send_command("RUN")

    def stop(self) -> bool:
        return self._send_command("STOP")

    def stop_for_rejection(self) -> bool:
        """Zatrzymuje taśmę i czeka na usunięcie wadliwego ciastka."""
        success = self._send_command("REJECT")
        if success:
            self._set_state(ConveyorState.WAITING_FOR_OPERATOR)
        return success

    def confirm_removal(self) -> bool:
        """Operator potwierdza usunięcie ciastka."""
        success = self._send_command("CONFIRM")
        if success:
            self._set_state(ConveyorState.RUNNING)
        return success

    def get_status(self) -> ConveyorState:
        self._send_command("STATUS")
        return self.state

    def _send_command(self, command: str) -> bool:
        if not self.is_connected():
            if self.on_error:
                self.on_error("Arduino nie jest podłączone")
            print(f"[Arduino] Błąd: Nie połączono, komenda '{command}' nie wysłana")
            return False

        try:
            with self._lock:
                print(f"[Arduino] Wysyłanie komendy: {command}")
                self.serial.write(f"{command}\n".encode('utf-8'))
                self.serial.flush()
            return True
        except serial.SerialException as e:
            if self.on_error:
                self.on_error(f"Błąd wysyłania: {e}")
            return False

    def _read_loop(self):
        while self._running and self.serial and self.serial.is_open:
            try:
                if self.serial.in_waiting > 0:
                    line = self.serial.readline().decode('utf-8').strip()
                    self._process_response(line)
            except serial.SerialException:
                break
            except UnicodeDecodeError:
                continue
            time.sleep(0.01)

    def _process_response(self, response: str):
        if not response:
            return

        print(f"[Arduino] Otrzymano odpowiedź: {response}")

        if response.startswith("OK:"):
            status = response[3:]
            if status == "RUNNING":
                self._set_state(ConveyorState.RUNNING)
            elif status == "STOPPED":
                self._set_state(ConveyorState.STOPPED)
            elif status == "WAITING":
                self._set_state(ConveyorState.WAITING_FOR_OPERATOR)
        elif response.startswith("ERROR:"):
            error_msg = response[6:]
            if self.on_error:
                self.on_error(error_msg)

    def _set_state(self, new_state: ConveyorState):
        if self.state != new_state:
            self.state = new_state
            if self.on_state_change:
                self.on_state_change(new_state)

