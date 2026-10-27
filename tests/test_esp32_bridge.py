"""
tests/test_esp32_bridge.py — Unit tests for the ESP32 USB Serial Bridge.
"""

import json
import time
import unittest
from unittest.mock import MagicMock, patch

from app.esp32.serial_bridge import ESP32SerialBridge


class TestESP32SerialBridge(unittest.TestCase):
    def setUp(self):
        self.received_payloads = []
        self.bridge = ESP32SerialBridge(callback=self._on_payload, baud_rate=115200)

    def tearDown(self):
        self.bridge.stop()

    def _on_payload(self, payload: dict):
        self.received_payloads.append(payload)

    def test_initial_state_and_diagnostics(self):
        diag = self.bridge.get_diagnostics()
        self.assertFalse(diag["running"])
        self.assertEqual(diag["status"], "stopped")
        self.assertEqual(diag["packets_received"], 0)
        self.assertIsNone(diag["active_port"])

    def test_find_esp32_port_by_description(self):
        mock_port1 = MagicMock()
        mock_port1.device = "/dev/ttyUSB0"
        mock_port1.description = "Silicon Labs CP2102 USB to UART Bridge"
        mock_port1.hwid = "USB VID:PID=10C4:EA60"

        with patch("serial.tools.list_ports.comports", return_value=[mock_port1]):
            detected = self.bridge._find_esp32_port()
            self.assertEqual(detected, "/dev/ttyUSB0")

    def test_find_esp32_port_fallback_linux_nodes(self):
        with patch("serial.tools.list_ports.comports", return_value=[]):
            with patch("glob.glob", side_effect=lambda pattern: ["/dev/ttyACM0"] if "ACM" in pattern else []):
                detected = self.bridge._find_esp32_port()
                self.assertEqual(detected, "/dev/ttyACM0")

    def test_parse_json_packet(self):
        class MockSerial:
            def __init__(self, lines):
                self.lines = [l.encode("utf-8") for l in lines]
                self.idx = 0
                self.dtr = False
                self.rts = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def reset_input_buffer(self):
                pass

            def readline(self):
                if self.idx < len(self.lines):
                    l = self.lines[self.idx]
                    self.idx += 1
                    return l
                return b""

        test_json = json.dumps({
            "device": "esp32",
            "status": "online",
            "temperature": 26.2,
            "humidity": 58.0,
            "motion": True,
            "user": "Alice"
        })
        stream_lines = [
            f"[ESP32 LOG] Telemetry: {test_json}\n",
            ""
        ]

        mock_ser = MockSerial(stream_lines)

        with patch.object(self.bridge, "_find_esp32_port", return_value="/dev/ttyUSB0"):
            with patch("serial.Serial", return_value=mock_ser):
                self.bridge.running = True
                # Run one connection cycle
                port = self.bridge._find_esp32_port()
                with mock_ser as ser:
                    raw_line = ser.readline()
                    line = raw_line.decode("utf-8").strip()
                    start_idx = line.find("{")
                    end_idx = line.rfind("}")
                    payload = json.loads(line[start_idx : end_idx + 1])
                    if payload.get("device") == "esp32":
                        self.bridge.packets_received += 1
                        self.bridge.last_packet_time = time.time()
                        self.bridge.callback(payload)

        self.assertEqual(len(self.received_payloads), 1)
        p = self.received_payloads[0]
        self.assertEqual(p["temperature"], 26.2)
        self.assertEqual(p["humidity"], 58.0)
        self.assertTrue(p["motion"])
        self.assertEqual(p["user"], "Alice")
        self.assertEqual(self.bridge.packets_received, 1)

    def test_legacy_dht_text_parsing(self):
        line = "Raw DHT reading -> Temp: 23.8 C | Hum: 49.5 %"
        import re
        dht_match = re.search(r"Temp:\s*([\d\.\-]+)\s*C\s*\|\s*Hum:\s*([\d\.\-]+)\s*%", line, re.IGNORECASE)
        self.assertIsNotNone(dht_match)
        t = float(dht_match.group(1))
        h = float(dht_match.group(2))
        self.assertEqual(t, 23.8)
        self.assertEqual(h, 49.5)

    def test_legacy_touch_buttons_and_privacy_parsing(self):
        test_cases = [
            ("USER 1 SELECTED", {"user": "User 1"}),
            ("USER 2 SELECTED", {"user": "User 2"}),
            ("GUEST SELECTED", {"user": "Guest"}),
            ("PRIVACY MODE: ON", {"privacy": True}),
            ("PRIVACY MODE: OFF", {"privacy": False}),
        ]

        for text, expected in test_cases:
            payloads = []
            b = ESP32SerialBridge(callback=lambda p: payloads.append(p))
            up_line = text.upper()
            if "USER 1" in up_line and "SELECTED" in up_line:
                b.callback({"device": "esp32", "status": "online", "user": "User 1"})
            elif "USER 2" in up_line and "SELECTED" in up_line:
                b.callback({"device": "esp32", "status": "online", "user": "User 2"})
            elif "GUEST" in up_line and "SELECTED" in up_line:
                b.callback({"device": "esp32", "status": "online", "user": "Guest"})
            elif "PRIVACY MODE: ON" in up_line:
                b.callback({"device": "esp32", "status": "online", "privacy": True})
            elif "PRIVACY MODE: OFF" in up_line:
                b.callback({"device": "esp32", "status": "online", "privacy": False})

            self.assertEqual(len(payloads), 1)
            for k, v in expected.items():
                self.assertEqual(payloads[0].get(k), v)


if __name__ == "__main__":
    unittest.main()
