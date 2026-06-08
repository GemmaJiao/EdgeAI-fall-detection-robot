#!/usr/bin/env python3
"""Multi-channel alert manager for buzzer, LED, voice, and network alerts."""

import json
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


class AlertManager:
    """Runs local and network alert channels."""

    def __init__(self, config):
        self.config = config
        self.channels = config.get('channels', [])
        self.alert_active = False
        self.alert_lock = threading.Lock()
        self.buzzer_channel = None
        self.buzzer_active = False
        self.buzzer_lock = threading.Lock()
        self.rosmaster_bot = None

        self._init_channels()

    def _init_channels(self):
        try:
            for channel in self.channels:
                if channel.get('enabled', True) is False:
                    continue

                channel_type = channel.get('type')

                if channel_type == 'buzzer':
                    self.buzzer_channel = channel
                    self._init_buzzer(channel)
                elif channel_type == 'led':
                    self._init_led(channel)
                elif channel_type == 'voice':
                    self._init_voice(channel)
                elif channel_type == 'network':
                    pass

                print(f"[AlertManager] Initialized alert channel: {channel_type}")

        except Exception as e:
            print(f"[AlertManager] Alert channel initialization failed: {e}")

    def _init_buzzer(self, config):
        if self._init_rosmaster_buzzer():
            print("[AlertManager] Buzzer initialized through Rosmaster_Lib")
            return

        try:
            import RPi.GPIO as GPIO

            self.GPIO = GPIO
            self.GPIO.setwarnings(False)
            self.GPIO.setmode(self.GPIO.BCM)

            gpio_pin = config.get('gpio_pin')
            off_level = self._gpio_off_level(config)
            self.GPIO.setup(gpio_pin, self.GPIO.OUT)
            self.GPIO.output(gpio_pin, off_level)

            print(f"[AlertManager] Buzzer initialized: GPIO {gpio_pin}")

        except ImportError:
            print("[AlertManager] RPi.GPIO is not installed; buzzer unavailable")
        except Exception as e:
            print(f"[AlertManager] Buzzer initialization failed: {e}")

    def _init_rosmaster_buzzer(self):
        try:
            self._add_rosmaster_lib_path()
            try:
                from Rosmaster_Lib import Rosmaster
            except ImportError:
                from Rosmaster_Lib.Rosmaster_Lib import Rosmaster

            self.rosmaster_bot = Rosmaster()
            self.rosmaster_bot.set_beep(0)
            return True
        except Exception as e:
            print(f"[AlertManager] Rosmaster_Lib buzzer unavailable: {e}")
            self.rosmaster_bot = None
            return False

    def _add_rosmaster_lib_path(self):
        search_roots = [
            Path.home() / 'software' / 'py_install',
            Path.home() / 'software' / 'py_install' / 'build' / 'lib',
            Path.home() / 'ROS' / 'R2' / 'yahboomcar_ws',
            Path.home() / 'ROS',
            Path.home() / 'yahboomcar_ws',
            Path.home() / 'Yahboom',
        ]

        for root in search_roots:
            if not root.exists():
                continue

            for lib_path in root.rglob('Rosmaster_Lib.py'):
                lib_dir = str(lib_path.parent)
                if lib_path.parent.name == 'Rosmaster_Lib':
                    lib_dir = str(lib_path.parent.parent)
                if lib_dir not in sys.path:
                    sys.path.insert(0, lib_dir)
                print(f"[AlertManager] Found Rosmaster_Lib: {lib_path}")
                return

    def _init_led(self, config):
        try:
            import RPi.GPIO as GPIO

            self.GPIO = GPIO
            self.GPIO.setwarnings(False)
            self.GPIO.setmode(self.GPIO.BCM)

            gpio_pin = config.get('gpio_pin')
            self.GPIO.setup(gpio_pin, self.GPIO.OUT)
            self.GPIO.output(gpio_pin, self.GPIO.LOW)

            print(f"[AlertManager] LED initialized: GPIO {gpio_pin}")

        except ImportError:
            print("[AlertManager] RPi.GPIO is not installed; LED unavailable")
        except Exception as e:
            print(f"[AlertManager] LED initialization failed: {e}")

    def _init_voice(self, config):
        try:
            import pyttsx3

            self.tts_engine = pyttsx3.init()
            self.tts_engine.setProperty('rate', 150)
            self.tts_engine.setProperty('volume', 1.0)
            print("[AlertManager] Voice engine initialized")

        except ImportError:
            print("[AlertManager] pyttsx3 not installed; trying espeak")
            try:
                import subprocess

                subprocess.run(['espeak', '--version'], capture_output=True, check=False)
                self.use_espeak = True
            except Exception:
                print("[AlertManager] Voice alert unavailable")

    def _gpio_on_level(self, config):
        active_high = config.get('active_high', True)
        return self.GPIO.HIGH if active_high else self.GPIO.LOW

    def _gpio_off_level(self, config):
        active_high = config.get('active_high', True)
        return self.GPIO.LOW if active_high else self.GPIO.HIGH

    def trigger_buzzer_alert(self, duration=None, interval=None):
        """Trigger only the buzzer. This is used directly on fall detection."""
        if self.buzzer_channel is None:
            print("[AlertManager] Buzzer channel is not configured")
            return

        with self.buzzer_lock:
            if self.buzzer_active:
                return
            self.buzzer_active = True

        config = dict(self.buzzer_channel)
        if duration is not None:
            config['duration'] = duration
        if interval is not None:
            config['interval'] = interval

        def run_buzzer():
            try:
                self._trigger_buzzer(config)
            finally:
                with self.buzzer_lock:
                    self.buzzer_active = False

        threading.Thread(target=run_buzzer, daemon=True).start()

    def trigger_all_channels(self, message="Fall detected!"):
        with self.alert_lock:
            if self.alert_active:
                return
            self.alert_active = True

        print(f"[AlertManager] Trigger alert: {message}")
        threading.Thread(
            target=self._run_alert_sequence,
            args=(message,),
            daemon=True,
        ).start()

    def _run_alert_sequence(self, message):
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[AlertManager] Alert start time: {timestamp}")

            threads = []
            for channel in self.channels:
                if channel.get('enabled', True) is False:
                    continue

                channel_type = channel.get('type')

                if channel_type == 'buzzer':
                    t = threading.Thread(target=self._trigger_buzzer, args=(channel,))
                elif channel_type == 'led':
                    t = threading.Thread(target=self._trigger_led, args=(channel,))
                elif channel_type == 'voice':
                    t = threading.Thread(target=self._trigger_voice, args=(channel, message))
                elif channel_type == 'network':
                    t = threading.Thread(target=self._trigger_network, args=(channel, message))
                else:
                    continue

                threads.append(t)

            for thread in threads:
                thread.start()

            for thread in threads:
                thread.join(timeout=30)

        finally:
            with self.alert_lock:
                self.alert_active = False
            print("[AlertManager] Alert sequence completed")

    def _trigger_buzzer(self, config):
        try:
            if self.rosmaster_bot is not None:
                duration_ms = int(config.get('rosmaster_on_time', config.get('duration', 2.0) * 1000))
                duration_ms = max(10, (duration_ms // 10) * 10)
                self.rosmaster_bot.set_beep(duration_ms)
                print(f"[AlertManager] Rosmaster buzzer alert completed: {duration_ms} ms")
                return

            if not hasattr(self, 'GPIO'):
                print("[AlertManager] Buzzer unavailable: GPIO is not initialized")
                return

            gpio_pin = config.get('gpio_pin')
            duration = config.get('duration', 2.0)
            interval = config.get('interval', 0.5)
            on_level = self._gpio_on_level(config)
            off_level = self._gpio_off_level(config)

            end_time = time.time() + duration
            while time.time() < end_time:
                self.GPIO.output(gpio_pin, on_level)
                time.sleep(interval)
                self.GPIO.output(gpio_pin, off_level)
                time.sleep(interval)

            self.GPIO.output(gpio_pin, off_level)
            print("[AlertManager] Buzzer alert completed")

        except Exception as e:
            print(f"[AlertManager] Buzzer alert failed: {e}")

    def _trigger_led(self, config):
        try:
            if not hasattr(self, 'GPIO'):
                print("[AlertManager] LED unavailable: GPIO is not initialized")
                return

            gpio_pin = config.get('gpio_pin')
            duration = config.get('duration', 2.0)
            interval = config.get('interval', 0.5)
            end_time = time.time() + duration

            while time.time() < end_time:
                self.GPIO.output(gpio_pin, self.GPIO.HIGH)
                time.sleep(interval)
                self.GPIO.output(gpio_pin, self.GPIO.LOW)
                time.sleep(interval)

            self.GPIO.output(gpio_pin, self.GPIO.LOW)
            print("[AlertManager] LED alert completed")

        except Exception as e:
            print(f"[AlertManager] LED alert failed: {e}")

    def _trigger_voice(self, config, message):
        try:
            if hasattr(self, 'tts_engine'):
                self.tts_engine.say(message)
                self.tts_engine.runAndWait()
            elif hasattr(self, 'use_espeak') and self.use_espeak:
                import subprocess

                subprocess.run(['espeak', message], check=False)

            print(f"[AlertManager] Voice alert completed: {message}")

        except Exception as e:
            print(f"[AlertManager] Voice alert failed: {e}")

    def _trigger_network(self, config, message):
        try:
            mode = config.get('mode', 'unicast')
            target_ips = config.get('target_ips', [])
            broadcast_ip = config.get('broadcast_ip', '255.255.255.255')
            port = config.get('port', 5000)
            repeat_count = max(1, int(config.get('repeat_count', 1)))
            repeat_interval = max(0.0, float(config.get('repeat_interval', 0.2)))

            alert_data = {
                'timestamp': datetime.now().isoformat(),
                'type': 'FALL_DETECTED',
                'message': message,
                'severity': 'CRITICAL',
                'source': socket.gethostname(),
                'project': 'EdgeAIProject',
            }

            destinations = []
            if mode == 'broadcast':
                destinations.append((broadcast_ip, True))
            destinations.extend((target_ip, False) for target_ip in target_ips)

            for _ in range(repeat_count):
                for target_ip, broadcast in destinations:
                    self._send_alert_to_device(target_ip, port, alert_data, broadcast=broadcast)
                if repeat_count > 1:
                    time.sleep(repeat_interval)

            print(f"[AlertManager] Network alert sent to {len(destinations)} destination(s)")

        except Exception as e:
            print(f"[AlertManager] Network alert failed: {e}")

    def _send_alert_to_device(self, ip, port, data, broadcast=False):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(2)
            if broadcast:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

            message = json.dumps(data).encode('utf-8')
            sock.sendto(message, (ip, port))
            sock.close()

            print(f"[AlertManager] Alert sent to {ip}:{port}")

        except socket.timeout:
            print(f"[AlertManager] Alert send timeout: {ip}:{port}")
        except Exception as e:
            print(f"[AlertManager] Alert send failed: {ip}:{port} - {e}")

    def stop_all_channels(self):
        try:
            if hasattr(self, 'GPIO'):
                for channel in self.channels:
                    if channel.get('type') in ['buzzer', 'led']:
                        if channel.get('type') == 'buzzer' and self.rosmaster_bot is not None:
                            continue
                        gpio_pin = channel.get('gpio_pin')
                        if channel.get('type') == 'buzzer':
                            self.GPIO.output(gpio_pin, self._gpio_off_level(channel))
                        else:
                            self.GPIO.output(gpio_pin, self.GPIO.LOW)

                self.GPIO.cleanup()

            if hasattr(self, 'tts_engine'):
                self.tts_engine.stop()

            print("[AlertManager] All alert channels stopped")

        except Exception as e:
            print(f"[AlertManager] Failed to stop alert channels: {e}")


if __name__ == '__main__':
    config = {
        'channels': [
            {'type': 'buzzer', 'gpio_pin': 17, 'duration': 2.0, 'interval': 0.5},
            {'type': 'led', 'gpio_pin': 27, 'duration': 2.0, 'interval': 0.5},
            {
                'type': 'network',
                'mode': 'broadcast',
                'broadcast_ip': '255.255.255.255',
                'target_ips': [],
                'port': 5000,
                'repeat_count': 3,
                'repeat_interval': 0.2,
            },
        ]
    }

    manager = AlertManager(config)
    manager.trigger_all_channels("Fall detected!")
    time.sleep(3)
    manager.stop_all_channels()
