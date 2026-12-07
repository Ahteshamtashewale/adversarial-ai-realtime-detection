"""Lightweight real-time network threat detector.

Uses Scapy to observe IP packets on the host interface and applies transparent
heuristics to surface suspicious source IPs. This is a defensive monitoring
module; it does not send packets or attack anything.
"""
import threading
import time
from collections import Counter, defaultdict, deque
from datetime import datetime

try:
    from scapy.all import sniff, IP, TCP, UDP, ICMP, get_if_list
    SCAPY_AVAILABLE = True
except Exception:
    SCAPY_AVAILABLE = False


class RealtimeDetector:
    def __init__(self, max_events=250):
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.packet_window = deque(maxlen=20000)  # (ts, src, dst, proto, sport, dport, flags, length)
        self.events = deque(maxlen=max_events)
        self.stats = Counter()
        self.last_alert = {}
        self.started_at = None
        self.interface = None
        self.total_packets = 0

    def available(self):
        return SCAPY_AVAILABLE

    def interfaces(self):
        if not SCAPY_AVAILABLE:
            return []
        try:
            return get_if_list()
        except Exception:
            return []

    def _packet_info(self, pkt):
        if not SCAPY_AVAILABLE or IP not in pkt:
            return None
        ip = pkt[IP]
        proto = 'IP'
        sport = dport = None
        flags = ''
        if TCP in pkt:
            proto = 'TCP'
            sport = int(pkt[TCP].sport)
            dport = int(pkt[TCP].dport)
            flags = str(pkt[TCP].flags)
        elif UDP in pkt:
            proto = 'UDP'
            sport = int(pkt[UDP].sport)
            dport = int(pkt[UDP].dport)
        elif ICMP in pkt:
            proto = 'ICMP'
        return (time.time(), ip.src, ip.dst, proto, sport, dport, flags, len(pkt))

    def on_packet(self, pkt):
        info = self._packet_info(pkt)
        if not info:
            return
        ts, src, dst, proto, sport, dport, flags, length = info
        with self.lock:
            self.packet_window.append(info)
            self.total_packets += 1
            self.stats['packets'] += 1
            self.stats[f'proto_{proto}'] += 1
            self.stats['bytes'] += length
            self._detect_locked(ts)

    def _recent_locked(self, seconds=10):
        cutoff = time.time() - seconds
        while self.packet_window and self.packet_window[0][0] < cutoff:
            self.packet_window.popleft()
        return list(self.packet_window)

    def _emit_locked(self, src, dst, attack, severity, confidence, evidence, protocol='IP', port=None):
        key = (src, attack, dst, port)
        now = time.time()
        if now - self.last_alert.get(key, 0) < 10:
            return
        self.last_alert[key] = now
        event = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'source_ip': src,
            'destination_ip': dst,
            'attack_type': attack,
            'severity': severity,
            'confidence': round(float(confidence), 1),
            'protocol': protocol,
            'destination_port': port,
            'evidence': evidence,
            'status': 'ACTIVE',
        }
        self.events.appendleft(event)
        self.stats['alerts'] += 1
        self.stats[f'attack_{attack}'] += 1

    def _detect_locked(self, ts):
        rows = self._recent_locked(10)
        if not rows:
            return
        by_src = defaultdict(list)
        for row in rows:
            by_src[row[1]].append(row)

        for src, packets in by_src.items():
            # SYN flood: many TCP SYN packets in a short window.
            syns = [r for r in packets if r[3] == 'TCP' and 'S' in r[6] and 'A' not in r[6]]
            if len(syns) >= 50:
                dst = Counter(r[2] for r in syns).most_common(1)[0][0]
                self._emit_locked(src, dst, 'SYN Flood / DoS', 'HIGH', min(99, 70 + len(syns) / 2),
                                   f'{len(syns)} SYN packets observed in 10 seconds', 'TCP', Counter(r[5] for r in syns).most_common(1)[0][0])

            # UDP flood.
            udps = [r for r in packets if r[3] == 'UDP']
            if len(udps) >= 100:
                dst = Counter(r[2] for r in udps).most_common(1)[0][0]
                self._emit_locked(src, dst, 'UDP Flood', 'HIGH', min(99, 72 + len(udps) / 4),
                                   f'{len(udps)} UDP packets observed in 10 seconds', 'UDP', Counter(r[5] for r in udps).most_common(1)[0][0])

            # ICMP flood.
            icmps = [r for r in packets if r[3] == 'ICMP']
            if len(icmps) >= 50:
                dst = Counter(r[2] for r in icmps).most_common(1)[0][0]
                self._emit_locked(src, dst, 'ICMP Flood', 'MEDIUM', min(99, 70 + len(icmps) / 3),
                                   f'{len(icmps)} ICMP packets observed in 10 seconds', 'ICMP', None)

            # Port scan: one source touches many destination ports.
            tcp_udp = [r for r in packets if r[3] in ('TCP', 'UDP') and r[5] is not None]
            unique_ports = set(r[5] for r in tcp_udp)
            if len(unique_ports) >= 12:
                dst = Counter(r[2] for r in tcp_udp).most_common(1)[0][0]
                self._emit_locked(src, dst, 'Port Scan', 'MEDIUM', min(99, 65 + len(unique_ports) * 2),
                                   f'{len(unique_ports)} destination ports touched in 10 seconds', 'TCP/UDP', None)

            # Generic burst detector.
            if len(packets) >= 250:
                dst = Counter(r[2] for r in packets).most_common(1)[0][0]
                self._emit_locked(src, dst, 'High-Rate Traffic', 'MEDIUM', min(99, 60 + len(packets) / 10),
                                   f'{len(packets)} packets from source in 10 seconds', packets[-1][3], packets[-1][5])

    def start(self, interface=None):
        if not SCAPY_AVAILABLE:
            return False, 'Scapy is not installed. Install dependencies from requirements.txt.'
        with self.lock:
            if self.running:
                return True, 'Detector already running.'
            self.running = True
            self.interface = interface or None
            self.started_at = datetime.now().isoformat(timespec='seconds')
            self.packet_window.clear()
            self.events.clear()
            self.stats.clear()
            self.total_packets = 0

        def worker():
            try:
                sniff(iface=self.interface, prn=self.on_packet, store=False,
                      filter='ip', stop_filter=lambda _: not self.running)
            except Exception as exc:
                with self.lock:
                    self.events.appendleft({
                        'timestamp': datetime.now().isoformat(timespec='seconds'),
                        'source_ip': 'SYSTEM', 'destination_ip': '-',
                        'attack_type': 'Capture Error', 'severity': 'INFO',
                        'confidence': 100.0, 'protocol': '-', 'destination_port': None,
                        'evidence': str(exc), 'status': 'STOPPED'
                    })
                self.running = False

        self.thread = threading.Thread(target=worker, daemon=True, name='realtime-packet-sniffer')
        self.thread.start()
        return True, 'Real-time detector started.'

    def stop(self):
        with self.lock:
            self.running = False
        return True

    def snapshot(self):
        with self.lock:
            rows = self._recent_locked(60)
            sources = Counter(r[1] for r in rows)
            destinations = Counter(r[2] for r in rows)
            protocols = Counter(r[3] for r in rows)
            top_sources = [
                {'ip': ip, 'packets': count}
                for ip, count in sources.most_common(10)
            ]
            return {
                'running': self.running,
                'scapy_available': SCAPY_AVAILABLE,
                'interface': self.interface or 'default',
                'started_at': self.started_at,
                'packets_captured': self.total_packets,
                'packets_last_60s': len(rows),
                'bytes_last_60s': sum(r[7] for r in rows),
                'protocols': dict(protocols),
                'unique_source_ips': len(sources),
                'unique_destination_ips': len(destinations),
                'top_sources': top_sources,
                'events': list(self.events)[:50],
            }
