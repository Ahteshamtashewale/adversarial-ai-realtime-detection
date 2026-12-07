# Real-Time Network Detection Module

This version keeps the original adversarial attack/defense flow and adds a separate **Real-Time Network Detection** section.

## What it detects
- SYN Flood / DoS
- UDP Flood
- ICMP Flood
- Port Scan
- High-rate traffic bursts

The detector captures live IP packets with Scapy, aggregates traffic by source IP, destination IP, protocol and port, then raises defensive alerts when configurable behavioral thresholds are exceeded.

## Dashboard
The Streamlit dashboard has two modes:
1. **Adversarial AI Lab** — original image attack/defense workflow.
2. **Real-Time Network Monitor** — start/stop live capture, show packets, source IPs, attack type, severity, confidence, protocol, destination port and evidence.

## Run
1. Install Npcap on Windows (WinPcap-compatible mode is recommended for Scapy).
2. Open an Administrator terminal for packet capture permissions.
3. Install packages:
   `pip install -r requirements.txt`
4. Start backend:
   `python app.py`
5. In another terminal start dashboard:
   `streamlit run dashboard.py`

Use only on networks/interfaces you are authorized to monitor. The module is passive: it captures and analyzes traffic; it does not generate attack traffic.
