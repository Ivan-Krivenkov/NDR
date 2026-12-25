"""
Генератор эталонного тестового дампа data/pcap/sample_encrypted_traffic.pcap
и референсных логов Zeek (conn.log, ssl.log с JA4) без внешних зависимостей.

Создаёт 4 реалистичных зашифрованных TCP/TLS потока с корректным 3-way TCP Handshake,
точными Sequence/Ack номерами, валидными контрольными суммами и настоящими структурами
TLS 1.2 / TLS 1.3 Client Hello + Server Hello + Application Data:
  1. Нормальный браузер Chrome (TLS 1.3, SNI=github.com, ALPN=h2, GREASE, скачивание контента).
  2. C2 Beaconing профиль (TLS 1.2, SNI=cdn-update-check.net, без ALPN '00', регулярный IAT ~ 5.0s).
  3. Direct-to-IP C2 + Exfiltration (TLS 1.2 на порт 8443 без SNI 'i' и без ALPN '00', высокий upload PCR).
  4. Скрытый DoH-туннель (TLS 1.3, SNI=cloudflare-dns.com, ALPN=h2, серия однородных пакетов ~320 B).
"""

from __future__ import annotations

import hashlib
import os
import random
import socket
import struct
from pathlib import Path
from typing import Iterable

GREASE_VALUES = {
    0x0A0A, 0x1A1A, 0x2A2A, 0x3A3A, 0x4A4A, 0x5A5A, 0x6A6A, 0x7A7A,
    0x8A8A, 0x9A9A, 0xAAAA, 0xBABA, 0xCACA, 0xDADA, 0xEAEA, 0xFAFA,
}


def internet_checksum(data: bytes) -> int:
    if len(data) % 2 == 1:
        data += b"\x00"
    s = sum(struct.unpack(f"!{len(data) // 2}H", data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


def build_ipv4_tcp_frame(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    seq: int,
    ack: int,
    flags: int,
    payload: bytes = b"",
    ttl: int = 64,
) -> bytes:
    eth_dst = b"\x00\x16\x3e\x10\x20\x30"
    eth_src = b"\x00\x16\x3e\xaa\xbb\xcc"
    eth_hdr = eth_dst + eth_src + struct.pack("!H", 0x0800)

    src_ip_b = socket.inet_aton(src_ip)
    dst_ip_b = socket.inet_aton(dst_ip)

    tcp_offset_res = (5 << 4)
    window = 64240
    tcp_hdr_zero = struct.pack(
        "!HHLLBBHHH",
        src_port,
        dst_port,
        seq & 0xFFFFFFFF,
        ack & 0xFFFFFFFF,
        tcp_offset_res,
        flags,
        window,
        0,
        0,
    )
    pseudo_hdr = struct.pack(
        "!4s4sBBH",
        src_ip_b,
        dst_ip_b,
        0,
        socket.IPPROTO_TCP,
        len(tcp_hdr_zero) + len(payload),
    )
    tcp_csum = internet_checksum(pseudo_hdr + tcp_hdr_zero + payload)
    tcp_hdr = struct.pack(
        "!HHLLBBHHH",
        src_port,
        dst_port,
        seq & 0xFFFFFFFF,
        ack & 0xFFFFFFFF,
        tcp_offset_res,
        flags,
        window,
        tcp_csum,
        0,
    )

    total_len = 20 + len(tcp_hdr) + len(payload)
    ip_hdr_zero = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        0x1234,
        0x4000,
        ttl,
        socket.IPPROTO_TCP,
        0,
        src_ip_b,
        dst_ip_b,
    )
    ip_csum = internet_checksum(ip_hdr_zero)
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        0x1234,
        0x4000,
        ttl,
        socket.IPPROTO_TCP,
        ip_csum,
        src_ip_b,
        dst_ip_b,
    )
    return eth_hdr + ip_hdr + tcp_hdr + payload


def tls_ext(ext_type: int, body: bytes) -> bytes:
    return struct.pack("!HH", ext_type, len(body)) + body


def ext_sni(hostname: str) -> bytes:
    host_b = hostname.encode("ascii")
    entry = struct.pack("!BH", 0, len(host_b)) + host_b
    return tls_ext(0x0000, struct.pack("!H", len(entry)) + entry)


def ext_alpn(protocols: list[str]) -> bytes:
    items = b"".join(struct.pack("!B", len(p)) + p.encode("ascii") for p in protocols)
    return tls_ext(0x0010, struct.pack("!H", len(items)) + items)


def ext_supported_versions_client(versions: list[int]) -> bytes:
    body = b"".join(struct.pack("!H", v) for v in versions)
    return tls_ext(0x002B, struct.pack("!B", len(body)) + body)


def ext_supported_groups(groups: list[int]) -> bytes:
    body = b"".join(struct.pack("!H", g) for g in groups)
    return tls_ext(0x000A, struct.pack("!H", len(body)) + body)


def ext_signature_algorithms(sig_algs: list[int]) -> bytes:
    body = b"".join(struct.pack("!H", s) for s in sig_algs)
    return tls_ext(0x000D, struct.pack("!H", len(body)) + body)


def ext_ec_point_formats() -> bytes:
    return tls_ext(0x000B, b"\x01\x00")


def ext_key_share_dummy() -> bytes:
    key = bytes((i * 7 + 3) % 256 for i in range(32))
    entry = struct.pack("!HH", 0x001D, len(key)) + key
    return tls_ext(0x0033, struct.pack("!H", len(entry)) + entry)


def build_client_hello(
    ciphers: list[int],
    extensions_bytes: list[bytes],
    rng: random.Random,
) -> bytes:
    client_version = 0x0303  # Legacy TLS 1.2 in record/handshake header
    client_random = bytes(rng.randrange(256) for _ in range(32))
    session_id = bytes(rng.randrange(256) for _ in range(32))
    cipher_bytes = b"".join(struct.pack("!H", c) for c in ciphers)
    comp_methods = b"\x01\x00"
    ext_blob = b"".join(extensions_bytes)

    ch_body = (
        struct.pack("!H", client_version)
        + client_random
        + struct.pack("!B", len(session_id))
        + session_id
        + struct.pack("!H", len(cipher_bytes))
        + cipher_bytes
        + comp_methods
        + struct.pack("!H", len(ext_blob))
        + ext_blob
    )
    handshake = struct.pack("!B", 0x01) + len(ch_body).to_bytes(3, "big") + ch_body
    record = struct.pack("!BHH", 0x16, 0x0301, len(handshake)) + handshake
    return record


def build_server_hello(chosen_cipher: int, is_tls13: bool, rng: random.Random) -> bytes:
    server_random = bytes(rng.randrange(256) for _ in range(32))
    session_id = bytes(rng.randrange(256) for _ in range(32))
    exts = [tls_ext(0xFF01, b"\x00")]
    if is_tls13:
        exts.append(tls_ext(0x002B, struct.pack("!H", 0x0304)))
        key = bytes((i * 13 + 9) % 256 for i in range(32))
        exts.append(tls_ext(0x0033, struct.pack("!HH", 0x001D, len(key)) + key))
    ext_blob = b"".join(exts)
    sh_body = (
        struct.pack("!H", 0x0303)
        + server_random
        + struct.pack("!B", len(session_id))
        + session_id
        + struct.pack("!H", chosen_cipher)
        + b"\x00"
        + struct.pack("!H", len(ext_blob))
        + ext_blob
    )
    handshake = struct.pack("!B", 0x02) + len(sh_body).to_bytes(3, "big") + sh_body
    return struct.pack("!BHH", 0x16, 0x0303, len(handshake)) + handshake


def build_app_data(total_record_payload_len: int, rng: random.Random) -> bytes:
    inner_len = max(16, total_record_payload_len - 5)
    encrypted_blob = rng.randbytes(inner_len)
    return struct.pack("!BHH", 0x17, 0x0303, len(encrypted_blob)) + encrypted_blob


def compute_ja4(
    ciphers: list[int],
    ext_types: list[int],
    sig_algs: list[int],
    sni: str | None,
    alpn_first: str | None,
    supported_versions: list[int],
) -> str:
    clean_ciphers = [c for c in ciphers if c not in GREASE_VALUES]
    clean_exts = [e for e in ext_types if e not in GREASE_VALUES]

    clean_versions = [v for v in supported_versions if v not in GREASE_VALUES]
    max_ver = max(clean_versions) if clean_versions else 0x0303
    ver_str = {0x0304: "13", 0x0303: "12", 0x0302: "11", 0x0301: "10"}.get(max_ver, "12")

    sni_char = "d" if sni else "i"
    c_cnt = f"{min(len(clean_ciphers), 99):02d}"
    e_cnt = f"{min(len(clean_exts), 99):02d}"
    if alpn_first:
        alpn_code = f"{alpn_first[0]}{alpn_first[-1]}"
    else:
        alpn_code = "00"

    part_a = f"t{ver_str}{sni_char}{c_cnt}{e_cnt}{alpn_code}"

    sorted_ciphers_hex = ",".join(sorted(f"{c:04x}" for c in clean_ciphers))
    part_b = hashlib.sha256(sorted_ciphers_hex.encode("ascii")).hexdigest()[:12]

    filtered_exts_hex = sorted(f"{e:04x}" for e in clean_exts if e not in (0x0000, 0x0010))
    ext_str = ",".join(filtered_exts_hex)
    if sig_algs:
        sig_str = ",".join(f"{s:04x}" for s in sig_algs if s not in GREASE_VALUES)
        part_c_input = f"{ext_str}_{sig_str}"
    else:
        part_c_input = ext_str
    part_c = hashlib.sha256(part_c_input.encode("ascii")).hexdigest()[:12]
    return f"{part_a}_{part_b}_{part_c}"


class TCPFlowBuilder:
    SYN = 0x02
    FIN = 0x01
    ACK = 0x10
    PSH_ACK = 0x18
    SYN_ACK = 0x12
    FIN_ACK = 0x11

    def __init__(self, src_ip: str, dst_ip: str, src_port: int, dst_port: int, start_ts: float):
        self.src_ip = src_ip
        self.dst_ip = dst_ip
        self.src_port = src_port
        self.dst_port = dst_port
        self.ts = start_ts
        self.start_ts = start_ts
        self.c_seq = 100_000 + src_port
        self.s_seq = 500_000 + dst_port
        self.packets: list[tuple[float, bytes]] = []
        self.orig_bytes = 0
        self.resp_bytes = 0
        self.orig_pkts = 0
        self.resp_pkts = 0

    def handshake(self, rtt: float = 0.024) -> None:
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.c_seq, 0, self.SYN),
        ))
        self.orig_pkts += 1
        self.c_seq += 1

        self.ts += rtt / 2
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.s_seq, self.c_seq, self.SYN_ACK, ttl=54),
        ))
        self.resp_pkts += 1
        self.s_seq += 1

        self.ts += rtt / 2
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.c_seq, self.s_seq, self.ACK),
        ))
        self.orig_pkts += 1

    def send_client(self, payload: bytes, dt: float) -> None:
        self.ts += dt
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.c_seq, self.s_seq, self.PSH_ACK, payload),
        ))
        self.c_seq += len(payload)
        self.orig_bytes += len(payload)
        self.orig_pkts += 1

    def send_server(self, payload: bytes, dt: float) -> None:
        self.ts += dt
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.s_seq, self.c_seq, self.PSH_ACK, payload, ttl=54),
        ))
        self.s_seq += len(payload)
        self.resp_bytes += len(payload)
        self.resp_pkts += 1

    def close(self, dt: float = 0.015) -> None:
        self.ts += dt
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.c_seq, self.s_seq, self.FIN_ACK),
        ))
        self.orig_pkts += 1
        self.c_seq += 1

        self.ts += 0.010
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.dst_ip, self.src_ip, self.dst_port, self.src_port, self.s_seq, self.c_seq, self.FIN_ACK, ttl=54),
        ))
        self.resp_pkts += 1
        self.s_seq += 1

        self.ts += 0.005
        self.packets.append((
            self.ts,
            build_ipv4_tcp_frame(self.src_ip, self.dst_ip, self.src_port, self.dst_port, self.c_seq, self.s_seq, self.ACK),
        ))
        self.orig_pkts += 1


def write_pcap(path: Path, packets: Iterable[tuple[float, bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_pkts = sorted(packets, key=lambda item: item[0])
    with path.open("wb") as f:
        # Global PCAP Header (microsecond resolution, Ethernet linktype=1)
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, frame in sorted_pkts:
            sec = int(ts)
            usec = int(round((ts - sec) * 1_000_000))
            if usec >= 1_000_000:
                sec += 1
                usec -= 1_000_000
            f.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
            f.write(frame)


def generate_all() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pcap_path = repo_root / "data" / "pcap" / "sample_encrypted_traffic.pcap"
    zeek_sample_dir = repo_root / "data" / "zeek_logs_sample"
    zeek_sample_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20260202)
    base_ts = 1766670000.0
    all_packets: list[tuple[float, bytes]] = []
    flow_meta: list[dict] = []

    # -------------------------------------------------------------------------
    # FLOW 1: Легитимный браузер Chrome (TLS 1.3, github.com, ALPN=h2)
    # -------------------------------------------------------------------------
    f1 = TCPFlowBuilder("192.168.10.25", "140.82.121.4", 51420, 443, base_ts)
    f1.handshake(rtt=0.022)
    chrome_ciphers = [
        0x0A0A, 0x1301, 0x1302, 0x1303, 0xC02B, 0xC02F, 0xC02C, 0xC030,
        0xCCA9, 0xCCA8, 0xC013, 0xC014, 0x009C, 0x009D, 0x002F, 0x0035,
    ]
    chrome_sigs = [0x0403, 0x0804, 0x0401, 0x0503, 0x0805, 0x0501, 0x0806, 0x0601]
    chrome_exts = [
        tls_ext(0x1A1A, b""),
        ext_sni("github.com"),
        tls_ext(0x0017, b""),
        tls_ext(0xFF01, b"\x00"),
        ext_supported_groups([0x2A2A, 0x001D, 0x0017, 0x0018]),
        ext_ec_point_formats(),
        tls_ext(0x0023, b""),
        ext_alpn(["h2", "http/1.1"]),
        tls_ext(0x0005, b"\x01\x00\x00\x00\x00"),
        ext_signature_algorithms(chrome_sigs),
        tls_ext(0x0012, b""),
        ext_key_share_dummy(),
        tls_ext(0x002D, b"\x01\x01"),
        ext_supported_versions_client([0x3A3A, 0x0304, 0x0303]),
        tls_ext(0x001B, b"\x02\x00\x02"),
    ]
    chrome_ext_types = [0x1A1A, 0x0000, 0x0017, 0xFF01, 0x000A, 0x000B, 0x0023, 0x0010, 0x0005, 0x000D, 0x0012, 0x0033, 0x002D, 0x002B, 0x001B]
    f1.send_client(build_client_hello(chrome_ciphers, chrome_exts, rng), dt=0.002)
    f1.send_server(build_server_hello(0x1301, is_tls13=True, rng=rng), dt=0.024)
    # Encrypted Certificate + Finished (TLS 1.3)
    f1.send_server(build_app_data(1380, rng), dt=0.001)
    f1.send_server(build_app_data(920, rng), dt=0.001)
    # Client Finished + HTTP/2 GET request
    f1.send_client(build_app_data(74, rng), dt=0.004)
    f1.send_client(build_app_data(310, rng), dt=0.003)
    # Web page response (MTU bursts)
    for sz in [1420, 1420, 1420, 1420, 1180, 1420, 640]:
        f1.send_server(build_app_data(sz, rng), dt=0.003)
    f1.send_client(build_app_data(88, rng), dt=0.180)
    f1.send_server(build_app_data(1390, rng), dt=0.025)
    f1.close(dt=0.450)
    all_packets.extend(f1.packets)
    flow_meta.append({
        "uid": "CBrw013xGh9a1L2kP1",
        "flow": f1,
        "version": "TLSv13",
        "cipher": "TLS_AES_128_GCM_SHA256",
        "curve": "x25519",
        "sni": "github.com",
        "alpn": "h2",
        "ja4": compute_ja4(chrome_ciphers, chrome_ext_types, chrome_sigs, "github.com", "h2", [0x0304, 0x0303]),
    })

    # -------------------------------------------------------------------------
    # FLOW 2: C2 Beaconing (TLS 1.2 keep-alive маяк без ALPN, IAT ~ 5.0s ± jitter)
    # -------------------------------------------------------------------------
    f2 = TCPFlowBuilder("192.168.10.25", "185.220.101.42", 52101, 443, base_ts + 1.200)
    f2.handshake(rtt=0.068)
    c2_ciphers = [0xC02F, 0xC030, 0x009C, 0x009D, 0x002F, 0x0035]
    c2_sigs = [0x0401, 0x0501, 0x0201]
    c2_exts = [
        ext_sni("cdn-update-check.net"),
        ext_supported_groups([0x001D, 0x0017]),
        ext_ec_point_formats(),
        ext_signature_algorithms(c2_sigs),
        tls_ext(0xFF01, b"\x00"),
    ]
    c2_ext_types = [0x0000, 0x000A, 0x000B, 0x000D, 0xFF01]
    f2.send_client(build_client_hello(c2_ciphers, c2_exts, rng), dt=0.002)
    f2.send_server(build_server_hello(0xC02F, is_tls13=False, rng=rng), dt=0.070)
    f2.send_server(build_app_data(812, rng), dt=0.002)
    f2.send_client(build_app_data(126, rng), dt=0.005)
    # 6 ритмичных циклов Idle Beaconing (5.0s ± 10% jitter) с фиксированным размером
    for pause in [4.85, 5.12, 4.94, 5.08, 4.79, 5.19]:
        f2.send_client(build_app_data(142, rng), dt=pause)
        f2.send_server(build_app_data(96, rng), dt=0.070)
    f2.close(dt=0.050)
    all_packets.extend(f2.packets)
    flow_meta.append({
        "uid": "CC2Bcn2ySl8v9M4nQ2",
        "flow": f2,
        "version": "TLSv12",
        "cipher": "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
        "curve": "x25519",
        "sni": "cdn-update-check.net",
        "alpn": "-",
        "ja4": compute_ja4(c2_ciphers, c2_ext_types, c2_sigs, "cdn-update-check.net", None, [0x0303]),
    })

    # -------------------------------------------------------------------------
    # FLOW 3: Direct-to-IP C2 + Exfiltration (без SNI -> 'i' в JA4, без ALPN -> '00')
    # -------------------------------------------------------------------------
    f3 = TCPFlowBuilder("192.168.10.25", "185.220.101.42", 52199, 8443, base_ts + 3.500)
    f3.handshake(rtt=0.070)
    exfil_exts = [
        ext_supported_groups([0x001D, 0x0017]),
        ext_ec_point_formats(),
        ext_signature_algorithms(c2_sigs),
        tls_ext(0xFF01, b"\x00"),
    ]
    exfil_ext_types = [0x000A, 0x000B, 0x000D, 0xFF01]
    f3.send_client(build_client_hello(c2_ciphers, exfil_exts, rng), dt=0.002)
    f3.send_server(build_server_hello(0xC02F, is_tls13=False, rng=rng), dt=0.070)
    f3.send_client(build_app_data(126, rng), dt=0.005)
    # Эксфильтрация: поток крупных пакетов наружу (PCR -> +0.92)
    for _ in range(12):
        f3.send_client(build_app_data(1380, rng), dt=0.012)
    f3.send_server(build_app_data(110, rng), dt=0.072)
    f3.close(dt=0.030)
    all_packets.extend(f3.packets)
    flow_meta.append({
        "uid": "CExf039zIp7x2K8wR3",
        "flow": f3,
        "version": "TLSv12",
        "cipher": "TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256",
        "curve": "x25519",
        "sni": "-",
        "alpn": "-",
        "ja4": compute_ja4(c2_ciphers, exfil_ext_types, c2_sigs, None, None, [0x0303]),
    })

    # -------------------------------------------------------------------------
    # FLOW 4: Скрытый DoH-туннель (TLS 1.3 к cloudflare-dns.com, ровные чанки ~320 B)
    # -------------------------------------------------------------------------
    f4 = TCPFlowBuilder("192.168.10.25", "104.16.248.249", 53310, 443, base_ts + 2.000)
    f4.handshake(rtt=0.018)
    doh_ciphers = [0x1301, 0x1302, 0x1303, 0xC02F, 0xC02B, 0xCCA9, 0xCCA8]
    doh_sigs = [0x0804, 0x0403, 0x0807, 0x0805, 0x0401]
    doh_exts = [
        ext_sni("cloudflare-dns.com"),
        ext_supported_groups([0x001D, 0x0017, 0x0018]),
        ext_ec_point_formats(),
        ext_alpn(["h2"]),
        ext_signature_algorithms(doh_sigs),
        ext_key_share_dummy(),
        ext_supported_versions_client([0x0304, 0x0303]),
    ]
    doh_ext_types = [0x0000, 0x000A, 0x000B, 0x0010, 0x000D, 0x0033, 0x002B]
    f4.send_client(build_client_hello(doh_ciphers, doh_exts, rng), dt=0.002)
    f4.send_server(build_server_hello(0x1301, is_tls13=True, rng=rng), dt=0.018)
    f4.send_server(build_app_data(980, rng), dt=0.001)
    f4.send_client(build_app_data(82, rng), dt=0.003)
    # 16 однородных туннелированных DNS-сообщений внутри HTTPS ("подозрительно ровный" трафик)
    for idx in range(16):
        q_len = 316 + (idx % 5) * 2
        r_len = 384 + (idx % 4) * 4
        f4.send_client(build_app_data(q_len, rng), dt=0.120)
        f4.send_server(build_app_data(r_len, rng), dt=0.019)
    f4.close(dt=0.040)
    all_packets.extend(f4.packets)
    flow_meta.append({
        "uid": "CDoHTn4kCf5p3W9mT4",
        "flow": f4,
        "version": "TLSv13",
        "cipher": "TLS_AES_128_GCM_SHA256",
        "curve": "x25519",
        "sni": "cloudflare-dns.com",
        "alpn": "h2",
        "ja4": compute_ja4(doh_ciphers, doh_ext_types, doh_sigs, "cloudflare-dns.com", "h2", [0x0304, 0x0303]),
    })

    write_pcap(pcap_path, all_packets)

    # Запись эталонных логов Zeek (conn.log и ssl.log с колонкой ja4)
    conn_lines = [
        "#separator \\x09",
        "#set_separator\t,",
        "#empty_field\t(empty)",
        "#unset_field\t-",
        "#path\tconn",
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tproto\tservice\tduration\torig_bytes\tresp_bytes\tconn_state\torig_pkts\tresp_pkts",
        "#types\ttime\tstring\taddr\tport\taddr\tport\tenum\tstring\tinterval\tcount\tcount\tstring\tcount\tcount",
    ]
    ssl_lines = [
        "#separator \\x09",
        "#set_separator\t,",
        "#empty_field\t(empty)",
        "#unset_field\t-",
        "#path\tssl",
        "#fields\tts\tuid\tid.orig_h\tid.orig_p\tid.resp_h\tid.resp_p\tversion\tcipher\tcurve\tserver_name\tresumed\tnext_protocol\testablished\tja4",
        "#types\ttime\tstring\taddr\tport\taddr\tport\tstring\tstring\tstring\tstring\tbool\tstring\tbool\tstring",
    ]

    for item in flow_meta:
        fl: TCPFlowBuilder = item["flow"]
        dur = fl.ts - fl.start_ts
        conn_lines.append(
            f"{fl.start_ts:.6f}\t{item['uid']}\t{fl.src_ip}\t{fl.src_port}\t{fl.dst_ip}\t{fl.dst_port}\t"
            f"tcp\tssl\t{dur:.6f}\t{fl.orig_bytes}\t{fl.resp_bytes}\tSF\t{fl.orig_pkts}\t{fl.resp_pkts}"
        )
        ssl_lines.append(
            f"{fl.start_ts:.6f}\t{item['uid']}\t{fl.src_ip}\t{fl.src_port}\t{fl.dst_ip}\t{fl.dst_port}\t"
            f"{item['version']}\t{item['cipher']}\t{item['curve']}\t{item['sni']}\tF\t{item['alpn']}\tT\t{item['ja4']}"
        )

    conn_lines.append("#close\t2026-12-25-18-00-00")
    ssl_lines.append("#close\t2026-12-25-18-00-00")

    (zeek_sample_dir / "conn.log").write_text("\n".join(conn_lines) + "\n", encoding="utf-8")
    (zeek_sample_dir / "ssl.log").write_text("\n".join(ssl_lines) + "\n", encoding="utf-8")

    print(f"[OK] Сгенерирован тестовый PCAP ({len(all_packets)} пакетов, 4 TLS-потока): {pcap_path}")
    for item in flow_meta:
        fl = item["flow"]
        print(f"  - {fl.src_ip}:{fl.src_port} -> {fl.dst_ip}:{fl.dst_port} | SNI={item['sni']:21s} | JA4={item['ja4']}")


if __name__ == "__main__":
    generate_all()
