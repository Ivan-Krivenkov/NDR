"""
Прямое извлечение цифровых отпечатков JA3 и JA4 из TLS Client Hello в .pcap файле.
Использует библиотеку dpkt (если установлена) либо встроенный легковесный парсер PCAP,
позволяя наглядно изучить алгоритм формирования JA4 из Дня 4.
"""

from __future__ import annotations

import hashlib
import socket
import struct
from pathlib import Path

GREASE_VALUES = {
    0x0A0A, 0x1A1A, 0x2A2A, 0x3A3A, 0x4A4A, 0x5A5A, 0x6A6A, 0x7A7A,
    0x8A8A, 0x9A9A, 0xAAAA, 0xBABA, 0xCACA, 0xDADA, 0xEAEA, 0xFAFA,
}


def iter_tcp_payloads(pcap_path: Path):
    """Итерируется по TCP-сегментам с данными (использует dpkt при наличии или нативный разбор)."""
    try:
        import dpkt  # type: ignore

        with pcap_path.open("rb") as f:
            for ts, buf in dpkt.pcap.Reader(f):
                eth = dpkt.ethernet.Ethernet(buf)
                if not isinstance(eth.data, dpkt.ip.IP):
                    continue
                ip = eth.data
                if not isinstance(ip.data, dpkt.tcp.TCP):
                    continue
                tcp = ip.data
                if tcp.data:
                    yield (
                        ts,
                        socket.inet_ntoa(ip.src),
                        tcp.sport,
                        socket.inet_ntoa(ip.dst),
                        tcp.dport,
                        bytes(tcp.data),
                    )
        return
    except ImportError:
        pass

    # Нативный fallback без внешних зависимостей
    with pcap_path.open("rb") as f:
        ghdr = f.read(24)
        if len(ghdr) < 24:
            return
        while True:
            phdr = f.read(16)
            if len(phdr) < 16:
                break
            sec, usec, incl_len, _ = struct.unpack("<IIII", phdr)
            frame = f.read(incl_len)
            if len(frame) < 54:
                continue
            eth_type = struct.unpack("!H", frame[12:14])[0]
            if eth_type != 0x0800:
                continue
            ihl = (frame[14] & 0x0F) * 4
            proto = frame[23]
            if proto != 6:
                continue
            src_ip = socket.inet_ntoa(frame[26:30])
            dst_ip = socket.inet_ntoa(frame[30:34])
            tcp_start = 14 + ihl
            src_port, dst_port = struct.unpack("!HH", frame[tcp_start : tcp_start + 4])
            data_offset = ((frame[tcp_start + 12] >> 4) & 0x0F) * 4
            payload = frame[tcp_start + data_offset :]
            if payload:
                yield (sec + usec / 1e6, src_ip, src_port, dst_ip, dst_port, payload)


def parse_client_hello_fingerprints(payload: bytes) -> dict | None:
    if len(payload) < 43 or payload[0] != 0x16 or payload[5] != 0x01:
        return None

    pos = 9  # пропускаем Record Header (5 B) + Handshake Type (1 B) + Length (3 B)
    legacy_version = struct.unpack("!H", payload[pos : pos + 2])[0]
    pos += 2 + 32  # Version + Random
    sid_len = payload[pos]
    pos += 1 + sid_len

    cs_len = struct.unpack("!H", payload[pos : pos + 2])[0]
    pos += 2
    ciphers = [
        struct.unpack("!H", payload[pos + i : pos + i + 2])[0]
        for i in range(0, cs_len, 2)
    ]
    pos += cs_len

    comp_len = payload[pos]
    pos += 1 + comp_len

    if pos + 2 > len(payload):
        return None
    ext_total_len = struct.unpack("!H", payload[pos : pos + 2])[0]
    pos += 2
    end_ext = min(pos + ext_total_len, len(payload))

    ext_types: list[int] = []
    sni: str | None = None
    alpn_first: str | None = None
    supported_versions: list[int] = []
    sig_algs: list[int] = []
    curves: list[int] = []
    ec_formats: list[int] = []

    while pos + 4 <= end_ext:
        etype, elen = struct.unpack("!HH", payload[pos : pos + 4])
        ebody = payload[pos + 4 : pos + 4 + elen]
        pos += 4 + elen
        ext_types.append(etype)

        if etype == 0x0000 and len(ebody) >= 5:  # SNI
            name_len = struct.unpack("!H", ebody[3:5])[0]
            sni = ebody[5 : 5 + name_len].decode("ascii", errors="ignore")
        elif etype == 0x0010 and len(ebody) >= 3:  # ALPN
            p_len = ebody[2]
            alpn_first = ebody[3 : 3 + p_len].decode("ascii", errors="ignore")
        elif etype == 0x002B and len(ebody) >= 3:  # supported_versions
            vlen = ebody[0]
            supported_versions = [
                struct.unpack("!H", ebody[1 + i : 3 + i])[0]
                for i in range(0, vlen, 2)
            ]
        elif etype == 0x000D and len(ebody) >= 2:  # signature_algorithms
            slen = struct.unpack("!H", ebody[0:2])[0]
            sig_algs = [
                struct.unpack("!H", ebody[2 + i : 4 + i])[0]
                for i in range(0, slen, 2)
            ]
        elif etype == 0x000A and len(ebody) >= 2:  # supported_groups
            glen = struct.unpack("!H", ebody[0:2])[0]
            curves = [
                struct.unpack("!H", ebody[2 + i : 4 + i])[0]
                for i in range(0, glen, 2)
            ]
        elif etype == 0x000B and len(ebody) >= 1:  # ec_point_formats
            ec_formats = list(ebody[1 : 1 + ebody[0]])

    # Расчёт JA3
    ja3_ciphers = "-".join(str(c) for c in ciphers if c not in GREASE_VALUES)
    ja3_exts = "-".join(str(e) for e in ext_types if e not in GREASE_VALUES)
    ja3_curves = "-".join(str(g) for g in curves if g not in GREASE_VALUES)
    ja3_ec = "-".join(str(f) for f in ec_formats)
    ja3_raw = f"{legacy_version},{ja3_ciphers},{ja3_exts},{ja3_curves},{ja3_ec}"
    ja3_md5 = hashlib.md5(ja3_raw.encode("ascii")).hexdigest()

    # Расчёт JA4
    clean_ciphers = [c for c in ciphers if c not in GREASE_VALUES]
    clean_exts = [e for e in ext_types if e not in GREASE_VALUES]
    clean_vers = [v for v in supported_versions if v not in GREASE_VALUES]
    max_ver = max(clean_vers) if clean_vers else legacy_version
    ver_str = {0x0304: "13", 0x0303: "12", 0x0302: "11", 0x0301: "10"}.get(max_ver, "12")
    sni_char = "d" if sni else "i"
    alpn_code = f"{alpn_first[0]}{alpn_first[-1]}" if alpn_first else "00"

    part_a = f"t{ver_str}{sni_char}{min(len(clean_ciphers), 99):02d}{min(len(clean_exts), 99):02d}{alpn_code}"
    part_b = hashlib.sha256(
        ",".join(sorted(f"{c:04x}" for c in clean_ciphers)).encode("ascii")
    ).hexdigest()[:12]

    sorted_ext_no_sni_alpn = ",".join(
        sorted(f"{e:04x}" for e in clean_exts if e not in (0x0000, 0x0010))
    )
    if sig_algs:
        sigs_hex = ",".join(f"{s:04x}" for s in sig_algs if s not in GREASE_VALUES)
        part_c_in = f"{sorted_ext_no_sni_alpn}_{sigs_hex}"
    else:
        part_c_in = sorted_ext_no_sni_alpn
    part_c = hashlib.sha256(part_c_in.encode("ascii")).hexdigest()[:12]

    return {
        "sni": sni or "(no SNI — direct IP)",
        "alpn": alpn_first or "(none)",
        "tls_version": f"TLS 1.{ver_str[1]}",
        "ja3": ja3_md5,
        "ja4": f"{part_a}_{part_b}_{part_c}",
    }


def main() -> None:
    pcap_path = Path(__file__).resolve().parent.parent / "data" / "pcap" / "sample_encrypted_traffic.pcap"
    print(f"Разбор TLS Client Hello из файла: {pcap_path}\n")
    for ts, sip, sport, dip, dport, payload in iter_tcp_payloads(pcap_path):
        res = parse_client_hello_fingerprints(payload)
        if res:
            print(
                f"Поток {sip}:{sport} -> {dip}:{dport}\n"
                f"  Версия : {res['tls_version']} | SNI: {res['sni']} | ALPN: {res['alpn']}\n"
                f"  JA3    : {res['ja3']}\n"
                f"  JA4    : {res['ja4']}\n"
            )


if __name__ == "__main__":
    main()
