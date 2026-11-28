import csv
import os
from datetime import datetime

from scapy.all import sniff, IP, IPv6, TCP, UDP

from src.live.flow_builder import Flow, get_flow_key
from src.live.predictor import NIDSPredictor


# ============================================================
# CONFIGURATION
# ============================================================

INTERFACE = r"\Device\NPF_{227451D9-9718-4DD5-B69C-9ECA99233158}"

PREDICT_AFTER_PACKETS = 5

SERVER_PORTS = {53, 80, 443, 853, 5228, 8080, 8443}
PREDICT_EVERY_PACKETS = 5

# One CSV row is written per flow, when the flow ends.
# A flow ends after this many seconds without packets,
# or when the capture stops.
FLOW_IDLE_TIMEOUT = 60
EXPIRY_CHECK_EVERY_PACKETS = 200

LOG_FILE = "logs/nids_predictions.csv"

# IMPORTANT:
# This module processes actual packets captured from the
# configured network interface.
TRAFFIC_SOURCE = "LIVE"


# ============================================================
# GLOBAL STATE
# ============================================================

flows = {}

predictor = NIDSPredictor()

total_predictions = 0
benign_predictions = 0
attack_predictions = 0
highest_attack_probability = 0.0

flows_seen = 0
flows_logged = 0
packets_seen = 0


# ============================================================
# CSV LOGGING
# ============================================================

def log_prediction(flow, result):

    log_directory = os.path.dirname(LOG_FILE)

    if log_directory:
        os.makedirs(
            log_directory,
            exist_ok=True,
        )

    file_exists = os.path.exists(LOG_FILE)

    with open(
        LOG_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        if not file_exists:

            writer.writerow([
                "timestamp",
                "src_ip",
                "src_port",
                "dst_ip",
                "dst_port",
                "protocol",
                "packets",
                "bytes",
                "prediction",
                "label",
                "attack_probability",
                "source",
            ])

        writer.writerow([
            datetime.fromtimestamp(
                flow.end_time or datetime.now().timestamp()
            ).strftime("%Y-%m-%d %H:%M:%S"),
            flow.src_ip,
            flow.src_port,
            flow.dst_ip,
            flow.dst_port,
            flow.protocol,
            flow.total_packets,
            flow.total_bytes,
            result["prediction"],
            result["label"],
            result["attack_probability"],
            TRAFFIC_SOURCE,
        ])


# ============================================================
# IP LAYER
# ============================================================

def get_ip_layer(packet):

    if IP in packet:
        return packet[IP]

    if IPv6 in packet:
        return packet[IPv6]

    return None


# ============================================================
# TRANSPORT INFORMATION
# ============================================================

def get_transport_info(packet):

    if TCP in packet:

        return (
            int(packet[TCP].sport),
            int(packet[TCP].dport),
            6,
        )

    if UDP in packet:

        return (
            int(packet[UDP].sport),
            int(packet[UDP].dport),
            17,
        )

    return None


# ============================================================
# TCP FLAGS
# ============================================================

def get_tcp_flags(packet):

    if TCP not in packet:
        return 0

    return int(packet[TCP].flags)


# ============================================================
# TCP WINDOW
# ============================================================

def get_tcp_window(packet):

    if TCP not in packet:
        return 0

    try:
        return int(packet[TCP].window)

    except Exception:
        return 0


# ============================================================
# HEADER LENGTH
# ============================================================

def get_header_length(packet):

    if TCP in packet:

        if IP in packet:

            ip_header_length = int(
                packet[IP].ihl or 5
            ) * 4

        elif IPv6 in packet:

            ip_header_length = 40

        else:

            ip_header_length = 0

        tcp_header_length = int(
            packet[TCP].dataofs or 5
        ) * 4

        return (
            ip_header_length
            + tcp_header_length
        )

    if UDP in packet:

        if IP in packet:

            ip_header_length = int(
                packet[IP].ihl or 5
            ) * 4

        elif IPv6 in packet:

            ip_header_length = 40

        else:

            ip_header_length = 0

        return (
            ip_header_length
            + 8
        )

    return 0


# ============================================================
# PREDICTION
# ============================================================

def predict_flow(flow):

    global total_predictions
    global benign_predictions
    global attack_predictions
    global highest_attack_probability

    features = flow.to_features()

    result = predictor.predict(features)

    total_predictions += 1

    if result["label"] == "BENIGN":

        benign_predictions += 1

    else:

        attack_predictions += 1

    probability = float(
        result["attack_probability"]
    )

    if probability > highest_attack_probability:

        highest_attack_probability = probability

    print()
    print("=" * 60)

    if result["label"] == "BENIGN":

        print("NIDS RESULT - BENIGN")

    else:

        print("NIDS RESULT - ATTACK")

    print("=" * 60)

    print(
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    print()

    print(
        f"{flow.src_ip}:{flow.src_port}"
        f" -> "
        f"{flow.dst_ip}:{flow.dst_port}"
    )

    print(
        f"Protocol: {flow.protocol}"
    )

    print(
        f"Packets: {flow.total_packets}"
    )

    print(
        f"Bytes: {flow.total_bytes}"
    )

    print(
        f"Prediction: {result['label']}"
    )

    print(
        f"Attack probability: "
        f"{probability:.2%}"
    )

    print(
        f"Traffic source: {TRAFFIC_SOURCE}"
    )

    print("=" * 60)


# ============================================================
# FLOW FINALISATION (one CSV row per flow)
# ============================================================

def finalize_flow(flow):

    global flows_logged

    if flow.total_packets < PREDICT_AFTER_PACKETS:
        return

    result = predictor.predict(flow.to_features())

    log_prediction(flow, result)

    flows_logged += 1


def expire_idle_flows(now):

    expired = [
        key
        for key, flow in flows.items()
        if flow.end_time is not None
        and now - flow.end_time > FLOW_IDLE_TIMEOUT
    ]

    for key in expired:

        finalize_flow(flows.pop(key))


def flush_all_flows():

    for key in sorted(flows, key=lambda k: flows[k].end_time or 0):

        finalize_flow(flows.pop(key))


# ============================================================
# PACKET PROCESSING
# ============================================================

def first_packet_is_from_server(src_port, dst_port):
    """CICIDS forward direction = client. If the first packet we see
    comes from a well-known service port to a high port, it is the
    server talking, so the flow must be oriented the other way."""
    if dst_port < 1024:
        return False
    return src_port < 1024 or src_port in SERVER_PORTS


def process_packet(packet):

    global flows_seen
    global packets_seen

    try:

        ip_layer = get_ip_layer(packet)

        if ip_layer is None:
            return

        transport = get_transport_info(packet)

        if transport is None:
            return

        src_port, dst_port, protocol = transport

        src_ip = ip_layer.src
        dst_ip = ip_layer.dst

        timestamp = float(packet.time)

        length = len(packet)

        tcp_flags = get_tcp_flags(packet)

        tcp_window = get_tcp_window(packet)

        header_length = get_header_length(packet)

        forward_key, backward_key = get_flow_key(
            src_ip,
            src_port,
            dst_ip,
            dst_port,
            protocol,
        )

        if forward_key in flows:

            flow = flows[forward_key]

            direction = "forward"

        elif backward_key in flows:

            flow = flows[backward_key]

            direction = "backward"

        else:

            if first_packet_is_from_server(src_port, dst_port):
                flow = Flow(
                    dst_ip,
                    dst_port,
                    src_ip,
                    src_port,
                    protocol,
                )
                flows[backward_key] = flow
                direction = "backward"
            else:
                flow = Flow(
                    src_ip,
                    src_port,
                    dst_ip,
                    dst_port,
                    protocol,
                )
                flows[forward_key] = flow
                direction = "forward"

            flows_seen += 1

        flow.add_packet(
            timestamp=timestamp,
            length=length,
            direction=direction,
            tcp_flags=tcp_flags,
            header_length=header_length,
            tcp_window=tcp_window,
        )

        packets_seen += 1

        if packets_seen % EXPIRY_CHECK_EVERY_PACKETS == 0:

            expire_idle_flows(timestamp)

        packet_count = flow.total_packets

        if packet_count >= PREDICT_AFTER_PACKETS:

            packets_after_start = (
                packet_count
                - PREDICT_AFTER_PACKETS
            )

            if (
                packets_after_start
                % PREDICT_EVERY_PACKETS
                == 0
            ):

                predict_flow(flow)

    except Exception as e:

        print(
            "[Packet processing error]",
            str(e),
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_summary():

    print()
    print("=" * 60)
    print("NIDS CAPTURE SUMMARY")
    print("=" * 60)

    print(
        f"Flows observed        : {flows_seen}"
    )

    print(
        f"Flows logged to CSV   : {flows_logged}"
    )

    print(
        f"Total predictions     : {total_predictions}"
    )

    print(
        f"BENIGN predictions    : {benign_predictions}"
    )

    print(
        f"ATTACK predictions    : {attack_predictions}"
    )

    print(
        f"Highest attack probability: "
        f"{highest_attack_probability:.2%}"
    )

    print()

    print(
        f"Traffic source        : {TRAFFIC_SOURCE}"
    )

    if os.path.exists(LOG_FILE):

        print(
            f"Predictions saved to  : {LOG_FILE}"
        )

    else:

        print(
            "Predictions saved to  : None"
        )

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("NIDS - LIVE NETWORK INTRUSION DETECTION")
    print("=" * 60)

    print()

    print("Traffic source:")
    print(TRAFFIC_SOURCE)

    print()

    print("Interface:")
    print(INTERFACE)

    print()

    print("Packet limit:")
    print("CONTINUOUS")

    print()

    print(
        "Prediction starts after:",
        PREDICT_AFTER_PACKETS,
        "packets",
    )

    print(
        "Prediction interval:",
        PREDICT_EVERY_PACKETS,
        "packets",
    )

    print()

    print("CSV log:")
    print(LOG_FILE)

    print()

    print("Starting continuous live capture...")
    print("Press Ctrl+C to stop.")
    print()

    try:

        sniff(
            iface=INTERFACE,
            prn=process_packet,
            store=False,
        )

    except KeyboardInterrupt:

        print()
        print("Capture stopped by user.")

    except Exception as e:

        print()
        print(
            "[Capture error]",
            str(e),
        )

    flush_all_flows()

    print()
    print("=" * 60)
    print("NIDS CAPTURE STOPPED")
    print("=" * 60)

    print_summary()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()