from scapy.all import IP, TCP

from src.live import nids


def send(src, sport, dst, dport):
    nids.process_packet(IP(src=src, dst=dst) / TCP(sport=sport, dport=dport))


def test_server_first_flow_is_flipped_to_client_forward():
    nids.flows.clear()
    send("23.1.1.1", 443, "192.168.1.5", 50000)
    send("192.168.1.5", 50000, "23.1.1.1", 443)
    assert len(nids.flows) == 1
    flow = next(iter(nids.flows.values()))
    assert flow.src_ip == "192.168.1.5"
    assert flow.dst_port == 443
    assert len(flow.forward_packets) == 1
    assert len(flow.backward_packets) == 1


def test_client_first_flow_is_unchanged():
    nids.flows.clear()
    send("192.168.1.5", 50001, "23.1.1.1", 443)
    send("23.1.1.1", 443, "192.168.1.5", 50001)
    flow = next(iter(nids.flows.values()))
    assert flow.src_ip == "192.168.1.5"
    assert len(flow.forward_packets) == 1
