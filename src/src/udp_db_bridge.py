import argparse
import json
import logging
import socket

from db_store import get_connection, init_db, insert_raw_frame

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description='UDP listener -> radar.db writer')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=5000)
    ap.add_argument('--db', default='radar.db')
    args = ap.parse_args()

    init_db(args.db)
    conn = get_connection(args.db)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    logger.info('UDP listener running on %s:%d', args.host, args.port)

    packets_received = 0
    try:
        while True:
            data, addr = sock.recvfrom(65535)
            try:
                packet = json.loads(data.decode('utf-8'))
                node_id = int(packet.get('sensor_id', 1))
                timestamp = packet.get('timestamp')
                frame_number = packet.get('frame_number') or packet.get('radar_frame_number')
                point_cloud = packet.get('point_cloud', [])

                if timestamp is None or frame_number is None:
                    raise ValueError('missing timestamp/frame_number')

                insert_raw_frame(conn, node_id, timestamp, frame_number, point_cloud)
                conn.commit()
                packets_received += 1
                if packets_received % 100 == 0:
                    logger.info('Received %d packets from %s', packets_received, addr)
            except Exception as e:
                logger.warning('Bad packet from %s: %s', addr, e)
    except KeyboardInterrupt:
        logger.info('Stopped. Total packets: %d', packets_received)
    finally:
        conn.close()
        sock.close()


if __name__ == '__main__':
    main()
