import json
import ssl
import time
import paho.mqtt.client as mqtt

ENDPOINT = "a2p2tbg0tt0naq-ats.iot.us-east-2.amazonaws.com"
TOPIC = "radar/frames"

CA = "certs/AmazonRootCA1.pem"
CERT = "certs/ec2-cert.pem.crt"
KEY = "certs/ec2-private.pem.key"

client = mqtt.Client(client_id="test-publisher")
client.tls_set(ca_certs=CA, certfile=CERT, keyfile=KEY, tls_version=ssl.PROTOCOL_TLSv1_2)

print("Connecting...")
client.connect(ENDPOINT, 8883, keepalive=60)
client.loop_start()

frame = 0
serials = ["aws-test-1", "aws-test-2", "aws-test-3"]

while True:
    base_ts = time.time()

    for idx, serial_no in enumerate(serials):
        payload = {
            "timestamp": base_ts,
            "serial_no": serial_no,
            "radar_frame_number": frame,
            "point_cloud": [
                [1.0 + idx, 2.0, 3.0],
                [4.0 + idx, 5.0, 6.0]
            ]
        }

        result = client.publish(TOPIC, json.dumps(payload), qos=1)
        print(f"Published frame {frame} from {serial_no} rc={result.rc}")

    frame += 1
    time.sleep(0.5)
