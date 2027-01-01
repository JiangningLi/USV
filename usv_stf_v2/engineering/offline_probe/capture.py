"""Capture one simulated camera. Preserve acquisition stamps outside the MP4."""

import os
import socket
import subprocess
import sys
import time
import zlib
from pathlib import Path


def main(name: str) -> None:
    if (
        name not in ("observer", "chase", "global")
        or [s for _, s in socket.if_nameindex()] != ["lo"]
        or os.getenv("ROS_MASTER_URI") != "http://127.0.0.1:31943"
    ):
        raise SystemExit("Camera recorder requires the private namespace of run.sh")
    import rospy
    from sensor_msgs.msg import Image

    rospy.init_node("tank_camera", anonymous=True, disable_signals=True)
    ff = os.environ["OFFLINE_FFMPEG"]
    with open(name + ".frames", "x") as output:
        proc = subprocess.Popen(
            [
                ff,
                "-loglevel",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-s",
                "1280x720",
                "-pix_fmt",
                "rgb24",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-pix_fmt",
                "yuv420p",
                name + ".mp4",
            ],
            stdin=subprocess.PIPE,
        )
        errors = []

        def receive(msg: Image) -> None:
            if (
                msg.encoding != "rgb8"
                or msg.width != 1280
                or msg.step != 1280 * 3
                or msg.height != 720
                or len(msg.data) != 1280 * 720 * 3
            ):
                errors.append("unexpected image layout")
                return
            try:
                proc.stdin.write(msg.data)
            except OSError as exc:
                errors.append(str(exc))
                return
            print(
                msg.header.seq,
                msg.header.stamp.to_nsec(),
                zlib.crc32(msg.data),
                file=output,
                flush=True,
            )

        sub = rospy.Subscriber(
            "/" + name + "/image_raw",
            Image,
            receive,
            queue_size=8,
            buff_size=16 * 1024 * 1024,
        )
        Path(name + ".ready").touch()
        start = time.monotonic()
        try:
            while (
                not rospy.is_shutdown()
                and not Path("capture.done").exists()
                and time.monotonic() - start < 90
            ):
                time.sleep(0.1)
        finally:
            sub.unregister()
            proc.stdin.close()
            if proc.wait(timeout=5) or errors:
                raise RuntimeError(f"Encoding failed for {name} {errors[:1]}")
            Path(name + ".closed").touch()


if __name__ == "__main__":
    main(sys.argv[1])
