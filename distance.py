import depthai as dai
import cv2
import time
import math

# ── Coordinate Transform ────────────────────────────────────────────────────
# Camera frame (DepthAI spatial detection, RDF convention):
#   X_c = Right (+), Left (-)
#   Y_c = Down (+),  Up (-)
#   Z_c = Depth/Forward (+)
#
# With camera tilted down by pitch angle θ from horizontal, convert to
# 3D Cartesian (origin at camera, axes aligned to gravity):
#   X_3d = X_c                               (lateral, unchanged)       (R Y)
#   Y_3d = Z_c * sin(θ) + Y_c * cos(θ)       (vertical drop, + = down)  (R Z)
#   Z_3d = Z_c * cos(θ) - Y_c * sin(θ)       (horizontal forward)       (R X)
# ─────────────────────────────────────────────────────────────────────────────

def accel_to_pitch(ax, ay, az):
    """Compute pitch (tilt down from horizontal) from raw accelerometer, in radians.

    DepthAI v3 RDF accelerometer axes: X=Right, Y=Down, Z=Forward.
    When horizontal, gravity reads (0, +g, 0).
    When tilted down by θ, gravity shifts from Y toward Z:
      ay = g·cos(θ),  az = g·sin(θ)

    Positive pitch = camera tilted downward.
    """
    return math.atan2(az, math.sqrt(ax * ax + ay * ay))


def cam_to_3d(x_c, y_c, z_c, pitch_rad):
    """Convert camera-frame coordinates to 3D Cartesian (gravity-aligned).

    Returns (x_3d, y_3d, z_3d) in mm where:
      x_3d = lateral       (right +)
      y_3d = vertical drop (down +)
      z_3d = horizontal forward (forward +)
    """
    sp = math.sin(pitch_rad)
    cp = math.cos(pitch_rad)
    x_3d = x_c
    y_3d = z_c * sp + y_c * cp
    z_3d = z_c * cp - y_c * sp

    return x_3d, y_3d, z_3d


with dai.Pipeline() as pipeline:
    # 1. Camera Nodes (v3 syntax)
    cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    monoLeft = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    monoRight = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    # 2. Stereo Depth Node
    stereo = pipeline.create(dai.node.StereoDepth)

    
    monoLeft.requestOutput((640, 400)).link(stereo.left)
    monoRight.requestOutput((640, 400)).link(stereo.right)

    # 3. Spatial Detection Network Node (v3 syntax)
    modelDesc = dai.NNModelDescription("yolov6-nano")
    det = pipeline.create(dai.node.SpatialDetectionNetwork).build(cam, stereo, modelDesc)
    det.setConfidenceThreshold(0.5)

    # 4. IMU Node — BMI270 supports raw accel/gyro only
    imu = pipeline.create(dai.node.IMU)
    imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, 100)
    imu.setBatchReportThreshold(1)
    imu.setMaxBatchReports(10)

    # 5. Queues
    q_vid = cam.requestOutput((1920, 1080)).createOutputQueue(maxSize=4, blocking=False)
    q_det = det.out.createOutputQueue(maxSize=4, blocking=False)
    q_imu = imu.out.createOutputQueue(maxSize=50, blocking=False)

    labelMap = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
    "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    pipeline.start()

    # Live pitch from IMU (smoothed with exponential moving average)
    pitch_rad = 0.0
    pitch_deg = 0.0
    ALPHA = 0.1  # smoothing factor (0–1, lower = smoother, more lag)

    # 6. Processing Loop
    while pipeline.isRunning():
        frame = q_vid.get().getCvFrame()
        raw_frame = frame.copy()

        # ── Update pitch from raw accelerometer (non-blocking) ──────────
        imu_data = q_imu.tryGet()
        if imu_data is not None:
            for packet in imu_data.packets:
                acc = packet.acceleroMeter
                raw_pitch = accel_to_pitch(acc.x, acc.y, acc.z)
                # Exponential moving average to smooth accelerometer noise
                pitch_rad = ALPHA * raw_pitch + (1 - ALPHA) * pitch_rad
                pitch_deg = math.degrees(pitch_rad)

        detections = q_det.get().detections

        for d in detections:
            x1, y1 = int(d.xmin * frame.shape[1]), int(d.ymin * frame.shape[0])
            x2, y2 = int(d.xmax * frame.shape[1]), int(d.ymax * frame.shape[0])

            # Raw camera-frame coordinates (mm)
            xc = d.spatialCoordinates.x
            yc = d.spatialCoordinates.y
            zc = d.spatialCoordinates.z

            # Convert to 3D Cartesian (gravity-aligned, origin at camera)
            x3d, y3d, z3d = cam_to_3d(xc, yc, zc, pitch_rad)

            label_str = labelMap[d.label] if d.label < len(labelMap) else str(d.label)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label_str} {d.confidence:.2f}",
                        (x1, y1 - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f"3D X:{int(x3d)} Y:{int(y3d)} Z:{int(z3d)}mm",
                        (x1, y1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, f"Pitch:{pitch_deg:.1f}deg",
                        (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Show live pitch in corner
        cv2.putText(frame, f"Camera Pitch: {pitch_deg:.1f} deg",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        cv2.imshow("Detection Feed", frame)
        key = cv2.waitKey(1)
        if key == ord('q'):
            break
        elif key == ord('s'):
            ts = int(time.time())
            cv2.imwrite(f"raw_{ts}.jpg", raw_frame)
            cv2.imwrite(f"bbox_{ts}.jpg", frame)

cv2.destroyAllWindows()
