import cv2
import serial
import numpy as np
import time
import csv
import os
import argparse

# ---------------- Configuration ----------------

parser = argparse.ArgumentParser()

parser.add_argument("--port", default="COM5")
parser.add_argument("--baud", type=int, default=921600)
parser.add_argument("--camera", type=int, default=0)

args = parser.parse_args()

PORT = args.port
BAUD_RATE = args.baud

IMAGE_WIDTH = 96
IMAGE_HEIGHT = 96

CSV_FILE = "observations.csv"

total_tests = 0
correct_predictions = 0
inference_times = []

# ---------------- CSV setup ----------------

new_file = not os.path.exists(CSV_FILE)

csv_file = open(
    CSV_FILE,
    "a",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(csv_file)

if new_file:

    writer.writerow([
        "Scene",
        "Ground Truth",
        "Prediction",
        "Person Score",
        "No Person Score",
        "Inference Time (ms)",
        "LED Status",
        "Correct"
    ])

    csv_file.flush()

# ---------------- Serial connection ----------------

esp = None
camera = None

try:

    esp = serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=0.2,
        write_timeout=5
    )

    print("Connected to ESP32:", PORT)
    print("Waiting for ESP32 initialization...")
    print("Press the EN button if necessary.")

    # Wait for model initialization
    ready = False
    deadline = time.monotonic() + 30

    while time.monotonic() < deadline:

        line = esp.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if line:

            print(line)

            if line.startswith("ERROR,"):
                raise RuntimeError(line)

            if line == "READY":
                ready = True
                break

    if not ready:
        raise RuntimeError(
            "ESP32 did not send READY. "
            "Reset the board and try again."
        )

    # ---------------- Webcam setup ----------------

    camera = cv2.VideoCapture(
        args.camera,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nWebcam started successfully")

    print("\nKEYBOARD CONTROLS")
    print("P : Record scene with a real person")
    print("N : Record scene without a real person")
    print("Q : Quit and display accuracy")

    # ---------------- Receive ESP32 result ----------------

    def receive_result():

        deadline = time.monotonic() + 15

        while time.monotonic() < deadline:

            response = esp.readline().decode(
                "utf-8",
                errors="ignore"
            ).strip()

            if response.startswith("ERROR,"):
                raise RuntimeError(response)

            if response.startswith("RESULT,"):

                parts = response.split(",")

                if len(parts) == 5:

                    return (
                        float(parts[1]),
                        float(parts[2]),
                        int(parts[3]),
                        float(parts[4])
                    )

        raise TimeoutError(
            "No inference response from ESP32"
        )

    # ---------------- Main loop ----------------

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera frame capture failed")
            break

        # Convert frame to grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Resize to model input dimensions
        resized = cv2.resize(
            gray,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        resized = np.ascontiguousarray(
            resized,
            dtype=np.uint8
        )

        # Create serial packet:
        # 'F' followed by 9216 image bytes
        packet = b"F" + resized.tobytes()

        start_time = time.perf_counter()

        esp.write(packet)
        esp.flush()

        # Receive prediction from ESP32
        (
            person_score,
            no_person_score,
            detected,
            inference_ms
        ) = receive_result()

        total_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Use ESP32 decision directly
        if detected == 1:

            label = "Person"
            led_status = "ON"
            color = (0, 255, 0)

        else:

            label = "No person"
            led_status = "OFF"
            color = (0, 0, 255)

        # ---------------- Live display ----------------

        display = frame.copy()

        cv2.rectangle(
            display,
            (0, 0),
            (display.shape[1], 165),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            display,
            label,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2
        )

        cv2.putText(
            display,
            f"Person score: {person_score * 100:.2f}%",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"ESP32 LED: {led_status}",
            (15, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2
        )

        cv2.putText(
            display,
            f"Inference: {inference_ms:.2f} ms",
            (15, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        cv2.putText(
            display,
            f"Round trip: {total_ms:.2f} ms",
            (15, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        cv2.putText(
            display,
            "P: Person | N: No person | Q: Quit",
            (10, display.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Lab 9 - ESP32 Person Detection",
            display
        )

        # Display actual model input
        preview = cv2.resize(
            resized,
            (288, 288),
            interpolation=cv2.INTER_NEAREST
        )

        cv2.imshow(
            "96x96 Model Input",
            preview
        )

        print(
            f"{label} | "
            f"Score: {person_score:.4f} | "
            f"LED: {led_status} | "
            f"Inference: {inference_ms:.2f} ms"
        )

        key = cv2.waitKey(1) & 0xFF

        # ---------------- Record observations ----------------

        if key in (ord("p"), ord("n")):

            ground_truth = (
                1 if key == ord("p") else 0
            )

            total_tests += 1

            correct = int(
                detected == ground_truth
            )

            correct_predictions += correct

            inference_times.append(inference_ms)

            ground_truth_label = (
                "Person" if ground_truth == 1
                else "No person"
            )

            writer.writerow([
                total_tests,
                ground_truth_label,
                label,
                round(person_score, 4),
                round(no_person_score, 4),
                round(inference_ms, 2),
                led_status,
                "Yes" if correct else "No"
            ])

            csv_file.flush()

            accuracy = (
                correct_predictions / total_tests
            ) * 100

            print("\nOBSERVATION RECORDED")
            print("Scene:", total_tests)
            print("Actual:", ground_truth_label)
            print("Predicted:", label)
            print("Correct:", bool(correct))
            print(f"Accuracy: {accuracy:.2f}%\n")

        elif key == ord("q"):
            break

except KeyboardInterrupt:

    print("\nProgram stopped by user")

except Exception as error:

    print("\nERROR:", error)

finally:

    if camera is not None:
        camera.release()

    if esp is not None and esp.is_open:
        esp.close()

    csv_file.close()

    cv2.destroyAllWindows()

    # ---------------- Final evaluation ----------------

    print("\n========== LAB 9 RESULTS ==========")

    print("Total test scenes:", total_tests)
    print("Correct predictions:", correct_predictions)

    if total_tests > 0:

        accuracy = (
            correct_predictions / total_tests
        ) * 100

        print(f"Accuracy: {accuracy:.2f}%")

        print(
            "Average inference time:",
            round(np.mean(inference_times), 2),
            "ms"
        )

        print(
            "Minimum inference time:",
            round(min(inference_times), 2),
            "ms"
        )

        print(
            "Maximum inference time:",
            round(max(inference_times), 2),
            "ms"
        )

    else:

        print("No test observations recorded")

    print("Results saved to:", CSV_FILE)
    print("===================================")