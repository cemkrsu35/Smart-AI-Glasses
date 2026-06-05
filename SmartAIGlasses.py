import cv2
import numpy as np
import threading
import speech_recognition as sr
import time
from collections import defaultdict, deque
from ultralytics import YOLO
import queue
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import wave
import struct
import math
from openal import oalOpen, oalGetListener, oalQuit
import warnings
import os
import pygame
import edge_tts
import asyncio

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")


STATE_EXPLORE = 0
STATE_NAVIGATING = 1

current_state = STATE_EXPLORE
target_shop_name = ""
sot_tracker = None


def create_mono_beep_file(filename, frequency, duration=0.1, wave_type="sine"):
    sample_rate = 44100
    n_samples = int(duration * sample_rate)

    wave_file = wave.open(filename, "w")
    wave_file.setnchannels(1)
    wave_file.setsampwidth(2)
    wave_file.setframerate(sample_rate)

    for i in range(n_samples):
        value = int(32767.0 * math.sin(frequency * math.pi * 2 * i / sample_rate))
        data = struct.pack("<h", value)
        wave_file.writeframesraw(data)
    wave_file.close()


create_mono_beep_file("beep_ground.wav", 400)
create_mono_beep_file("beep_body.wav", 1200)
create_mono_beep_file("beep_vehicle.wav", 2500)

create_mono_beep_file("beep_nav.wav", 880)

listener = oalGetListener()
listener.set_position([0.0, 0.0, 0.0])

source_ground = oalOpen("beep_ground.wav")
source_body = oalOpen("beep_body.wav")
source_vehicle = oalOpen("beep_vehicle.wav")
source_nav = oalOpen("beep_nav.wav")


print("Loading Moondream2")
md_model_id = "vikhyatk/moondream2"
device = "cuda" if torch.cuda.is_available() else "cpu"
md_model = AutoModelForCausalLM.from_pretrained(md_model_id, trust_remote_code=True).to(
    device
)
md_tokenizer = AutoTokenizer.from_pretrained(md_model_id)
print(f"Model loaded on {device}")


def get_iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)


is_processing = False
voice_command_received = None
ui_status = "IDLE - Listening for 'Hey Siri'..."
waiting_for_debug_close = False
stop_tts_flag = False

current_debug_img = None
debug_queue = deque()
tts_queue = queue.Queue()


current_beep_delay = -1.0
current_target_x = -1.0
current_proximity_ratio = 0.0
current_hazard_type = None
screen_w = 640


def beeper_worker():
    global current_beep_delay, current_target_x, current_proximity_ratio, current_hazard_type, screen_w, is_processing
    last_beep_time = time.time()

    while True:
        delay = current_beep_delay

        if delay > 0 and not is_processing and current_hazard_type:
            current_time = time.time()

            if current_time - last_beep_time >= delay:
                target_x = current_target_x
                ratio = current_proximity_ratio

                if current_hazard_type == "ground":
                    active_source = source_ground
                elif current_hazard_type == "vehicle":
                    active_source = source_vehicle
                elif current_hazard_type == "nav":
                    active_source = source_nav
                else:
                    active_source = source_body

                if target_x != -1:
                    x_3d = ((target_x / screen_w) * 10.0) - 5.0
                    y_3d = 0.0
                    z_3d = -10.0 + (ratio * 9.0)

                    active_source.set_position([x_3d, y_3d, z_3d])
                    active_source.play()

                last_beep_time = time.time()
        time.sleep(0.01)


threading.Thread(target=beeper_worker, daemon=True).start()


pygame.mixer.init()


async def generate_neural_audio(text, output_file):
    voice = "en-GB-LibbyNeural"
    communicate = edge_tts.Communicate(text, voice, rate="+25%")
    await communicate.save(output_file)


def tts_worker():
    global is_processing, ui_status, waiting_for_debug_close, stop_tts_flag

    while True:
        job = tts_queue.get()
        text = job.get("text")
        unlock = job.get("unlock", False)

        stop_tts_flag = False

        try:
            audio_file = "temp_speech.mp3"

            asyncio.run(generate_neural_audio(text, audio_file))

            pygame.mixer.music.load(audio_file)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                if stop_tts_flag:
                    pygame.mixer.music.stop()
                    break
                time.sleep(0.05)

            pygame.mixer.music.unload()

        except Exception as e:
            print("Neural TTS Error:", e)

        if unlock:
            waiting_for_debug_close = True
            ui_status = "WAITING - Reviewing images..."

        tts_queue.task_done()


threading.Thread(target=tts_worker, daemon=True).start()


def listen_microphone():
    global voice_command_received, is_processing, ui_status, target_shop_name, stop_tts_flag
    global current_state, sot_tracker, edge_touch_counter

    r = sr.Recognizer()

    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source)
        while True:
            try:
                audio = r.listen(source, phrase_time_limit=2)
                wake_word = r.recognize_google(audio, language="en-GB").lower()

                if "siri" in wake_word or "assistant" in wake_word:
                    is_processing = True

                    with tts_queue.mutex:
                        tts_queue.queue.clear()

                    stop_tts_flag = True

                    if current_state == STATE_NAVIGATING:
                        print(
                            "ACİL ÇIKIŞ: Navigasyon iptal edildi, Keşif moduna dönülüyor."
                        )
                        current_state = STATE_EXPLORE
                        sot_tracker = None
                        edge_touch_counter = 0
                        target_shop_name = ""

                    ui_status = "LISTENING..."
                    tts_queue.put({"text": "Listening", "unlock": False})

                    try:
                        audio_cmd = r.listen(source, timeout=4, phrase_time_limit=4)
                        command = r.recognize_google(
                            audio_cmd, language="en-GB"
                        ).lower()

                        if "go to" in command or "find" in command:
                            target = (
                                command.replace("go to", "").replace("find", "").strip()
                            )
                            target_shop_name = target
                            ui_status = f"SEARCHING FOR {target.upper()}"
                            voice_command_received = "search"
                        elif (
                            "shops" in command
                            or "tell me" in command
                            or "signs" in command
                        ):
                            ui_status = "COMMAND RECEIVED"
                            voice_command_received = "explore"
                        else:
                            ui_status = "UNKNOWN COMMAND"
                            tts_queue.put(
                                {"text": "I don't understand", "unlock": True}
                            )

                    except (sr.WaitTimeoutError, sr.UnknownValueError):
                        ui_status = "TIMEOUT"
                        tts_queue.put({"text": "I didn't catch that", "unlock": True})
            except:
                pass


threading.Thread(target=listen_microphone, daemon=True).start()


def run_moondream_analysis(cropped_images):
    global ui_status, debug_queue, current_debug_img
    ui_status = "ANALYZING - Moondream is thinking..."
    results = []
    debug_queue.clear()

    for i, cv_img in enumerate(cropped_images):
        try:
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            enc_image = md_model.encode_image(pil_img)
            prompt = "What kind of shop or place is this? Answer in maximum 3 words. Dont give direction, just the name of the shop or place. If you are not sure, say 'unclear'."
            answer = md_model.answer_question(enc_image, prompt, md_tokenizer).strip()
            results.append(answer)
        except Exception as e:
            pass

    if len(debug_queue) > 0:
        current_debug_img = debug_queue.popleft()

    if results:
        unique_shops = list(set(results))
        unique_shops = list(filter(lambda x: x.lower() != "unclear", unique_shops))
        if len(unique_shops) > 0:
            final_text = "I see " + ", and ".join(unique_shops)
        else:
            final_text = "I couldn't identify the signs clearly."
    else:
        final_text = "I couldn't identify the signs clearly."

    ui_status = "ANALYSIS COMPLETE"
    tts_queue.put({"text": final_text, "unlock": True})


def run_moondream_target_search(cropped_images, bboxes, target_name, init_frame):
    global ui_status, current_state, sot_tracker, is_processing
    target_found = False

    for i, cv_img in enumerate(cropped_images):
        try:
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_img)
            enc_image = md_model.encode_image(pil_img)

            prompt = f"Is this a {target_name}? Answer strictly 'yes' or 'no'."
            answer = (
                md_model.answer_question(enc_image, prompt, md_tokenizer)
                .strip()
                .lower()
            )

            if "yes" in answer:
                x1, y1, x2, y2 = bboxes[i]
                w, h = x2 - x1, y2 - y1

                sot_tracker = cv2.TrackerCSRT_create()
                sot_tracker.init(init_frame, (x1, y1, w, h))

                target_found = True
                current_state = STATE_NAVIGATING
                ui_status = f"LOCKED ON: {target_name.upper()}"
                tts_queue.put(
                    {"text": f"Target locked. Follow the guide sound.", "unlock": False}
                )
                break
        except Exception as e:
            print(f"Search Error: {e}")

    if not target_found:
        ui_status = "TARGET NOT FOUND"
        tts_queue.put(
            {"text": f"I couldn't find {target_name} in view.", "unlock": True}
        )
        current_state = STATE_EXPLORE

    is_processing = False


model = YOLO("../YOLO_Model/bestv6.pt")
cap = cv2.VideoCapture("test2.mp4")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
screen_w = width

score_history = defaultdict(lambda: deque(maxlen=10))
box_history = defaultdict(lambda: deque(maxlen=5))
confirmed_objects = set()
latest_info = {}
disappearance_counter = defaultdict(int)
edge_touch_counter = 0

raw_frame = None
prev_frame_time = 0

print(
    "System Started. Test commands: 'Hey Siri' -> 'Tell me the shops' OR 'Go to [Shop]'."
)

while cap.isOpened():
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time > 0 else 0
    prev_frame_time = new_frame_time
    fps_text = f"FPS: {int(fps)}"

    if not is_processing:
        ret, frame_read = cap.read()
        if not ret:
            break
        raw_frame = frame_read.copy()

    frame = raw_frame.copy()

    if voice_command_received:
        cmd_type = voice_command_received
        voice_command_received = None

        images_to_analyze = []
        bboxes_to_analyze = []

        for trk_id in list(confirmed_objects):
            if trk_id in latest_info:
                cls_id = latest_info[trk_id]["cls"]
                class_name = model.names[cls_id]
                readable_items = [
                    "object--sign",
                    "object--traffic-sign--information-parking",
                    "object--bus-stop",
                ]

                if class_name in readable_items:
                    x1, y1, x2, y2 = latest_info[trk_id]["box"]
                    cropped = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
                    if cropped.shape[0] > 20 and cropped.shape[1] > 20:
                        images_to_analyze.append(cropped)
                        bboxes_to_analyze.append((x1, y1, x2, y2))

        if len(images_to_analyze) > 0:
            if cmd_type == "explore":
                tts_queue.put(
                    {"text": "Analyzing the signs, please hold still.", "unlock": False}
                )
                threading.Thread(
                    target=run_moondream_analysis,
                    args=(images_to_analyze,),
                    daemon=True,
                ).start()
            elif cmd_type == "search":
                tts_queue.put(
                    {
                        "text": f"Scanning for {target_shop_name}, please wait.",
                        "unlock": False,
                    }
                )
                threading.Thread(
                    target=run_moondream_target_search,
                    args=(
                        images_to_analyze,
                        bboxes_to_analyze,
                        target_shop_name,
                        raw_frame.copy(),
                    ),
                    daemon=True,
                ).start()
        else:
            ui_status = "NO SIGNS FOUND"
            tts_queue.put({"text": "There are no signs in view.", "unlock": True})
            is_processing = False

    if not is_processing and current_state == STATE_EXPLORE:
        results = model.track(
            frame,
            persist=True,
            conf=0.15,
            verbose=False,
            device=device,
            imgsz=1024,
            tracker="bytetrack.yaml",
        )
        active_ids = set()

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()

            for box, trk_id, cls_id, conf in zip(
                boxes, track_ids, class_ids, confidences
            ):
                active_ids.add(trk_id)
                latest_info[trk_id] = {"box": box, "cls": cls_id, "conf": conf}
                disappearance_counter[trk_id] = 0
                score_history[trk_id].append(conf)
                avg_score = sum(score_history[trk_id]) / len(score_history[trk_id])

                if conf >= 0.50:
                    confirmed_objects.add(trk_id)
                if avg_score < 0.30 and trk_id in confirmed_objects:
                    confirmed_objects.remove(trk_id)

        ghosts_to_remove = set()
        vip_list = list(confirmed_objects)
        for i in range(len(vip_list)):
            for j in range(i + 1, len(vip_list)):
                id1, id2 = vip_list[i], vip_list[j]
                if get_iou(latest_info[id1]["box"], latest_info[id2]["box"]) > 0.50:
                    if id1 in active_ids and id2 not in active_ids:
                        ghosts_to_remove.add(id2)
                    elif id2 in active_ids and id1 not in active_ids:
                        ghosts_to_remove.add(id1)
                    elif id1 in active_ids and id2 in active_ids:
                        if latest_info[id1].get("conf", 0) > latest_info[id2].get(
                            "conf", 0
                        ):
                            ghosts_to_remove.add(id2)
                        else:
                            ghosts_to_remove.add(id1)
                    else:
                        ghosts_to_remove.add(id2)

        for ghost in ghosts_to_remove:
            confirmed_objects.remove(ghost)

    pts = np.array(
        [
            [int(width * 0.15), height],
            [int(width * 0.85), height],
            [int(width * 0.65), int(height * 0.55)],
            [int(width * 0.35), int(height * 0.55)],
        ],
        np.int32,
    )
    roi_polygon = pts.reshape((-1, 1, 2))
    HORIZON_Y = int(height * 0.55)
    NEAR_Y = height
    ZONE_INTERVAL = (NEAR_Y - HORIZON_Y) / 3
    LIMIT_1 = HORIZON_Y + ZONE_INTERVAL
    LIMIT_2 = HORIZON_Y + (2 * ZONE_INTERVAL)

    if not is_processing:
        cv2.polylines(
            frame, [roi_polygon], isClosed=True, color=(255, 144, 30), thickness=2
        )

    nearest_y = -1
    nearest_x = -1
    detected_hazard_type = None

    if current_state == STATE_EXPLORE:
        ground_hazards = [
            "object--manhole",
            "object--catch-basin",
            "object--stairs",
            "animal--ground-animal",
        ]
        body_hazards = [
            "object--fire-hydrant",
            "object--traffic-cone",
            "object--bench",
            "object--trash-can",
            "object--pole",
            "object--tree",
            "object--bike-rack",
            "object--junction-box",
            "human--person--individual",
            "construction--barrier--fence",
            "construction--barrier--guard-rail",
            "construction--barrier--separator",
            "construction--barrier--temporary",
        ]
        vehicle_hazards = [
            "object--vehicle--car",
            "object--vehicle--bus",
            "object--vehicle--truck",
            "object--vehicle--motorcycle",
            "object--vehicle--bicycle",
            "object--vehicle--wheeled-slow",
            "human--rider--bicyclist",
            "human--rider--motorcyclist",
        ]

        for trk_id in list(confirmed_objects):
            if not is_processing and trk_id not in active_ids:
                disappearance_counter[trk_id] += 1
                if disappearance_counter[trk_id] > 10:
                    confirmed_objects.remove(trk_id)
                    if trk_id in box_history:
                        del box_history[trk_id]
                    continue

            raw_box = latest_info[trk_id]["box"]
            cls_id = latest_info[trk_id]["cls"]
            box_history[trk_id].append(raw_box)
            smooth_box = np.mean(box_history[trk_id], axis=0).astype(int)
            x1, y1, x2, y2 = smooth_box
            class_name = model.names[cls_id]

            is_hazard = False
            temp_hazard_type = None

            if class_name in ground_hazards:
                is_hazard, temp_hazard_type, color = True, "ground", (0, 165, 255)
            elif class_name in body_hazards:
                is_hazard, temp_hazard_type, color = True, "body", (0, 255, 255)
            elif class_name in vehicle_hazards:
                is_hazard, temp_hazard_type, color = True, "vehicle", (0, 0, 255)
            else:
                color = (0, 255, 0)

            if is_hazard:
                cx, cy = int((x1 + x2) / 2), int(y2)
                is_inside_roi = cv2.pointPolygonTest(roi_polygon, (cx, cy), False) >= 0
                if is_inside_roi and not is_processing:
                    if cy > nearest_y:
                        nearest_y = cy
                        nearest_x = cx
                        detected_hazard_type = temp_hazard_type

                if not is_processing:
                    dot_color = (0, 0, 255) if is_inside_roi else (0, 255, 0)
                    cv2.circle(frame, (cx, cy), 10, dot_color, -1)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    nav_center_x = -1
    nav_proximity_ratio = 0.0

    if (
        current_state == STATE_NAVIGATING
        and sot_tracker is not None
        and not is_processing
    ):
        success, bbox = sot_tracker.update(frame)
        margin = 10

        if success:
            nx, ny, nw, nh = [int(v) for v in bbox]

            is_touching_edge = (
                nx <= margin
                or ny <= margin
                or (nx + nw) >= (width - margin)
                or (ny + nh) >= (height - margin)
            )
            if is_touching_edge:
                edge_touch_counter += 1
            else:
                edge_touch_counter = 0

            if edge_touch_counter > 15:
                tts_queue.put(
                    {
                        "text": "Target left the view. Navigation stopped.",
                        "unlock": True,
                    }
                )
                current_state = STATE_EXPLORE
                sot_tracker = None
                edge_touch_counter = 0
                continue

            nav_center_x = nx + (nw / 2)

            if edge_touch_counter > 0:
                cv2.rectangle(frame, (nx, ny), (nx + nw, ny + nh), (0, 255, 255), 4)
                cv2.putText(
                    frame,
                    "TARGET SLIPPING!",
                    (nx, ny - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    3,
                )
            else:
                cv2.rectangle(frame, (nx, ny), (nx + nw, ny + nh), (255, 0, 255), 4)
                cv2.putText(
                    frame,
                    f"LOCKED: {target_shop_name.upper()}",
                    (nx, ny - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 0, 255),
                    3,
                )

            error_x = nav_center_x - (width / 2)
            if error_x > 100:
                cv2.putText(
                    frame,
                    "TURN RIGHT ->",
                    (width - 300, height // 2),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (255, 0, 255),
                    2,
                )
            elif error_x < -100:
                cv2.putText(
                    frame,
                    "<- TURN LEFT",
                    (50, height // 2),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (255, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "^ GO STRAIGHT ^",
                    (width // 2 - 150, height // 2),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (255, 0, 255),
                    2,
                )

            box_area = nw * nh
            nav_proximity_ratio = min(1.0, box_area / (width * height * 0.20))

            if box_area > (width * height * 0.20):
                tts_queue.put(
                    {"text": f"You have arrived at {target_shop_name}.", "unlock": True}
                )
                current_state = STATE_EXPLORE
                sot_tracker = None
                edge_touch_counter = 0
        else:
            tts_queue.put({"text": "Target lost. Please scan again.", "unlock": True})
            current_state = STATE_EXPLORE
            sot_tracker = None
            edge_touch_counter = 0

    if not is_processing:
        if nearest_y > LIMIT_1:
            current_target_x = nearest_x
            current_hazard_type = detected_hazard_type
            ratio = max(0.0, min(1.0, (nearest_y - HORIZON_Y) / (NEAR_Y - HORIZON_Y)))
            current_proximity_ratio = ratio
            curve_factor = 1.0 - ((1.0 - ratio) ** 2.0)
            current_beep_delay = 0.50 - (curve_factor * (0.50 - 0.15))
            if nearest_y > LIMIT_2:
                cv2.putText(
                    frame,
                    f"AVOID {detected_hazard_type.upper()}",
                    (width // 2 - 150, 100),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
        elif current_state == STATE_NAVIGATING and nav_center_x != -1:
            current_target_x = nav_center_x
            current_hazard_type = "nav"
            current_proximity_ratio = nav_proximity_ratio
            current_beep_delay = 0.60 - (nav_proximity_ratio * 0.40)
        else:
            current_beep_delay = -1.0
            current_target_x = -1.0
            current_proximity_ratio = 0.0
            current_hazard_type = None

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(
        frame,
        f"PROCESS: {ui_status}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    if current_beep_delay > 0:
        beep_text = (
            f"AUDIO: {current_beep_delay:.3f}s | MODE: {current_hazard_type.upper()}"
        )
    else:
        beep_text = "AUDIO: MUTED"

    cv2.putText(
        frame, beep_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2
    )
    cv2.putText(
        frame, fps_text, (width - 150, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
    )
    cv2.imshow("Multi-Object Tracking & Moondream2", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    is_x_pressed = False
    if current_debug_img is not None:
        cv2.imshow("Debug: Review Signs", current_debug_img)
        try:
            if cv2.getWindowProperty("Debug: Review Signs", cv2.WND_PROP_VISIBLE) < 1:
                is_x_pressed = True
        except:
            is_x_pressed = True
    else:
        try:
            cv2.destroyWindow("Debug: Review Signs")
        except:
            pass

    if waiting_for_debug_close and (key == ord("c") or is_x_pressed):
        if len(debug_queue) > 0:
            current_debug_img = debug_queue.popleft()
        else:
            current_debug_img = None

    if waiting_for_debug_close and current_debug_img is None:
        waiting_for_debug_close = False
        is_processing = False
        ui_status = "IDLE - Listening for 'Hey Siri'..."

cap.release()
source_ground.destroy()
source_body.destroy()
source_vehicle.destroy()
source_nav.destroy()
oalQuit()
cv2.destroyAllWindows()
