"""Cheap prompting variant of the organisers' Qwen2.5-VL-3B reference (same model, same decoding).

QwenDescribedSystem appends a description of the camera layout and of each feature to the
official prompt; everything else (chat template, greedy decoding, JSON parsing) is QwenISUSystem's.
"""
from __future__ import annotations

from evaluator_cli import QwenISUSystem

LAYOUT = (
    "The image comes from a roof camera at the front of the car looking back into the cabin. "
    "The driver sits on the right side of the image (steering wheel at the bottom right); the front "
    "passenger (co-driver) seat is on the left side of the image. The rear-left seat is behind the driver "
    "(right side of the image, further back); the rear-right seat is behind the co-driver (left side, further back)."
)
DESCRIPTIONS = {
    "driver_emotion": "facial expression of the driver: HAPPY (smiling) or SERIOUS",
    "driver_phone": "YES if the driver holds or uses a mobile phone",
    "driver_safety_belt": "YES if the driver's seat belt is fastened across the body",
    "passenger_codriver": "YES if a person sits in the front passenger seat",
    "passenger_codriver_emotion": "facial expression of the front passenger",
    "codriver_safety_belt": "YES if the front passenger's seat belt is fastened",
    "passenger_rear_seat_left": "YES if a person sits in the rear-left seat (behind the driver)",
    "passenger_rear_left_tshirt_color": "shirt colour of the rear-left passenger",
    "passenger_rear_left_emotion": "facial expression of the rear-left passenger",
    "passenger_rear_left_safety_belt": "YES if the rear-left passenger's seat belt is fastened",
    "passenger_rear_seat_right": "YES if a person sits in the rear-right seat (behind the front passenger)",
    "passenger_rear_right_tshirt_color": "shirt colour of the rear-right passenger",
    "passenger_rear_right_safety_belt": "YES if the rear-right passenger's seat belt is fastened",
    "phone_codriver_seat": "YES if a phone lies on the front passenger seat",
    "phone_codriver_seat_color": "colour of the phone on the front passenger seat",
    "colabottle_codriver_seat": "YES if a cola bottle is on the front passenger seat",
    "colacan_codriver_seat": "YES if a cola can is on the front passenger seat",
    "suitcase": "YES if there is a suitcase anywhere in the cabin",
    "suitcase_location": "where the suitcase is: CO_DRIVER_SEAT or REAR_SEAT",
    "suitcase_pose": "UPWARDS if the suitcase stands upright, FLAT if it lies down",
    "baby_seat": "YES if a child seat is installed",
    "baby_seat_orientation": "FRONT_FACING or REAR_FACING child seat",
    "baby": "YES if a baby sits in the child seat",
}


class QwenDescribedSystem(QwenISUSystem):
    def set_prompt(self, prompt: str) -> None:
        lines = "\n".join(f"- {k}: {v}" for k, v in DESCRIPTIONS.items())
        super().set_prompt(f"{prompt}\n\n{LAYOUT}\nMeaning of each question:\n{lines}")

    def name(self) -> str:
        return f"{self.model_name} (described prompt)"
