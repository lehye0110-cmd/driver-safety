
import json
from collections import Counter
import cv2
import numpy as np
import torch

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


ROOT = Path(
    r"C:\Users\fvt25\Downloads\New_Sample_운전자(abnormal)"
)

# ===== 클래스 설정 (제안서 기준 5종) =====
# 클래스 수를 바꿀 때는 이 부분만 수정하면 됩니다.

CLASS_NAMES = [
    "정상운전",      # 0
    "통화",          # 1
    "휴대폰조작",    # 2
    "주의분산",      # 3  (원천 라벨 A003 물건찾기)
    "졸음운전"       # 4
]

NUM_CLASSES = len(CLASS_NAMES)

# ===== 통화 + 휴대폰조작 → '휴대폰 사용' (YOLO 라벨 방식과 통일, 12/16) =====
# 클래스 번호는 그대로 두고 통화(1)를 휴대폰조작(2) 자리로 합침 -> 2 = 휴대폰 사용, 1 은 학습에 안 나옴
# 분할(make_split)은 합치기 전 라벨로 정하므로 시험 장면은 예전과 같음. False 로 바꾸면 예전 방식
MERGE_PHONE = True
DISPLAY_NAMES = {0: "정상운전", 1: "통화", 2: "휴대폰 사용" if MERGE_PHONE else "휴대폰조작", 3: "주의분산", 4: "졸음운전"}


def merge_phone(y):
    y = np.asarray(y).copy()
    if MERGE_PHONE:
        y[y == 1] = 2
    return y


# 예전 캐시/체크포인트는 클래스 3을 "물건찾기"로 저장했음 → 이름만 바뀐 것이므로 같은 정의로 취급
RENAMED_CLASSES = {"물건찾기": "주의분산"}


def same_classes(names):
    if names is None:
        return False
    return [RENAMED_CLASSES.get(n, n) for n in names] == CLASS_NAMES

# AI-Hub category_id -> 클래스 번호 (089 데이터셋 라벨로 확인)
# 제외: A002 음주운전, A006 차량제어, A007 운전자폭행
CLASS_MAP = {
    "A001": 4,   # 졸음운전
    "A003": 3,   # 원천 라벨 물건찾기 → 주의분산
    "A004": 1,   # 통화
    "A005": 2,   # 휴대폰조작
}

# category_id가 CLASS_MAP에 없을 때 category_name으로 매핑
# (공백 제거 후 포함 여부로 판단, 위에서부터 먼저 맞는 것을 사용)
NAME_KEYWORDS = [
    ("휴대폰조작", 2),
    ("핸드폰조작", 2),
    ("통화", 1),
    ("물건찾기", 3),
    ("졸음", 4),
    ("정상", 0),
]


def map_category(category_id, category_name=""):
    """클래스 번호를 반환, 목표 클래스가 아니면 None"""

    if category_id in CLASS_MAP:
        return CLASS_MAP[category_id]

    name = (category_name or "").replace(" ", "")

    for keyword, label in NAME_KEYWORDS:
        if keyword in name:
            return label

    return None


def load_samples(root):

    videos = {
        p.stem: p
        for p in root.rglob("*.mp4")
    }

    samples = []
    skipped = Counter()

    for label_path in sorted(root.rglob("*.json")):

        with open(label_path, encoding="utf-8-sig") as f:
            data = json.load(f)

        category = data["scene_info"]["category_id"]
        category_name = data["scene_info"].get("category_name", "")

        label = map_category(category, category_name)

        if label is None:
            skipped[f"{category}({category_name})"] += 1
            continue

        scene_id = data["scene_info"]["scene_id"]
        video_id = data["metadata"]["video_id"]

        video_path = videos.get(scene_id)

        if video_path is None:
            continue

        samples.append({
            "video": video_path,
            "label": label,
            "group": video_id
        })

    if skipped:
        print("제외된 카테고리:", dict(skipped))

    counts = Counter(s["label"] for s in samples)
    print("클래스별 영상 수:", {
        CLASS_NAMES[i]: counts.get(i, 0)
        for i in range(NUM_CLASSES)
    })

    return samples


class DriverDataset(Dataset):

    def __init__(self, samples, num_frames=16):

        self.samples = samples
        self.num_frames = num_frames

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        sample = self.samples[idx]

        cap = cv2.VideoCapture(str(sample["video"]))

        frames = []

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)

        cap.release()

        if not frames:
            raise RuntimeError(
                f"영상 읽기 실패: {sample['video']}"
            )

        indices = np.linspace(
            0,
            len(frames) - 1,
            self.num_frames
        ).astype(int)

        selected = [
            self.transform(Image.fromarray(frames[i]))
            for i in indices
        ]

        video = torch.stack(selected)

        label = sample["label"]

        return video, label


if __name__ == "__main__":

    samples = load_samples(ROOT)

    print("전체 학습 대상:", len(samples))

    dataset = DriverDataset(samples)

    video, label = dataset[0]

    print("동영상 텐서:", video.shape)
    print("정답 라벨:", label)
    print("행동 이름:", CLASS_NAMES[label])
    print("데이터셋 테스트 성공")
