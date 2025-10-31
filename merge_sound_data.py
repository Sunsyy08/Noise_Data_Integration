import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

# === 1. 파일 경로 설정 ===
CSV_PATH = "./data/sound_measure.csv"
JSON_FOLDER = "./data/json_data"
OUTPUT_PATH = "./output/merged_sound_data_seoul.csv"

# === 2. CSV 데이터 불러오기 ===
csv_df = pd.read_csv(CSV_PATH, encoding="cp949")

# ✅ 서울특별시만 필터링
csv_df = csv_df[csv_df["도시"] == "서울특별시"].reset_index(drop=True)
print(f"[INFO] CSV 데이터 로드 완료 (서울특별시 {len(csv_df)}행)")

# === 3. JSON 폴더 전체 탐색 (하위폴더 포함) ===
json_list = []

all_json_files = [
    os.path.join(root, file_name)
    for root, dirs, files in os.walk(JSON_FOLDER)
    for file_name in files if file_name.endswith(".json")
]

# tqdm로 JSON 로딩 진행률 표시
for json_path in tqdm(all_json_files, desc="JSON 로딩", unit="file"):
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] JSON 읽기 실패: {os.path.basename(json_path)} ({e})")
        continue

    env = data.get("environment", {})
    if env.get("urban") != "서울특별시":
        continue

    audio = data.get("audio", {})
    gps = env.get("gps", {})
    ann = data.get("annotations", [{}])[0]

    json_entry = {
        # 오디오 정보
        "audio_fileName": audio.get("fileName"),
        "audio_duration": audio.get("duration"),
        "audio_sampleRate": audio.get("sampleRate"),
        "audio_bitRate": audio.get("bitRate"),
        "audio_recordingType": audio.get("recodingType"),

        # 환경 정보
        "recordingTime": env.get("recordingTime"),
        "dayNight": env.get("dayNight"),
        "district": env.get("district"),
        "place": env.get("place"),
        "areaUse": env.get("areaUse"),
        "weather": env.get("weather"),
        "direction": env.get("direction"),
        "distance": env.get("distance"),
        "obstacle": env.get("obstacle"),

        # 위치
        "gps_latitude": gps.get("latitude"),
        "gps_longitude": gps.get("longitude"),

        # 소음 / 라벨 정보
        "labelName": ann.get("labelName"),
        "category_01": ann.get("categories", {}).get("category_01"),
        "category_02": ann.get("categories", {}).get("category_02"),
        "category_03": ann.get("categories", {}).get("category_03"),
        "subCategory": ann.get("subCategory"),
        "soundQuality": ann.get("soundQuality"),
        "decibel_JSON": ann.get("decibel")
    }

    json_list.append(json_entry)

# === 4. JSON → DataFrame 변환 ===
json_df = pd.DataFrame(json_list)
print(f"[INFO] JSON 데이터 로드 완료 (서울특별시 {len(json_df)}행)")

# === 4-1. JSON 퍼센트 계산 (임의 기준: 50dB) ===
json_df["decibel_percent"] = np.where(
    json_df["decibel_JSON"].notna(),
    (json_df["decibel_JSON"] / 50) * 100,
    np.nan
)
json_df["decibel_percent"] = json_df["decibel_percent"].round(2)

# === 5. JSON 길이에 맞춰 CSV 랜덤 복제 ===
if len(json_df) > len(csv_df):
    diff = len(json_df) - len(csv_df)
    print(f"[INFO] JSON이 CSV보다 {diff}개 더 많음 → CSV 랜덤 복제 중...")
    extra_rows = csv_df.sample(diff, replace=True, random_state=42)
    csv_df = pd.concat([csv_df, extra_rows], ignore_index=True)
    print(f"[INFO] CSV 데이터 행 개수 조정 완료 → {len(csv_df)}행")

# === 6. 1:1 concat 병합 (index 기준) ===
merged_df = pd.concat([csv_df.reset_index(drop=True), json_df.reset_index(drop=True)], axis=1)

# === 7. 파생 컬럼 생성 (tqdm 진행률 표시) ===
for i in tqdm(range(len(merged_df)), desc="파생 컬럼 계산"):
    merged_df.loc[i, "주야구분"] = merged_df.loc[i, "dayNight"]
    merged_df.loc[i, "decibel_CSV"] = merged_df.loc[i, "주간평균"]
    merged_df.loc[i, "소음차이(dB)"] = merged_df.loc[i, "decibel_JSON"] - merged_df.loc[i, "decibel_CSV"]
    merged_df.loc[i, "소음구분"] = merged_df.loc[i, "category_01"]
    merged_df.loc[i, "소음차이(%)"] = (
        (merged_df.loc[i, "소음차이(dB)"] / merged_df.loc[i, "decibel_CSV"] * 100)
        if merged_df.loc[i, "decibel_CSV"] != 0 else np.nan
    )
merged_df["소음차이(%)"] = merged_df["소음차이(%)"].round(2)

# === 8. 결과 저장 ===
os.makedirs("./output", exist_ok=True)
merged_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print(f"\n[SUCCESS] 서울특별시 병합 완료 → {OUTPUT_PATH}")
print(f"[INFO] 최종 데이터: {merged_df.shape[0]}행 × {merged_df.shape[1]}열")
