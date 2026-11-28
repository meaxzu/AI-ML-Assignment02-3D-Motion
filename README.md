# Assignment 02: 3D Motion Data Post-Processing

MediaPipe BlazePose로 추출한 3D 모션 데이터의 문제를 찾고, 제공된 후처리(`create_height_corrected_target`)에 단계를 추가해 개선했습니다.

## 환경

```bash
conda env create -f environment.yml   # mediapipe==0.10.21 필요
conda activate ai_ml_final
```

모든 명령은 `final_project` 폴더에서 실행합니다.

## 실행 순서

| 단계 | 명령 | 결과 |
|---|---|---|
| 1. 키포인트 추출 | `python scripts/p1_create_raw_keypoints.py` | `data/raw_keypoints/Pop_Off.npz` (3D `[562, 33, 3]` + 2D `[562, 33, 2]`) |
| 2. 후처리 | `python scripts/p1_2_post_processing.py` | `data/processed/Pop_Off_{raw,target,refined}.npy`, `Pop_Off_{target,refined}.csv` |
| 3. 평가 | `python scripts/evaluate_postprocessing.py` | `data/output/evaluation/metrics.csv`, 그림 fig1~fig9 |
| 4. 다른 영상 검증 | `python scripts/validate_test_video.py` | `data/output/evaluation/validation_test_videos.csv` |
| 5. 비교 재생 (Viser) | `python scripts/view_compare.py` | `http://localhost:8080` (왼쪽/오른쪽 데이터는 파일 위쪽 `LEFT`, `RIGHT`로 선택) |

원본 영상은 저장소에 포함하지 않았습니다. 1단계를 건너뛰고 포함된 `Pop_Off.npz`로 2단계부터 실행하면 같은 결과가 나옵니다.

## 수정한 코드

**`scripts/p1_create_raw_keypoints.py`**
- 유튜브 대신 로컬 영상(`data/raw_videos/Pop_Off.mp4`)을 사용하도록 `main()` 수정
- 같은 프레임의 2D 이미지 좌표(`res.pose_landmarks`)와 영상 크기를 `image`, `image_size`로 함께 저장 (3D `data`는 변경 없음)

**`scripts/p1_2_post_processing.py`** (제공 함수는 그대로 유지)

| 순서 | 함수 | 해결하는 문제 |
|---|---|---|
| 1 | `temporal_smoothing` | Savitzky-Golay(9프레임, 3차)로 떨림(jitter) 감소 |
| 2 | `normalize_bone_lengths` | 팔다리 뼈를 중앙값 길이로 고정(깊이 오차로 인한 길이 변동) |
| 3 | `create_height_corrected_target_smooth` | 바닥 기준 상승을 2cm/프레임으로 제한해 점프에서 몸이 끌려 내려가지 않게 함, clamp 제거 |
| 4 | `flatten_grounded_feet` | 바닥에 닿은 발의 발끝을 뒤꿈치 높이로 올림(정면 영상의 깊이 오차로 발끝이 약 4cm 처져 Unity에서 까치발이 됨). 수평 위치는 바꾸지 않고, 이후 바닥을 다시 맞춤 |
| 5 | `restore_jump_height` | 체공 구간에서만 2D 골반 궤적을 미터로 환산해 점프 높이 복원 |
| 6 | `restore_lateral_position` | 2D 골반의 좌우 위치를 미터로 환산해 몸 이동 반영 (영상과 같은 경로) |
| 7 | `fix_ground_penetration` | 발 관절이 바닥 아래일 때만 몸을 들어 올림 |

`refine_motion()`이 위 순서대로 호출합니다. 기각한 방법은 코드에 남겨 두고 평가 표의 R 행으로 비교했습니다.
- `interpolate_low_visibility` (R1): 관절을 따로 보간해 뼈가 끊어짐
- `estimate_root_motion` (R2): 미끄러짐 지표는 낮아지지만 몸이 영상보다 약 3배 많이 움직임 (8.9m vs 2.9m)

**Unity** (수정한 파일은 `unity_modified/`에 복사해 두었습니다. 원래 위치: `UnityProject/Assets/Scripts/ExtractingEditor/`)
- `BlazeDataExtraction.cs`: `directionChildMap`에 `{15, 19}`, `{16, 20}` 추가 (손목 → 검지 방향)
- `BlazeDataExtraction.cs`: 발 뼈(27, 28)는 발목→발끝 대신 뒤꿈치→발끝(발바닥) 방향으로 회전하고, 기준 방향은 캐릭터 기본 자세의 수평 앞쪽으로 둠 (2곳에 2줄씩). MediaPipe 발목점이 실제보다 낮아, 발목→발끝 방향을 쓰면 평평한 발도 위로 꺾이기 때문
- `BlazePoseSkeletonBuilder.cs`: `MapBlazeToHumanoid(19, LeftIndexProximal)`, `MapBlazeToHumanoid(20, RightIndexProximal)` 추가
- 녹화 시 캐릭터의 `Actor` 컴포넌트에서 `Draw Skeleton` 해제

## 결과 (Pop Off, 562프레임)

| 지표 | Raw | 제공 방법 | 최종 |
|---|---|---|---|
| 떨림 (mm/frame²) | 41.6 | 42.1 | 18.6 |
| 뼈 길이 변동 CV (%) | 11.6 | 11.6 | 0.0 |
| 1프레임 최대 몸 튐 (cm) | – | 20.8 | 4.6 |
| 발 관절 바닥 관통 (%) | – | 0 (clamp) | 0 |
| 발 미끄러짐 (cm/s) | – | 67.7 | 51.9 |
| 디딘 발의 발끝 처짐 (cm) | – | 3.9 | 0 |
| 점프 골반 상승 (cm, 2D 참고 18.7) | – | −51 | +16.5 |
| 몸 이동 경로 (m, 영상 2.9) | 0 | 0.1 | 3.0 |

발끝 평탄화를 넣은 뒤 미끄러짐이 49.6 → 51.9cm/s로 조금 늘었습니다. 발의 수평 위치는 그대로이고(차이 0), 바닥에 닿은 것으로 판정되는 프레임이 늘어(왼발 393 → 434) 평균에 들어가는 프레임이 바뀐 결과입니다. 발끝이 처져 뒤꿈치가 약 4cm 떠 있던 것이 바로잡히면서 서 있는 골반이 낮아져, 점프 상승은 11.7 → 16.5cm로 2D 기준(18.7cm)에 가까워졌습니다.

튜닝에 쓰지 않은 측면 의자 스쿼트 영상에서도 떨림 7.1 → 2.2, 미끄러짐 23.4 → 16.3cm/s로 줄었고, 점프로 잘못 판단한 프레임은 0이었습니다.

## 한계

- world 좌표에 골반 이동 정보가 없고 깊이(앞뒤) 이동은 카메라 한 대로 복원할 수 없어, 발 미끄러짐(−23%만 감소)과 점프 높이 약 12%가 남습니다.
- 측면 촬영에서는 가려진 발이 바닥 위에 고정됩니다.
- 손 관절이 3개뿐이라 손가락과 손바닥 회전은 복원할 수 없습니다.
