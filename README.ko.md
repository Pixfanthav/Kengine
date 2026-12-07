[English](README.md) | **한국어**

# Kengine

[Kroma](https://github.com/Pixfanthav/Kroma) 안드로이드 앱의 추론 엔진입니다. Snapdragon 폰의 Hexagon NPU(HMX·HVX)에서 fp16 또는 INT8로 계산하며, 가중치는 폰 저장공간에서 블록 단위로 읽습니다. 범용 실행기가 아니라 Kroma가 제공하는 모델에 맞춰 짠 엔진입니다.

## 모델

|모델| |
|---|---|
|Anima (Cosmos DiT)|DiT 블록, 입력·출력 층|
|Krea 2|DiT 블록, 텍스트 인코더의 행렬곱|
|MOSS-Image|DiT 블록, 텍스트 인코더의 행렬곱|
|FLUX.2 \[klein\] 4B / 9B|이중·단일 블록, 텍스트 인코더의 행렬곱, VAE 인코더와 디코더|
|SDXL|UNet, VAE 디코더|
|Qwen-Image VAE|인코더와 디코더|
|Real-ESRGAN (compact)|4배 업스케일|
|YuE2|NAR 층, AR 프리필, 오디오 디코더|

## 가중치 형식

* fp16: 기본 형식입니다. 모든 모델에 쓰며, 원본 가중치를 그대로 fp16으로 옮겨 HMX의 fp16 행렬곱으로 계산합니다.
* INT8(W8A8): SDXL을 뺀 DiT 블록에 씁니다. 가중치와 활성값을 8비트로 바꿔 HMX의 8비트 행렬곱으로 계산합니다. fp16의 절반 용량이고 더 빠르지만 오차가 조금 있습니다.
* Q8·Q4: 읽을 때 HVX에서 fp16으로 역양자화한 뒤 fp16 행렬곱으로 계산합니다.

LoRA·LoKr·DoRA는 형식에 관계없이 런타임에 적용하거나 가중치 사본에 굽습니다.

## 칩

|아키텍처|Snapdragon|
|---|---|
|v73|8 Gen 2 (시험: 8s Gen 3, 8s Gen 4, 7+ Gen 3)|
|v75|8 Gen 3|
|v79|8 Elite|
|v81|8 Elite Gen 5 (시험: 8 Gen 5)|

VTCM은 8 MB를 쓰며, 4 MB인 칩에서는 DiT 블록과 VAE 디코더만 돕니다.

## 구성

```
src/        엔진 (kengine.c: 호스트 쪽, kblock_imp.c: DSP 쪽)
kconv/      폰에서 도는 변환기 (체크포인트 → 엔진 파일, fp16 → INT8)
tools/      빌드 스크립트
yue2/       YuE2 연동
```

## 빌드

Android NDK(r28), Zig, Python 3이 필요합니다. Hexagon SDK는 필요 없습니다.

```
NDK=/path/to/android-ndk ZIG=zig bash tools/build.sh
```

`out/`에 호스트 라이브러리(`libkengine.so`), 아키텍처별 DSP 라이브러리(`libkengine_skel_v73.so` … `_v81.so`), YuE2용 호출 라이브러리(`libkblock.so`), 변환기(`libkconv.so`)가 생깁니다.

## 진단

모델 엔진 폴더에 `kdebug`라는 빈 파일을 두면 블록마다 값 통계를 logcat(태그 `kengine`)에 남깁니다.

## 라이선스

GPL-3.0(`LICENSE`)이며, 폰 DSP 시스템 라이브러리와의 링크에 대한 추가 허가가 붙어 있습니다. 출처와 서드파티 라이선스는 `NOTICE`에 있습니다. 모델 가중치는 이 저장소에 들어 있지 않습니다.

개발 과정에 AI가 사용되었습니다.
