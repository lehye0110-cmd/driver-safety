"""
새 ConvNeXt(마지막 단계 + 운전자 방해) 파이프라인을 명령 하나로 실행

convnext_lstm 폴더에서:
    python run_st.py app        # 앱용: DMD 전부로 ConvNeXt 학습 -> 089·DMD 특징 -> LSTM 저장 (seq_small_lstm_convnext_st_dmd.pth)
    python run_st.py folds      # 보고서용: 묶음 2~4 를 묶음 1 과 같은 방식으로 (밤새)
    python run_st.py folds 3 4  # 원하는 묶음만

각 단계는 이미 만든 결과가 있으면 건너뛰거나 이어서 하므로, 중간에 멈춰도 다시 실행하면 됨
"""
import subprocess
from dataset import MERGE_PHONE
SUF = "_phone" if MERGE_PHONE else ""   # 통화 + 휴대폰조작 합친 버전은 파일 이름 뒤에 _phone
import sys
import time
from pathlib import Path

DMD_ROOT = r"C:\Users\fvt25\Downloads"
PY = sys.executable


def sh(args):
    print("\n>>>", " ".join(args), flush=True)
    t = time.time()
    r = subprocess.run([PY] + args)
    print(f"<<< 끝 ({(time.time() - t) / 60:.1f}분, 종료 코드 {r.returncode})", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"실패: {' '.join(args)}")


def features(tag):
    bb = f"checkpoints/backbone_convnext_stage_grl_{tag}.pth"
    stem = Path(bb).stem
    sh(["make_features.py", "--crop", "--backbone", bb, "--same_as", "old4_scenes.csv"])
    sh(["make_dmd_drowsy.py", "--root", DMD_ROOT, "--backbone", bb])
    return bb, f"cache/frames_{stem}_crop/manifest.csv", f"cache/dmd_drowsy_face_center_{stem}/manifest.csv"


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    if what == "app":
        bb = f"checkpoints/backbone_convnext_stage_grl_ffinal{SUF}.pth"
        if not Path(bb).exists():
            sh(["finetune_stage.py", "--final"])
        bb, man, dmd = features(f"ffinal{SUF}")
        save = f"checkpoints/seq_small_lstm_convnext_st_dmd{SUF}.pth"
        sh(["train_with_dmd.py", "--manifest", man, "--dmd", dmd, "--final",
            "--backbone", bb, "--save", save])
        print(f"\n앱용 모델 저장: {save} -> app_demo.py 의 CNX_CKPT 를 이 파일로")
    elif what == "folds":
        folds = [int(x) for x in sys.argv[2:]] or [1, 2, 3, 4]
        for k in folds:
            if not Path(f"checkpoints/backbone_convnext_stage_grl_f{k}{SUF}.pth").exists():
                sh(["finetune_stage.py", "--configs", "stage_grl", "--folds_run", str(k)])
            bb, man, dmd = features(f"f{k}{SUF}")
            sh(["train_with_dmd.py", "--manifest", man, "--dmd", dmd, "--folds_run", str(k), "--tag", f"_st{k}{SUF}"])
        print("\n결과: " + ", ".join(f"dmd_train_result_oe_st{k}{SUF}.csv" for k in folds))
    else:
        raise SystemExit("사용법: python run_st.py app  또는  python run_st.py folds")
    print(f"\n전체 {(time.time() - t0) / 60:.0f}분")


if __name__ == "__main__":
    main()
