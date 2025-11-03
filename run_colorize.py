import sys
from pathlib import Path

# 현재 파일의 폴더를 import 경로로 등록 (DeOldify 폴더 내부)
HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
sys.path.append(str(HERE / "deoldify"))

from deoldify.visualize import get_image_colorizer

def main():
    # 🖼️ 흑백 사진 경로 지정
    src = r"C:\Users\ping9\Ondrive\Desktop\dd\black_white_photo.jpg"

    # 컬러라이저 생성
    colorizer = get_image_colorizer()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)

    # 이미지 컬러화 및 저장
    img = colorizer.get_transformed_image(src, render_factor=35)
    out_path = out_dir / "black_white_photo_colorized.png"
    img.save(out_path)

    print(f"✅ 완료! 컬러화된 이미지가 저장되었습니다: {out_path}")

if __name__ == "__main__":
    main()
