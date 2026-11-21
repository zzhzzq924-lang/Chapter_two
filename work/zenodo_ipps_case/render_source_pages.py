from pathlib import Path

import fitz


SOURCE = Path(r"D:\河海研究生\大论文\第二章\实例\1")
OUTPUT = Path(__file__).parent / "source_pages"
FILES = (
    "job_1.pdf",
    "job_2.pdf",
    "job_7.pdf",
    "job_8.pdf",
    "job_10.pdf",
    "Alternative Machines and Tools.pdf",
)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        document = fitz.open(SOURCE / name)
        stem = Path(name).stem.replace(" ", "_")
        for page_number, page in enumerate(document, start=1):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.8, 1.8), alpha=False)
            pixmap.save(OUTPUT / f"{stem}_p{page_number}.png")
    print(OUTPUT)


if __name__ == "__main__":
    main()
