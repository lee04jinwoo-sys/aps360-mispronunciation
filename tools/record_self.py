"""Record the self-recorded test set (results/self_record_protocol.md).

Run in a terminal (macOS, ffmpeg needed):  python3 tools/record_self.py
Block 1 = read correctly, block 2 = read with the marked substitutions.
Enter starts, Enter stops; then Enter keeps, r redoes, p plays back.
Already-recorded files are skipped, so the script can be stopped and resumed.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIC = sys.argv[1] if len(sys.argv) > 1 else "MacBook Air Microphone"
HINTS = {"DH": "th→d", "TH": "th→s", "Z": "z→s", "V": "v→b", "F": "f→p", "R": "r→l"}
OUT = ROOT / "data" / "self_recorded" / "wav"


def show(p: dict, block: str) -> str:
    marked = {e["word"]: e["canonical"] for e in p["errors"]} if block == "error" else {}
    return " ".join(f"[{w.upper()} {HINTS[marked[i]]}]" if i in marked else w for i, (w, _) in enumerate(p["words"]))


def record(path: Path) -> None:
    input("   Enter = 녹음 시작 ")
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
                             "-i", f":{MIC}", "-ac", "1", "-ar", "16000", str(path)], stdin=subprocess.PIPE)
    input("   ● 녹음 중... 다 읽으면 Enter ")
    proc.communicate(b"q")


def main() -> None:
    prompts = json.loads((ROOT / "results" / "self_record_prompts.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT.parent / "session_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for block, title in (("correct", "1부: 최대한 정확하게 읽기"), ("error", "2부: [대괄호] 단어만 표시대로 틀리게 읽기 (나머지는 정확하게)")):
        print(f"\n===== {title} =====")
        for k, p in enumerate(prompts, 1):
            path = OUT / f"{p['id']}_{block}.wav"
            if path.exists():
                continue
            print(f"\n[{block} {k}/{len(prompts)}]  {show(p, block)}")
            redos = 0
            while True:
                record(path)
                a = input("   Enter = 저장, r = 다시, p = 들어보기 ").strip().lower()
                while a == "p":
                    subprocess.run(["afplay", str(path)])
                    a = input("   Enter = 저장, r = 다시, p = 들어보기 ").strip().lower()
                if a != "r":
                    break
                redos += 1
            log[path.name] = {"redos": redos}
            log_path.write_text(json.dumps(log, indent=1))
    print("\n끝. 녹음 파일:", OUT)


if __name__ == "__main__":
    main()
