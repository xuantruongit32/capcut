#!/usr/bin/env python3
"""Cắt các khoảng trắng dài của clip audio trong project CapCut, câu nói giữ nguyên vị trí.

Trước khi chạy: tạo project, kéo file WAV gốc vào timeline, rồi THOÁT hẳn CapCut.

  python to_capcut.py "Tên project" voice.wav              (cắt khoảng trắng từ 0,4 giây, có fade)
  python to_capcut.py "Tên project" voice.wav --min-gap 1    (chỉ cắt khoảng thật dài)
  python to_capcut.py x voice.wav --preview                (chỉ xuất WAV nghe thử)
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

US = 1_000_000  # CapCut tính thời gian bằng micro giây
FADE_IN = 0.05   # giây
FADE_OUT = 0.2  # giây


def runs(mask):
    """Các đoạn True liên tiếp, dạng (đầu, cuối)."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(edges[::2], edges[1::2]))


def find_cuts(audio, sr, speech_db, min_gap):
    """Tìm khoảng không có giọng nói dài từ min_gap giây. Trả về (đầu, cuối) theo chỉ số mẫu."""
    mono = audio.mean(axis=1)
    hop = sr // 100  # khung 10 ms
    n = len(mono) // hop
    level = 10 * np.log10(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)

    # Giọng nói: cụm liền nhau trên -45 dB và có đỉnh đủ to
    speech = np.zeros(n, dtype=bool)
    for a, b in runs(level > -45):
        if level[a:b].max() > speech_db:
            speech[max(0, a - 10): b + 30] = True  # chừa 100 ms đầu, 300 ms đuôi
    if not speech.any():
        sys.exit("Không thấy giọng nói. Thử --speech-db -45.")

    return [(a * hop, len(mono) if b == n else b * hop)
            for a, b in runs(~speech) if b - a >= min_gap * 100]


def project_dir(name):
    if Path(name).is_dir():
        return Path(name)
    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "CapCut/User Data/Projects/com.lveditor.draft",
        Path.home() / "Movies/CapCut/User Data/Projects/com.lveditor.draft",
    ]
    for root in roots:
        if (root / name).is_dir():
            return root / name
    sys.exit("Không thấy project. Hãy truyền đường dẫn đầy đủ tới thư mục project.")


def capcut_running():
    cmd = ["tasklist"] if os.name == "nt" else ["pgrep", "-x", "CapCut"]
    out = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
    return "capcut.exe" in out.stdout.lower() if os.name == "nt" else out.returncode == 0


def new_id(*parts):
    # ID cố định theo đầu vào, để các bản sao của timeline khớp nhau
    return str(uuid.uuid5(uuid.NAMESPACE_OID, "|".join(map(str, parts)))).upper()


def clone_refs(draft, segment, index):
    """Mỗi mảnh mới cần bản sao riêng của các material phụ (speed, channel...)."""
    refs = []
    for ref in segment.get("extra_material_refs", []):
        for items in draft["materials"].values():
            if not isinstance(items, list):
                continue
            found = next((m for m in items if isinstance(m, dict) and m.get("id") == ref), None)
            if found:
                clone = copy.deepcopy(found)
                clone["id"] = new_id(ref, index)
                items.append(clone)
                ref = clone["id"]
                break
        refs.append(ref)
    return refs


def set_fade(draft, piece, fade_in, fade_out):
    """Gắn fade (micro giây) cho một mảnh, giữ fade cũ ở mép không bị cắt."""
    fades = draft["materials"].setdefault("audio_fades", [])
    by_id = {f["id"]: f for f in fades}
    refs = piece.get("extra_material_refs", [])
    old = next((by_id[r] for r in refs if r in by_id), {})
    fade_in = old.get("fade_in_duration", 0) if fade_in is None else fade_in
    fade_out = old.get("fade_out_duration", 0) if fade_out is None else fade_out
    if not (fade_in or fade_out):
        return
    fade = {"id": new_id("fade", piece["id"], fade_in, fade_out), "type": "audio_fade", "fade_type": 0,
            "fade_in_duration": fade_in, "fade_out_duration": fade_out}
    fades.append(fade)
    piece["extra_material_refs"] = [r for r in refs if r not in by_id] + [fade["id"]]


def edit_draft(draft, wav_name, speech):
    """speech: các đoạn cần giữ, (đầu, cuối) theo micro giây trong file WAV. Trả về số mảnh."""
    ids = {
        m["id"] for m in draft.get("materials", {}).get("audios", [])
        if wav_name in (m.get("name"), Path(m.get("path", "").replace("\\", "/")).name)
    }
    total = 0
    for track in draft.get("tracks", []):
        if track.get("type") != "audio" or not any(s["material_id"] in ids for s in track["segments"]):
            continue
        result = []
        for seg in sorted(track["segments"], key=lambda s: s["target_timerange"]["start"]):
            tgt = seg["target_timerange"]
            if seg["material_id"] not in ids:
                result.append(seg)
                continue
            if seg.get("common_keyframes"):
                sys.exit("Clip đã có keyframe. Hãy chạy trên clip mới kéo vào.")
            src = seg["source_timerange"]
            speed = seg.get("speed") or 1.0
            src_end = src["start"] + src["duration"]
            pieces = []
            for a, b in speech:
                a, b = max(a, src["start"]), min(b, src_end)
                if b <= a:
                    continue
                piece = copy.deepcopy(seg)
                if pieces:
                    key = (seg["id"], src["start"], src["duration"], a)
                    piece["id"] = new_id(*key)
                    piece["extra_material_refs"] = clone_refs(draft, seg, "|".join(map(str, key)))
                start = tgt["start"] + round((a - src["start"]) / speed)
                duration = round((b - a) / speed)
                piece["source_timerange"] = {"start": a, "duration": b - a}
                piece["target_timerange"] = {"start": start, "duration": duration}
                # chỉ fade ở mép vừa bị cắt
                half = duration // 2
                set_fade(draft, piece,
                         min(int(FADE_IN * US), half) if a > src["start"] else None,
                         min(int(FADE_OUT * US), half) if b < src_end else None)
                pieces.append(piece)
            result += pieces
            total += len(pieces)
        track["segments"] = result
    if total:
        draft["duration"] = max(
            s["target_timerange"]["start"] + s["target_timerange"]["duration"]
            for t in draft["tracks"] for s in t.get("segments", [])
        )
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("project")
    p.add_argument("wav")
    p.add_argument("--speech-db", type=float, default=-35, help="đỉnh to hơn mức này là giọng nói")
    p.add_argument("--min-gap", type=float, default=0.4, help="giây, khoảng trắng ngắn hơn thì giữ")
    p.add_argument("--preview", action="store_true", help="chỉ xuất WAV nghe thử")
    args = p.parse_args()

    wav = Path(args.wav)
    audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    cuts = find_cuts(audio, sr, args.speech_db, args.min_gap)
    if not cuts:
        sys.exit("Không có gì để cắt.")
    print(f"{len(cuts)} chỗ cần cắt, tổng {sum(e - s for s, e in cuts) / sr:.1f} giây")

    if args.preview:
        out = audio.copy()
        for s, e in cuts:
            if s > 0:  # fade out trước chỗ cắt
                f = min(int(FADE_OUT * sr), s)
                out[s - f:s] *= np.linspace(1, 0, f)[:, None]
            if e < len(out):  # fade in sau chỗ cắt
                f = min(int(FADE_IN * sr), len(out) - e)
                out[e:e + f] *= np.linspace(0, 1, f)[:, None]
            out[s:e] = 0
        target = wav.with_name(f"{wav.stem}_preview.wav")
        sf.write(target, out, sr, subtype=sf.info(wav).subtype)
        print(f"Đã xuất: {target}")
        return

    if capcut_running():
        sys.exit("CapCut đang mở. Hãy thoát hẳn rồi chạy lại.")
    folder = project_dir(args.project)
    points = [0] + [int(x) for pair in cuts for x in pair] + [len(audio)]
    kept = [(a * US // sr, b * US // sr) for a, b in zip(points[::2], points[1::2]) if b > a]

    # Windows dùng draft_content.json, Mac dùng draft_info.json; bản mới có thêm thư mục Timelines
    files = [
        f for pattern in ("draft_content.json", "draft_info.json", "template-2.tmp",
                          "Timelines/*/draft_content.json", "Timelines/*/draft_info.json",
                          "Timelines/*/template-2.tmp")
        for f in folder.glob(pattern)
    ]
    edited = {}
    for f in files:
        try:
            draft = json.loads(f.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue  # bản mã hoá hoặc không phải JSON
        count = edit_draft(draft, wav.name, kept)
        if count:
            edited[f] = (draft, count)
    if not edited:
        sys.exit("Không sửa được: chưa thấy clip WAV này trên track audio, hoặc draft bị mã hoá.")

    backup = Path.home() / "capcut_backups" / f"{folder.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.copytree(folder, backup)
    for f, (draft, _) in edited.items():
        f.write_text(json.dumps(draft, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Xong: {max(c for _, c in edited.values())} đoạn. Mở CapCut để kiểm tra.")
    print(f"Bản sao lưu: {backup}")


if __name__ == "__main__":
    main()
